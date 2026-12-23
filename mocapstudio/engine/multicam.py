"""Several cameras filming the same take: automatic time offset and calibration from the performer's own body (no checkerboard)."""
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from .errors import UserError
from .rot import mat_to_quat, quat_to_mat, rotvec_to_mat, mat_to_rotvec, normalize
from .skeleton import FLIP, I, BODY2D
from .solve import fill_rot, score_weight, camera_up

ANGLES = [('LeftArm', 'LeftForeArm'), ('RightArm', 'RightForeArm'), ('LeftUpLeg', 'LeftLeg'), ('RightUpLeg', 'RightLeg'), ('Spine2', 'LeftArm'), ('Spine2', 'RightArm'),
          ('Hips', 'LeftUpLeg'), ('Hips', 'RightUpLeg'), ('Spine2', 'Head')]
# 2D noise (share of the picture height), 3D shape prior (m), focal length prior and equality of same-model cameras (log). The residuals of one joint
# share the same systematic error in all frames, so the priors look tighter and the shape prior looser than their single-frame values.
PX, SH, FO, FS, UPW, RP = 0.004, 1.0, 0.003, 0.002, 10.0, 20.0
BONES = [(5, 7), (7, 9), (6, 8), (8, 10), (13, 15), (14, 16), (5, 6), (5, 13), (6, 14)]
PTS = [i for i, (c, *_r) in enumerate(BODY2D) if c in (5, 6, 7, 8, 9, 10, 13, 14, 15, 16, 17, 19, 20, 22)]          # no nose or hips: from behind they are guesses


def _pose(raw, rig):
    """Per-frame rig rotations in camera axes (flipped) and metric key points in camera axes."""
    k = raw.sam_k
    G = fill_rot(rig.from_mhr(raw.sam_rots.astype(float)), k, raw.n)
    P = (raw.sam_kp3d.astype(float) + raw.sam_cam_t.astype(float)[:, None]) * rig.scale_applied
    P = P[:, [m for _, m, *_ in BODY2D]]
    f = np.arange(raw.n)
    P = np.stack([np.interp(f, k, P[:, a, b]) for a in range(P.shape[1]) for b in range(3)], -1).reshape(raw.n, -1, 3)
    return G, P


def signature(G):
    """View-independent description of the pose over time (joint angles)."""
    s = []
    for a, b in ANGLES:
        R = np.swapaxes(G[:, I[a]], -1, -2) @ G[:, I[b]]
        s.append(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    s = np.stack(s, 1)
    return s


def find_shift(S0, S1, max_shift):
    """Frame offset d so that camera1[i + d] shows the same moment as camera0[i]."""
    best = (-np.inf, 0)
    mu0, mu1 = S0.mean(0), S1.mean(0)
    for d in range(-max_shift, max_shift + 1):
        a, b = max(0, -d), min(len(S0), len(S1) - d)
        if b - a < max(20, 0.35 * min(len(S0), len(S1))):
            continue
        x, y = S0[a:b] - S0[a:b].mean(0), S1[a + d:b + d] - S1[a + d:b + d].mean(0)
        dx, dy = np.gradient(x, axis=0), np.gradient(y, axis=0)
        c = (x * y).sum() / np.sqrt((x ** 2).sum() * (y ** 2).sum() + 1e-9) + (dx * dy).sum() / np.sqrt((dx ** 2).sum() * (dy ** 2).sum() + 1e-9)
        c += 0.02 * (b - a) / len(S0)
        if c > best[0]:
            best = (c, d)
    return best[1], best[0]


def _mean_rot(R, w=None):
    q = mat_to_quat(R)
    for _ in range(3):
        M = np.einsum('ni,nj,n->ij', q, q, np.ones(len(q)) if w is None else w); v = np.linalg.eigh(M)[1][:, -1]
        a = 2 * np.arccos(np.clip(np.abs(q @ v), 0, 1)); w = 1 / (0.1 + a) ** 2
    return quat_to_mat(v)


def calibrate(raws, rig, shifts=None, max_shift=None, refine_focal=True, frames=70):
    """Returns shifts, extrinsics [(R,t)] relative to the y-up world of camera 0, the reprojection error (px) and how well the cameras agree."""
    n = raws[0].n; pose = [_pose(r, rig) for r in raws]
    alike = [None] * (len(raws) - 1)
    if shifts is None:
        sig = [signature(p[0]) for p in pose]; best = [find_shift(sig[0], s, max_shift or max(n, len(s)) - 20) for s in sig[1:]]
        shifts = [0] + [d for d, _ in best]; alike = [c for _, c in best]
    C = len(raws)
    ok = np.ones(n, bool)
    for r, d in zip(raws, shifts):
        i = np.arange(n) + d; ok &= (i >= 0) & (i < r.n); j = np.clip(i, 0, r.n - 1); ok &= r.seen[j] & (r.kp[j, 5:17, 2].mean(1) > .35)
    f = np.nonzero(ok)[0]
    if len(f) < 8:
        raise UserError('Kameraların ortak gördüğü yeterli kare yok.')
    f = f[np.unique(np.linspace(0, len(f) - 1, min(frames, len(f))).astype(int))]
    P0 = pose[0][1][f]                                                  # camera-0 axes (OpenCV), metres
    ext = [(np.eye(3), np.zeros(3))]
    b = [I[x] for x in ('Hips', 'Spine', 'Spine1', 'Spine2')]
    for r, d, (G, P) in zip(raws[1:], shifts[1:], pose[1:]):
        Rel = G[f + d][:, b] @ np.swapaxes(pose[0][0][f][:, b], -1, -2)
        R = FLIP @ _mean_rot(Rel.reshape(-1, 3, 3)) @ FLIP
        t = np.median(P[f + d][:, PTS].mean(1) - P0[:, PTS].mean(1) @ R.T, 0)
        ext.append((R, t))
    cid = [BODY2D[i][0] for i in PTS]; m = len(PTS); F = len(f)
    uv = np.stack([r.kp[f + d][:, cid] for r, d in zip(raws, shifts)]); w = score_weight(uv[..., 2]) ** .5
    for r in raws:                                                      # always from the lens guess, so that solving again never drifts
        if getattr(r, 'K0', None) is None:
            r.K0 = np.array(r.K, float)
    K = [np.array(r.K0, float) for r in raws]
    Q = np.stack([(P[f + d][:, PTS] - P[f + d][:, PTS].mean(1, keepdims=True)) @ R for d, (_, P), (R, _) in zip(shifts, pose, ext)])
    ref = Q.mean(0)                                                     # every camera's 3D guess is wrong mostly along its own depth, so the mean is better than any one
    same = [(i, j) for i in range(C) for j in range(i) if (raws[i].w, raws[i].h) == (raws[j].w, raws[j].h) and abs(K[i][0, 0] / K[j][0, 0] - 1) < 1e-3]
    ups = [camera_up(x, rig) for x in raws]; pair = [(i, FLIP @ ups[0][0], FLIP @ ups[i][0], np.radians(np.hypot(ups[0][1], ups[i][1]))) for i in range(1, C) if ups[0] and ups[i]]
    nc = 7 * C; X0 = P0[:, PTS].copy()

    def unpack(x):
        c = x[:nc].reshape(C, 7); return c, x[nc:].reshape(F, m, 3)

    def fun(x):
        c, X = unpack(x); out = []
        for i in range(C):
            R = rotvec_to_mat(c[i:i + 1, :3])[0] @ ext[i][0]; q = X @ R.T + ext[i][1] + c[i, 3:6]
            fo = K[i][0, 0] * np.exp(c[i, 6]); p = q[..., :2] / np.maximum(q[..., 2:], .1) * fo + K[i][:2, 2]
            out.append(((p - uv[i, ..., :2]) * w[i][..., None] / (PX * raws[i].h)).ravel())
        rel = (X - X.mean(1, keepdims=True) - ref) / SH
        return np.concatenate(out + [rel.ravel(), (c[:, 6] / (FO if refine_focal else 1e-4)), (c[0, :6] / 1e-5), np.array([(c[i, 6] - c[j, 6]) / FS for i, j in same])] + [UPW * (rotvec_to_mat(c[i:i + 1, :3])[0] @ ext[i][0] @ rotvec_to_mat(c[:1, :3])[0].T @ u0 - ui) / sg for i, u0, ui, sg in pair] + [RP * c[i, :3] / 0.08 for i in range(1, C)])
    rows = C * F * m * 2 + F * m * 3 + C + 6 + len(same) + 3 * len(pair) + 3 * (C - 1); S = lil_matrix((rows, nc + F * m * 3), dtype=int)
    r = 0
    for i in range(C):
        for a in range(F * m):
            S[r:r + 2, 7 * i:7 * i + 7] = 1; S[r:r + 2, nc + 3 * a:nc + 3 * a + 3] = 1; r += 2
    for a in range(F):
        for k in range(3):
            for j in range(m):
                S[r + 3 * j + k, [nc + 3 * (a * m + q) + k for q in range(m)]] = 1
        r += 3 * m
    for i in range(C):
        S[r, 7 * i + 6] = 1; r += 1
    for k in range(6):
        S[r, k] = 1; r += 1
    for i, j in same:
        S[r, [7 * i + 6, 7 * j + 6]] = 1; r += 1
    for i, *_ in pair:
        S[r:r + 3, 7 * i:7 * i + 3] = 1; S[r:r + 3, 0:3] = 1; r += 3
    for i in range(1, C):
        S[r:r + 3, 7 * i:7 * i + 3] = 1; r += 3
    x0 = np.concatenate([np.zeros(nc), X0.ravel()])
    sol = least_squares(fun, x0, jac_sparsity=S.tocsr(), loss='soft_l1', x_scale='jac', max_nfev=150, method='trf')
    c, X = unpack(sol.x); c = c.copy()
    ab = np.array([(cid.index(a), cid.index(b)) for a, b in BONES]); L = lambda Y: np.median(np.linalg.norm(Y[:, ab[:, 0]] - Y[:, ab[:, 1]], axis=-1), 0)
    k_ = float(np.median(L(ref) / np.maximum(L(X), 1e-6))); X = X * k_   # the pictures fix everything but the scale; that comes from the limbs
    c[:, 3:6] = np.stack([k_ * (ext[i][1] + c[i, 3:6]) - ext[i][1] for i in range(C)])
    err = []
    for i in range(C):
        R = rotvec_to_mat(c[i:i + 1, :3])[0] @ ext[i][0]; t = ext[i][1] + c[i, 3:6]; q = X @ R.T + t
        raws[i].K = K[i].copy(); raws[i].K[0, 0] = raws[i].K[1, 1] = K[i][0, 0] * np.exp(c[i, 6])
        p = q[..., :2] / q[..., 2:] * raws[i].K[0, 0] + K[i][:2, 2]
        err.append(np.median(np.linalg.norm(p - uv[i, ..., :2], axis=-1)[w[i] > .5])); ext[i] = (R @ FLIP, t)
    tall = [np.nanmedian(r.box[f + d, 3] - r.box[f + d, 1]) for r, d in zip(raws, shifts)]; miss = 100 * max(e / h for e, h in zip(err, tall))
    return list(map(int, shifts)), ext, err, agreement(alike, miss)


def agreement(alike, miss):
    """Do the videos show the same moment? 'iyi', 'zayif' or 'yok'.

    alike: similarity of the joint-angle curves (0..2), miss: triangulation misfit in % of the body height. Measured on real pairs: the same moment gives
    1.55-1.74 and 0.22-0.36, different moments 0.43-0.85 and 0.51-2.7. Both must fail before a camera is dropped; a person who sits still has no curve to compare."""
    a = min([x for x in alike if x is not None], default=2.0)
    if a < 1.0 and miss > 0.45:
        return 'yok'
    return 'zayif' if a < 1.2 or miss > 0.45 else 'iyi'
