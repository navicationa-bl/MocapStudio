"""Stage 2: turns the measurements of one or more cameras into a clean, metric, floor-aligned performance."""
import os
import warnings
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter1d, binary_opening, binary_closing
from scipy.sparse import diags, eye as speye, vstack as svstack, csr_matrix
from scipy.sparse.linalg import spsolve
from .errors import UserError
from .rot import (normalize, rotvec_to_mat, mat_to_rotvec, mat_to_quat, quat_to_mat, quat_continuous, slerp, rot_between, twist_angle, axis_mat)
from .skeleton import NAMES, PARENTS, I, NBODY, BODY2D, HAND70, HAND_JOINTS, SOLE, FLIP, FINGERS, Rig, rig_extra
from .solver import Problem
from .motion import Motion

BP = PARENTS[:NBODY]
MULTI_ROT = 0.2
PRI, SB = 9.0, 8.0                                                 # degrees: how far edges may move the body estimate, and its own uncertainty
LEGS = [I[S + b] for S in ('Left', 'Right') for b in ('UpLeg', 'Leg', 'Foot', 'ToeBase')]
SIG_ACC = np.full(NBODY, 0.05)
for _n, _v in dict(Hips=.03, Spine=.03, Spine1=.03, Spine2=.03, Neck=.04, Head=.045, LeftShoulder=.035, RightShoulder=.035, LeftArm=.06, RightArm=.06,
                   LeftForeArm=.08, RightForeArm=.08, LeftHand=.09, RightHand=.09, LeftUpLeg=.05, RightUpLeg=.05, LeftLeg=.07, RightLeg=.07,
                   LeftFoot=.07, RightFoot=.07, LeftToeBase=.07, RightToeBase=.07).items():
    SIG_ACC[I[_n]] = _v
SIG_ROT = np.full(NBODY, 0.06)
for _n in ('LeftShoulder', 'RightShoulder', 'Spine', 'Spine1', 'Spine2'):
    SIG_ROT[I[_n]] = 0.045
SWAP = [((5, 6), (7, 8), (9, 10)), ((11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22))]
WINDOW, OVERLAP = 480, 48

DEFAULTS = dict(height=None, smooth=1.0, contacts=True, floor=True, face_front=True, camera_moves='otomatik', ignore=[], twist=0.5,
                face_gain=1.0, neutral=None, look=None, fingers=True, contact_edit=None)


class Cam:
    """One view on the common time line. R, t: world -> camera (OpenCV axes) per frame."""

    def __init__(self, raw, R, t, shift=0, n=None):
        n = n or raw.n
        self.raw, self.K = raw, np.asarray(raw.K, float)
        i = np.arange(n) + int(shift)
        self.i = np.clip(i, 0, raw.n - 1); self.ok = (i >= 0) & (i < raw.n) & raw.seen[self.i]
        self.R, self.t = np.broadcast_to(R, (n, 3, 3)).copy(), np.broadcast_to(t, (n, 3)).copy()
        raw.kp = np.nan_to_num(raw.kp); raw.hands_s = np.nan_to_num(raw.hands_s) * np.isfinite(raw.hands).all((-1, -2))
        self.kp = raw.kp[self.i].copy(); self.kp[~self.ok] = 0
        # the 2D network sometimes puts toes or fingers on another part of the body with full confidence: they must be within reach of their joint
        size = np.max(raw.box[self.i, 2:4] - raw.box[self.i, :2], -1)
        for j, ids in ((15, slice(17, 20)), (16, slice(20, 23)), (9, slice(91, 112)), (10, slice(112, 133))):
            far = np.linalg.norm(self.kp[:, ids, :2] - self.kp[:, j:j + 1, :2], axis=-1) > 0.2 * size[:, None]
            self.kp[:, ids, 2] *= np.where(far, 0.0, np.where(self.kp[:, j, 2] > .3, 1.0, 0.5)[:, None])
        self.kp_raw = self.kp.copy()
        for s, o in ((0, 91), (1, 112)):                                 # the consensus of many looks at the hand beats the whole-body network
            h, q = raw.hands[self.i, s], raw.hands_s[self.i, s]; g = np.isfinite(h).all((-1, -2)) & (q > .3) & self.ok
            self.kp[g, o:o + 21, :2] = h[g]; self.kp[g, o:o + 21, 2] = np.clip(.35 + .5 * q[g], 0, 1)[:, None]
        self.shift = int(shift)

    def project(self, X, a=0, b=None):
        """Pixels and depth of world points (N,M,3) seen in frames a..b (all frames by default)."""
        c = np.einsum('nij,nmj->nmi', self.R[a:b], X) + self.t[a:b, None]
        z = np.maximum(c[..., 2:], 0.05)
        return c[..., :2] / z * [self.K[0, 0], self.K[1, 1]] + self.K[:2, 2], c[..., 2]


def load_mhr(models):
    from .mhr import MHR
    return MHR(os.path.join(models, 'sam3d_vith'))


# ---------------------------------------------------------------------------------------------------- subject + initial pose
def subject(mhr, raws, height=None):
    """One body shape for the whole take: weighted median over all frames and cameras."""
    sc, sh, w, wh = [], [], [], []
    for r in raws:
        k = r.sam_k
        size = r.box[k, 3] - r.box[k, 1]
        cut = (r.box[k, 0] < 4) | (r.box[k, 1] < 4) | (r.box[k, 2] > r.w - 4) | (r.box[k, 3] > r.h - 4)
        sc.append(r.sam_scale); sh.append(r.sam_shape); w.append(size * np.where(cut, .3, 1) * r.kp[k, :17, 2].mean(1))
        wh.append(size * (r.sam_hand_ok.sum(1) + 0.02))
    sc, sh, w, wh = map(np.concatenate, (sc, sh, w, wh))
    med = lambda x, w: np.array([_wmedian(x[:, c], w) for c in range(x.shape[1])])
    s, b = med(sc, w), med(sh, w)
    s[8:10], s[18:], b[40:] = med(sc[:, 8:10], wh), med(sc[:, 18:], wh), med(sh[:, 40:], wh)
    rig = Rig(mhr, s, b)
    f = 1.0
    if height:
        top = rig.rest_pos[I['Head']] + rig.head_top
        f = float(height) / (top[1] + rig.hip_height)
        for a in ('offsets', 'eyes', 'head_top', 'rest_pos'):
            setattr(rig, a, getattr(rig, a) * f)
        for d in (rig.tips, rig.toe_tip, rig.mark):
            for q in d:
                d[q] = d[q] * f
        rig.hip_height *= f
    rig.scale_applied = f
    rig.height = float(rig.rest_pos[I['Head']][1] + rig.head_top[1] + rig.hip_height)
    return rig


def _wmedian(x, w):
    o = np.argsort(x); c = np.cumsum(w[o])
    return x[o][np.searchsorted(c, c[-1] / 2)]


def fill_rot(R, k, n):
    """Slerp keyframe rotations (K,J,3,3) at frames k to all n frames."""
    if len(k) == 1:
        return np.repeat(R, n, 0)
    q = quat_continuous(mat_to_quat(R)); f = np.arange(n)
    j = np.clip(np.searchsorted(k, f, side='right') - 1, 0, len(k) - 2)
    a = np.clip((f - k[j]) / (k[j + 1] - k[j]), 0, 1)
    return quat_to_mat(slerp(q[j], q[j + 1], a[:, None, None]))


def targets(cam, rig, n, ignore):
    """World rotation targets from the 3D network with a standard deviation per frame, plus hips position."""
    r = cam.raw; k0 = r.sam_k - cam.shift
    good = (k0 >= 0) & (k0 < n)
    good &= ~ignore[np.clip(k0, 0, n - 1)]
    if not good.any():
        return None
    k = k0[good]
    Gc = rig.from_mhr(r.sam_rots[good].astype(float))
    P = (r.sam_kp3d[good].astype(float) * rig.scale_applied + r.sam_cam_t[good].astype(float)[:, None] * rig.scale_applied)
    X = P @ FLIP
    f0 = rig.fk(Gc, np.zeros((len(k), 3)))
    tor = [(b, m) for _, m, b, _ in BODY2D if m in (5, 6, 9, 10)]
    root = np.mean([X[:, m] - f0[:, I[b]] - Gc[:, I[b]] @ rig.mark[(b, m)] for b, m in tor], 0)
    # camera frame -> world
    Rw = np.swapaxes(cam.R[k], -1, -2) @ FLIP
    Gw = Rw[:, None] @ Gc
    rootw = np.einsum('nji,nj->ni', cam.R[k], root @ FLIP - cam.t[k])
    # single-frame outliers against the neighbours
    bad = np.zeros(Gw.shape[:2])
    if len(k) >= 3:
        a = (k[1:-1] - k[:-2]) / (k[2:] - k[:-2])
        q = quat_continuous(mat_to_quat(Gw))
        mid = quat_to_mat(slerp(q[:-2], q[2:], a[:, None, None]))
        e = np.linalg.norm(mat_to_rotvec(Gw[1:-1] @ np.swapaxes(mid, -1, -2)), axis=-1)
        span = np.linalg.norm(mat_to_rotvec(Gw[2:] @ np.swapaxes(Gw[:-2], -1, -2)), axis=-1)
        bad[1:-1] = np.clip((e - 0.7 - 0.5 * span) / 0.5, 0, 1)
    f = np.arange(n)
    j = np.clip(np.searchsorted(k, f, side='right') - 1, 0, max(len(k) - 2, 0))
    k1 = k[np.minimum(j + 1, len(k) - 1)]
    d1, d2 = np.abs(f - k[j]), np.abs(k1 - f)
    G = fill_rot(Gw, k, n)
    rt = np.stack([np.interp(f, k, rootw[:, c]) for c in range(3)], -1)
    gap = np.minimum(np.minimum(d1, d2), 60) * np.minimum(np.maximum(d1, d2), 60).astype(float)
    gap = np.where((f < k[0]) | (f > k[-1]), np.maximum(gap, np.minimum(np.abs(f - k[0]), np.abs(f - k[-1])) ** 2.0), gap)
    sig = 0.5 * 0.035 * (30 / r.fps) ** 0 * gap                          # error of interpolating between key poses
    near = np.where(d1 <= d2, j, np.minimum(j + 1, len(k) - 1))
    return dict(G=G, root=rt, gap=sig, bad=bad[near], key=np.isin(f, k), hand_ok=r.sam_hand_ok[good][near] & (np.minimum(d1, d2) <= 12)[:, None], k=k, sel=good)


def fix_swaps(cam, uv, size):
    """2D networks sometimes exchange left and right limbs; undo that when the 3D prediction clearly says so."""
    kp = cam.kp
    ref = {c: i for i, (c, _, _, _) in enumerate(BODY2D)}
    for grp in SWAP:
        a = [p[0] for p in grp]; b = [p[1] for p in grp]
        ia, ib = [ref[x] for x in a], [ref[x] for x in b]
        w = (kp[:, a, 2] > .3) & (kp[:, b, 2] > .3)
        e = lambda x, y: (np.linalg.norm(kp[:, x, :2] - uv[:, y], axis=-1) * w).sum(1) / np.maximum(w.sum(1), 1)
        keep, sw = e(a, ia) + e(b, ib), e(a, ib) + e(b, ia)
        s = (sw < 0.45 * keep) & (keep > 0.10 * size) & (w.sum(1) >= 2)
        kp[np.ix_(s, a + b)] = kp[np.ix_(s, b + a)]
        if grp is SWAP[0]:
            kp[np.ix_(s, np.r_[91:133])] = kp[np.ix_(s, np.r_[112:133, 91:112])]


def score_weight(s):
    return np.clip((s - 0.25) / 0.45, 0, 1) ** 2


# ---------------------------------------------------------------------------------------------------- body
def windows(n):
    if n <= WINDOW + OVERLAP:
        return [(0, n)]
    out, a = [], 0
    while a < n:
        b = min(a + WINDOW + OVERLAP, n)
        out.append((a, b))
        if b == n:
            break
        a += WINDOW
    return out


def merge(parts, n, j):
    """Cross-fade overlapping windows."""
    G = np.zeros((n, j, 3, 3)); root = np.zeros((n, 3)); filled = 0
    for (a, b), g, r in parts:
        ov = max(filled - a, 0)
        if ov:
            x = (np.arange(ov) + 1) / (ov + 1); q0, q1 = mat_to_quat(G[a:a + ov]), mat_to_quat(g[:ov])
            q1 = np.where((q0 * q1).sum(-1, keepdims=True) < 0, -q1, q1)
            G[a:a + ov] = quat_to_mat(slerp(q0, q1, x[:, None, None])); root[a:a + ov] = root[a:a + ov] * (1 - x[:, None]) + r[:ov] * x[:, None]
        G[a + ov:b], root[a + ov:b] = g[ov:], r[ov:]
        filled = b
    return G, root


def solve_body(cams, tg, rig, G, root, opt, fps, foot=None, iters=8):
    """Joint optimisation of the 22 body joints. foot: dict(target (N,6,3), w (N,6,3)) for planted soles."""
    n = len(G); f30 = 30.0 / fps
    bones = np.array([I[b] for _, _, b, _ in BODY2D]); marks = np.array([rig.mark[(b, m)] for _, m, b, _ in BODY2D]); base = np.array([w for *_, w in BODY2D])
    cid = [c for c, *_ in BODY2D]
    parts = []
    for a, b in windows(n):
        p = Problem(BP, rig.offsets[:NBODY], G[a:b, :NBODY], root[a:b])
        for cam, t in zip(cams, tg):
            uv = cam.kp[a:b, cid, :2]; w = score_weight(cam.kp[a:b, cid, 2]) * base
            _, z = cam.project(root[a:b, None], a, b); z = z[:, 0]
            px = (2.0 + 0.004 * (cam.raw.box[cam.i[a:b], 3] - cam.raw.box[cam.i[a:b], 1])) * z / cam.K[0, 0]
            sg = np.sqrt(0.012 ** 2 + np.nan_to_num(px, nan=0.1) ** 2)                    # metres at the subject
            p.add_projection(bones, marks, uv, w * (0.015 / sg[:, None]) ** 2, cam.K, cam.R[a:b], cam.t[a:b], 0.015)
            if t is not None:
                s2 = SIG_ROT[None] ** 2 + t['gap'][a:b, None] ** 2
                wr = SIG_ROT[None] ** 2 / s2 * (1 - 0.95 * t['bad'][a:b, :NBODY]) * cam.ok[a:b, None]
                wr = np.maximum(wr, 1e-4) * (MULTI_ROT if len(cams) > 1 else 1.0)       # several views measure depth directly, the learned guess matters less
                p.add_rotation(t['G'][a:b, :NBODY], wr, SIG_ROT)
        if tg[0] is not None:
            c = cams[0]; Rt = c.R[a:b]
            p.root_prior = None if len(cams) > 1 else (tg[0]['root'][a:b], np.full((b - a, 1), 1 / 0.6 ** 2))
        s = opt['smooth']
        sr = np.concatenate([np.full(3, 0.011)]) * f30 ** 2 / s
        p.set_smooth(SIG_ACC * f30 ** 2 / s, sr)
        for S, sg in (('Left', 1.), ('Right', -1.)):
            p.add_hinge(I[S + 'Leg'], [1., 0, 0], 0.12, (0.0, 2.75)); p.add_hinge(I[S + 'ForeArm'], [0, -sg, 0], 0.25, (0.0, 2.7))
            p.add_hinge(I[S + 'ToeBase'], [1., 0, 0], 0.15, (-1.1, 0.5))
        if foot is not None:
            sb = [I[b_] for q in 'LR' for b_, _ in SOLE[q]]; sm = np.array([rig.mark[k] for q in 'LR' for k in SOLE[q]])
            p.add_position(sb, sm, foot['target'][a:b], foot['w'][a:b], 0.012)
        p.solve(iters)
        parts.append(((a, b), p.G, p.root))
    Gb, r = merge(parts, n, NBODY)
    out = G.copy(); out[:, :NBODY] = Gb
    return out, r


# ---------------------------------------------------------------------------------------------------- world, floor and feet
def soles(rig, G, root):
    P = rig.fk(G, root)
    return np.stack([P[:, I[b]] + G[:, I[b]] @ rig.mark[(b, m)] for q in 'LR' for b, m in SOLE[q]], 1)       # heel, big toe, small toe x L, R


def sole_speed(S, fps):
    v = np.gradient(uniform_filter1d(S, 3, axis=0, mode='nearest'), axis=0) * fps
    return np.linalg.norm(v, axis=-1)


def estimate_up(rig, G, root, fps, legs_seen):
    """World 'up' from planted soles (their normal and their common plane) and, weakly, from the upright trunk."""
    trunk = normalize(rig.fk(G, root)[:, I['Neck']] - root)
    up = np.array([0, 1.0, 0])
    A = np.zeros((3, 3)); h = np.zeros(3)
    lean = np.arccos(np.clip(trunk @ normalize(np.median(trunk, 0)), -1, 1))
    t_med = normalize(np.median(trunk, 0))
    h += 0.6 * up / 0.12 ** 2 + t_med / (0.25 + lean.mean()) ** 2
    if legs_seen.mean() > 0.3:
        S = soles(rig, G, root).reshape(len(G), 2, 3, 3); sp = sole_speed(soles(rig, G, root), fps).reshape(len(G), 2, 3).max(-1)
        pts, nn = [], []
        for s in range(2):
            c = (sp[:, s] < 0.25) & legs_seen
            if c.sum() < 4:
                continue
            q = S[c, s]; e1, e2 = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
            nr = normalize(np.cross(e2, e1)) * (1 if s == 0 else -1)
            nr = nr * np.sign(nr @ up)[:, None]
            nn.append(nr); pts.append(q.mean(1))
        if nn:
            nn, pts = np.concatenate(nn), np.concatenate(pts)
            m = normalize(np.median(nn, 0)); keep = nn @ m > 0.9
            if keep.sum() >= 4:
                m = normalize(nn[keep].mean(0)); h += m * min(keep.sum(), 60) / 0.35 ** 2
                q = pts[keep]; low = q @ m; q = q[low < np.percentile(low, 25) + 0.08]
                q = q - np.median(q, 0)
                if len(q) >= 10:
                    A += q.T @ q * min(1.0, 60 / len(q)) / 0.03 ** 2
    lo, hi = 0.0, float(np.linalg.norm(h)) + 1e-9                       # minimise n'An - 2h'n on the unit sphere (secular equation)
    sol = lambda l: np.linalg.solve(A + (l + 1e-9) * np.eye(3), h)
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.linalg.norm(sol(mid)) > 1 else (lo, mid)
    return normalize(sol(hi))


def up_from_lines(cams, up0, reach=26.0):
    """Vertical direction from the edges of the room: every upright edge lies in a plane through the camera that contains 'up'.

    Searched only near the direction the body suggests. Returns (direction, strength); strength 0 when the room shows too little.
    """
    N, W = [], []
    for c in cams:
        L = getattr(c.raw, 'lines', None)
        if L is None or not len(L):
            continue
        f = L[:, 0].astype(int) - c.shift; ok = (f >= 0) & (f < len(c.R)); L, f = L[ok], f[ok]
        if not len(L):
            continue
        ray = lambda p: np.c_[(p - c.K[:2, 2]) / c.K[0, 0], np.ones(len(p))]
        n = normalize(np.cross(ray(L[:, 1:3]), ray(L[:, 3:5]))); N.append(np.einsum('nji,nj->ni', c.R[f], n))
        W.append(np.minimum(np.linalg.norm(L[:, 3:5] - L[:, 1:3], axis=1) / np.hypot(c.raw.w, c.raw.h) / .08, 1) / max(len(np.unique(f)), 1))
    if not N:
        return up0, 0.0
    N, W = np.concatenate(N), np.concatenate(W); a = normalize(np.cross(up0, [0.3, 0.1, 1.0])); b = np.cross(up0, a)
    g = np.radians(np.arange(-reach, reach + .1, 1.0)); x, y = np.meshgrid(g, g); m = np.hypot(x, y) <= np.radians(reach); V = normalize(up0 + np.tan(x[m])[:, None] * a + np.tan(y[m])[:, None] * b)
    hit = lambda V, s: np.exp(-(V @ N.T / np.radians(s)) ** 2 / 2) @ W
    tilt = np.arccos(np.clip(V @ up0, -1, 1)); sc = hit(V, 1.3); v = V[(sc * np.exp(-(tilt / np.radians(PRI)) ** 2 / 2)).argmax()]
    body = (np.eye(3) - np.outer(up0, up0)) / np.radians(SB) ** 2       # what the edges leave open is decided by the body
    for s in (1.5, 1.0, .8, .8, .8):
        w = W * np.exp(-(N @ v / np.radians(s)) ** 2 / 2); e, U = np.linalg.eigh((N * w[:, None]).T @ N / np.radians(1.0) ** 2 * .5 + body); u = U[:, 0] * np.sign(U[:, 0] @ v); v = u if u @ v > .97 else v
    peak = float(hit(v[None], 1.3)[0]); chance = float(np.median(sc))    # how far the agreement stands above the chance level
    return v, float(np.clip((peak - 1.5 * chance - 1.0) / 2.5, 0, 1))


def camera_up(raw, rig):
    """'Up' in the (y-up) axes of one fixed camera and how sure it is (degrees), from its own picture only."""
    n = raw.n; c = Cam(raw, np.repeat(FLIP[None], n, 0), np.zeros(3), 0, n); t = targets(c, rig, n, np.zeros(n, bool))
    if t is None:
        return None
    seen = median_filter(c.kp[:, [13, 14, 15, 16], 2].mean(1) * c.ok, 5) > 0.35
    up = estimate_up(rig, t['G'], t['root'], raw.fps, seen); v, trust = up_from_lines([c], up)
    return normalize(up * (1 - trust) + v * trust), 9.0 - 6.0 * trust


def move_world(W, o, G, root, cams, tg):
    """x' = W (x - o)."""
    for c in cams:
        c.t = c.t + c.R @ o
        c.R = c.R @ W.T
    for t in tg:
        if t is not None:
            t['G'] = W @ t['G']; t['root'] = (t['root'] - o) @ W.T
    return W @ G, (root - o) @ W.T


def detect_contacts(rig, G, root, cams, fps, legs_seen, floor):
    """(N,2) planted-foot flags from image-plane speed (free of depth noise) and height above the floor."""
    n = len(G); S = soles(rig, G, root); out = np.zeros((n, 2, 3), bool); sp = np.full((n, 6), np.inf)
    ids = [[19, 17, 18], [22, 20, 21]]
    for cam in cams:
        uv, z = cam.project(S)
        ob = cam.kp[:, sum(ids, [])]
        w = ob[..., 2] > 0.45
        # observed pixel motion after removing the camera's own motion: project a fixed world point with both poses
        spd = np.full((n, 6), np.nan)
        x = uniform_filter1d(np.where(w[..., None], ob[..., :2], uv), 3, axis=0, mode='nearest')
        if n > 2:
            u0, _ = _reproject_static(cam, S)
            v = (x[2:] - x[:-2]) - u0
            spd[1:-1] = np.linalg.norm(v, axis=-1) * z[1:-1] / cam.K[0, 0] * fps / 2
        spd[0], spd[-1] = spd[1] if n > 2 else 0, spd[-2] if n > 2 else 0
        spd = np.where(cam.ok[:, None], spd, np.nan)
        sp = np.where(np.isfinite(spd), np.where(np.isfinite(sp), np.maximum(sp, spd), spd), sp)
    hgt = S[..., 1] - floor
    ok = (sp < 0.30) & (hgt < 0.09) & legs_seen[:, None]
    ok = ok.reshape(n, 2, 3)
    m = max(2, int(round(0.07 * fps)))
    for s in range(2):
        for c in range(3):
            q = binary_closing(np.pad(ok[:, s, c], 4, mode='edge'), np.ones(2))[4:-4]
            out[:, s, c] = binary_opening(np.pad(q, m, mode='edge'), np.ones(m))[m:-m] if n > 2 * m else q
    return out


def _reproject_static(cam, S):
    a, b = S[1:-1], np.arange(1, len(S) - 1)
    def pr(k):
        c = np.einsum('nij,nmj->nmi', cam.R[k], a) + cam.t[k][:, None]
        return c[..., :2] / np.maximum(c[..., 2:], .05) * [cam.K[0, 0], cam.K[1, 1]]
    return pr(b + 1) - pr(b - 1), None


def segments(m):
    d = np.diff(np.r_[0, m.astype(int), 0]); return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def foot_targets(rig, G, root, con, floor, lock_height=True):
    S = soles(rig, G, root); n = len(G); T = S.copy(); W = np.zeros((n, 6, 3))
    for i in range(6):
        for a, b in segments(con[:, i // 3, i % 3]):
            p = np.median(S[a:b, i], 0)
            if lock_height and abs(p[1] - floor) < 0.08:
                p[1] = floor
            T[a:b, i] = p
            e = np.minimum(np.arange(b - a) + 1, np.arange(b - a)[::-1] + 1); W[a:b, i] = np.minimum(e / 3.0, 1)[:, None]
    return dict(target=T, w=W)


def _bridge(V, known, reach):
    """Corrections known inside contact phases fade out after them and in before the next one. V (N,K)."""
    n = len(V); out = np.where(known[:, None], V, 0.0); k = np.nonzero(known)[0]
    if not len(k):
        return out
    f = np.arange(n); r = np.searchsorted(k, f); a = k[np.clip(r - 1, 0, len(k) - 1)]; b = k[np.clip(r, 0, len(k) - 1)]
    ease = lambda t: (lambda u: u * u * (3 - 2 * u))(np.clip(1 - t / reach, 0, 1))
    wa, wb = ease(np.abs(f - a)) * (a <= f), ease(np.abs(b - f)) * (b >= f); t = np.maximum(wa + wb, 1)
    return np.where(known[:, None], V, (V[a] * wa[:, None] + V[b] * wb[:, None]) / t[:, None])


def lock_feet(rig, G, root, con, floor, fps, forced=None):
    """Final exact step: planted soles stand still on the floor and no sole goes below it. Hip-knee-ankle is solved in closed form."""
    con = con.copy(); S0 = soles(rig, G, root)
    for i in range(6):                                                   # a sole that travels is not planted, whatever the detector said
        for a, b in segments(con[:, i // 3, i % 3]):
            still = np.linalg.norm(S0[a:b, i] - np.median(S0[a:b, i], 0), axis=-1) < 0.028
            con[a:b, i // 3, i % 3] &= still if forced is None else still | forced[a:b, i // 3]     # the user's own mark always wins
            for c, d in segments(con[a:b, i // 3, i % 3]):
                if d - c < 3:
                    con[a + c:a + d, i // 3, i % 3] = False
    G = G.copy(); ft = foot_targets(rig, G, root, con, floor); reach = max(2.0, 0.22 * fps); n = len(G)
    for s, S in enumerate(('Left', 'Right')):
        up, lo, fo, to = (I[S + b] for b in ('UpLeg', 'Leg', 'Foot', 'ToeBase')); T, w = ft['target'][:, 3 * s:3 * s + 3], con[:, s].astype(float)
        ch = np.nonzero((con[1:, s] != con[:-1, s]).any(1))[0]; f = np.arange(n)[:, None]   # where the set of planted points changes, corrections are eased
        inside = np.clip((np.abs(f - ch - .5).min(1) - .5) / max(3 * fps / 30, 2), 0, 1)[:, None] if len(ch) else np.ones((n, 1))
        ease = lambda v: v * inside + gaussian_filter1d(v, 1.3 * fps / 30, axis=0, mode='nearest') * (1 - inside)
        P = rig.fk(G, root); A = P[:, fo]; X = soles(rig, G, root)[:, 3 * s:3 * s + 3]
        # flat phases: turn the foot so that heel and both toes lie on their planted places
        full = (w > 0).all(1); om = np.zeros((n, 3))
        if full.any():
            def frame(Y):
                f = normalize((Y[:, 1] + Y[:, 2]) / 2 - Y[:, 0]); u = normalize(np.cross(f, Y[:, 2] - Y[:, 1])); return np.stack([np.cross(u, f), u, f], -1)
            R = frame(T[full]) @ np.swapaxes(frame(X[full]), -1, -2); v = mat_to_rotvec(R); a = np.linalg.norm(v, axis=-1, keepdims=True)
            om[full] = v * np.minimum(1, .45 / np.maximum(a, 1e-6))
        om = _bridge(om, full, reach); known = full.copy()
        for i, j in ((0, 1), (0, 2), (1, 2)):                            # two planted points: turn the line between them as well
            two = (w.sum(1) == 2) & (w[:, i] > 0) & (w[:, j] > 0)
            if two.any():
                R = rotvec_to_mat(om[two]); x = np.einsum('nij,nj->ni', R, X[two, j] - X[two, i]); v = mat_to_rotvec(rot_between(x, T[two, j] - T[two, i]) @ R)
                a = np.linalg.norm(v, axis=-1, keepdims=True); om[two] = v * np.minimum(1, .45 / np.maximum(a, 1e-6)); known |= two
        om = ease(_bridge(om, known, reach)); Rc = rotvec_to_mat(om); X = A[:, None] + np.einsum('nij,nkj->nki', Rc, X - A[:, None])
        sw = w.sum(1); d = (w[..., None] * (T - X)).sum(1) / np.maximum(sw, 1e-9)[:, None]
        d = ease(_bridge(d, sw > 0, reach)); low = (X[..., 1] + d[:, None, 1]).min(1) - floor
        d[:, 1] += np.maximum(-low, 0)
        h, k, goal = P[:, up], P[:, lo], A + d; u, l = k - h, A - k; l1, l2 = np.linalg.norm(u, axis=-1), np.linalg.norm(l, axis=-1)
        c0 = np.linalg.norm(A - h, axis=-1); c1 = np.clip(np.linalg.norm(goal - h, axis=-1), np.abs(l1 - l2) + .02, (l1 + l2) * .9995); goal = h + normalize(goal - h) * c1[:, None]
        arc = lambda a, b, c: np.arccos(np.clip((a * a + b * b - c * c) / (2 * a * b), -1, 1))
        da = arc(l1, c0, l2) - arc(l1, c1, l2); db = arc(l1, l2, c0) - arc(l1, l2, c1)
        side = G[:, up, :, 0]; axis = np.cross(u, l); m = np.linalg.norm(axis, axis=-1, keepdims=True); side = side * np.where((axis * side).sum(-1, keepdims=True) < 0, -1, 1) if m.max() > 0 else side
        b_ = np.clip(m / (l1 * l2)[:, None] / .10, 0, 1); axis = normalize(axis / np.maximum(m, 1e-9) * b_ + side * (1 - b_))   # a nearly straight knee bends about its own hinge
        Q = np.stack([rot_between(x, y) for x, y in zip(normalize(A - h), normalize(goal - h))])
        G[:, up] = Q @ rotvec_to_mat(axis * da[:, None]) @ G[:, up]; G[:, lo] = Q @ rotvec_to_mat(axis * (da + db)[:, None]) @ G[:, lo]
        G[:, fo] = Rc @ G[:, fo]; G[:, to] = Rc @ G[:, to]
    return G


def recover_translation(rig, G, root, con, fps):
    """Hand-held / travelling camera: find the smooth offset that keeps planted feet still."""
    S = soles(rig, G, root); n = len(G); rows, rhs, ws = [], [], []
    for i in range(6):
        c = con[:, i // 3, i % 3]; k = np.nonzero(c[1:] & c[:-1])[0]
        for q in k:
            rows.append(q); rhs.append(-(S[q + 1, i] - S[q, i]))
    if not rows:
        return root
    rows = np.array(rows); m = len(rows)
    D = csr_matrix((np.r_[np.full(m, -1.), np.ones(m)], (np.r_[np.arange(m), np.arange(m)], np.r_[rows, rows + 1])), (m, n))
    A2 = diags([1., -2., 1.], [0, 1, 2], shape=(n - 2, n)) * (0.25 * (fps / 30) ** 2); d1 = diags([-1., 1.], [0, 1], shape=(n - 1, n)) * 0.03
    M = D.T @ D + A2.T @ A2 + d1.T @ d1 + speye(n) * 1e-7
    b = D.T @ np.array(rhs)
    c = np.stack([spsolve(M.tocsc(), b[:, k]) for k in range(3)], -1)
    return root + c - c[0]


# ---------------------------------------------------------------------------------------------------- hands
def hand_marks(rig, s):
    """The 21 hand points as (local bone index, offset). Bones: 0 = wrist, then 3 per finger."""
    S = 'Left' if s == 0 else 'Right'; b, m = [0], [np.zeros(3)]
    for f in range(5):
        for k in range(3):
            b.append(1 + 3 * f + k); m.append(np.zeros(3))
        b.append(3 + 3 * f); m.append(rig.tips[I[f'{S}Hand{FINGERS[f]}3']])
    return np.array(b), np.array(m)


def solve_hand(s, cams, tg, rig, G, root, opt, fps):
    """Wrist + 15 finger joints of one hand; the wrist position comes from the body, orientation is refined here."""
    n = len(G); J = np.array(HAND_JOINTS[s]); par = np.array([-1 if k == 0 else (0 if (k - 1) % 3 == 0 else k - 1) for k in range(16)])
    wrist = rig.fk(G, root)[:, J[0]]
    bones, marks = hand_marks(rig, s); sg = 1.0 if s == 0 else -1.0
    f30 = 30.0 / fps; parts = []; q_all = np.zeros(n); any_ok = np.zeros(n)
    # start from the 3D network; where no hand crop was accepted, hold the interpolation of accepted frames
    G0 = G.copy()
    ok3 = np.zeros((len(cams), n), bool)
    for ci, t in enumerate(tg):
        if t is None:
            continue
        ok3[ci] = t['hand_ok'][:, s]
    src = next((t for ci, t in enumerate(tg) if t is not None and ok3[ci].any()), next(t for t in tg if t is not None))
    ci = next(i for i, t in enumerate(tg) if t is src)
    Gt = src['G'][:, J].copy(); k = np.nonzero(ok3[ci])[0]
    if len(k):
        L = np.swapaxes(Gt[:, :1], -1, -2) @ Gt
        L = fill_rot(L[k], k, n); Gt = Gt[:, :1] @ L
    G0[:, J] = Gt
    for a, b in windows(n):
        p = Problem(par, rig.offsets[J], G0[a:b, J], wrist[a:b])
        for ci, (cam, t) in enumerate(zip(cams, tg)):
            r, i = cam.raw, cam.i[a:b]
            _, z = cam.project(wrist[a:b, None], a, b); z = z[:, 0]; m2px = z / cam.K[0, 0]
            size = 0.19 / np.maximum(m2px, 1e-6)                        # hand length in pixels
            vis = np.clip((size - 14) / 40, 0, 1) * cam.ok[a:b]
            mp = r.hands[i, s]; ms = r.hands_s[i, s]
            wmp = np.isfinite(mp).all(-1) * np.clip((ms - .15) / .45, 0, 1)[:, None] * vis[:, None]
            rt = cam.kp_raw[a:b, (91 if s == 0 else 112):(112 if s == 0 else 133)]
            wrt = score_weight(rt[..., 2]) * vis[:, None] * 0.35
            # independent detectors must agree; a landmark set that jumped to the other hand is dropped
            with warnings.catch_warnings():                              # frames without any confident point stay NaN on purpose
                warnings.simplefilter('ignore', RuntimeWarning)
                d = np.nanmedian(np.where(rt[..., 2] > .4, np.linalg.norm(np.nan_to_num(mp) - rt[..., :2], axis=-1), np.nan), 1)
            clash = np.nan_to_num(d) > 0.22 * size; better = ms > .55 * rt[..., 2].mean(1)
            wmp = wmp * np.where(clash & ~better, 0.0, 1.0)[:, None]; wrt = wrt * np.where(clash & better, 0.0, 1.0)[:, None]
            sig = 0.004
            px = np.maximum(1.0, 0.012 * size) * m2px
            k2 = (sig / np.sqrt(0.0035 ** 2 + px ** 2))[:, None] ** 2
            p.add_projection(bones, marks, mp, wmp * k2, cam.K, cam.R[a:b], cam.t[a:b], sig)
            p.add_projection(bones, marks, rt[..., :2], wrt * k2, cam.K, cam.R[a:b], cam.t[a:b], sig)
            if t is not None:
                sel = np.nonzero(t['sel'])[0]; kk = t['k'] - a; g = (kk >= 0) & (kk < b - a)
                h2 = np.full((b - a, 21, 2), np.nan)
                h2[kk[g]] = _order21(r.sam_hand2d[sel[g], s], s)
                ok = ok3[ci][a:b]
                p.add_projection(bones, marks, h2, (np.isfinite(h2).all(-1) * ok[:, None]) * k2, cam.K, cam.R[a:b], cam.t[a:b], sig)
                gap2 = t['gap'][a:b] ** 2 * 1.5
                wr = np.repeat((ok * cam.ok[a:b] * 1.0)[:, None], 16, 1) * (0.14 ** 2 / (0.14 ** 2 + gap2))[:, None]
                wr = wr + (~ok)[:, None] * np.r_[0.10, np.full(15, 0.0)]
                Gk = Gt[a:b] if t is src else t['G'][a:b][:, J]
                p.add_rotation(Gk, np.maximum(wr, 1e-3), np.r_[0.12, np.full(15, 0.14)])
                q_all[a:b] = np.maximum(q_all[a:b], ok * (0.35 + 0.65 * vis) * (0.14 ** 2 / (0.14 ** 2 + gap2)) ** .5)
            q_all[a:b] = np.maximum(q_all[a:b], 0.75 * wmp.mean(1))
        # relaxed pose keeps unobserved fingers natural
        p.root_prior = (wrist[a:b], np.full((b - a, 1), 1 / 0.03 ** 2))
        for f in range(5):
            for k_ in (1, 2):
                c = 1 + 3 * f + k_
                if f:
                    p.add_hinge(c, [0, 0, -sg], 0.05, (-0.12, 2.0))
                else:
                    p.add_hinge(c, thumb_axis(rig, s), 0.12, (-0.6, 1.5))
        p.set_smooth(np.r_[0.09, np.full(15, 0.10)] * f30 ** 2 / opt['smooth'], np.full(3, 0.02) * f30 ** 2)
        p.solve(6)
        parts.append(((a, b), p.G, p.root))
    Gh, _ = merge(parts, n, 16)
    out = G.copy(); out[:, J] = Gh
    return out, np.clip(q_all, 0, 1)


def fit_hand_lengths(rig, cams, tg, G, root, opt, fps, rounds=4):
    """Finger and palm lengths of this person from all frames of the clip (the 3D network only knows an average hand).

    Alternates pose and lengths: with fixed directions the image position is linear in the 20 bone lengths. Both hands share them.
    """
    seen = sum(float((np.isfinite(c.raw.hands[c.i]).all((-1, -2)) & c.ok[:, None]).sum()) for c in cams)
    if seen < 6:
        return rig
    n = len(G); use = np.arange(n) if n <= 360 else np.unique(np.linspace(0, n - 1, 360).astype(int))
    acc = np.ones(20)
    for it in range(rounds):
        H, g = np.zeros((20, 20)), np.zeros(20)
        for s in (0, 1):
            J = np.array(HAND_JOINTS[s]); bones, marks = hand_marks(rig, s)
            Gh = solve_hand(s, cams, tg, rig, G, root, opt, fps)[0]; W = rig.fk(Gh, root)
            V = np.zeros((n, 21, 20, 3))                                 # derivative of each point by each length factor
            for f in range(5):
                o = [Gh[:, J[0]] @ rig.offsets[J[1 + 3 * f]]] + [Gh[:, J[1 + 3 * f + k]] @ (rig.offsets[J[2 + 3 * f + k]] if k < 2 else marks[4 + 4 * f]) for k in range(3)]
                for k in range(4):
                    for m in range(k, 4):
                        V[:, 1 + 4 * f + m, 4 * f + k] = o[k]
            X = W[:, J[bones]] + np.einsum('nmij,mj->nmi', Gh[:, J[bones]], marks)
            for cam in cams:
                mp, q = cam.raw.hands[cam.i, s], cam.raw.hands_s[cam.i, s]
                c = np.einsum('nij,nmj->nmi', cam.R, X) + cam.t[:, None]; z = np.maximum(c[..., 2], .05); f_ = cam.K[0, 0]
                r = np.nan_to_num((mp - cam.K[:2, 2]) / f_ - c[..., :2] / z[..., None]) * z[..., None]
                VC = np.einsum('nij,nmkj->nmki', cam.R, V); A_ = VC[..., :2] - (c[..., None, :2] / z[..., None, None]) * VC[..., 2:]
                e = np.linalg.norm(r, axis=-1); size = 0.19
                w = np.isfinite(mp).all(-1) * (cam.ok * np.clip((q - .35) / .35, 0, 1))[:, None] / np.maximum(e / .008, 1) * np.where(np.median(e, 1) > .3 * size, 0, 1)[:, None]
                w = w * np.clip((size * f_ / z[:, 0] - 14) / 40, 0, 1)[:, None]
                sw = np.maximum(w.sum(1, keepdims=True), 1e-6)             # the wrist itself may shift
                r = r - (w[..., None] * r).sum(1, keepdims=True) / sw[..., None]; A_ = A_ - (w[..., None, None] * A_).sum(1, keepdims=True) / sw[..., None, None]
                k = use; H += np.einsum('nm,nmka,nmla->kl', w[k], A_[k], A_[k], optimize=True) / .008 ** 2 / 4; g += np.einsum('nm,nmka,nma->k', w[k], A_[k], r[k], optimize=True) / .008 ** 2 / 4
        # prior: overall hand size +-15 %, single bones another +-9 %
        P = np.linalg.inv(np.full((20, 20), .15 ** 2) + np.eye(20) * .09 ** 2)
        d = np.linalg.solve(H + P, g - P @ (acc - 1)).clip(-.15, .15); new = (acc + d).clip(.7, 1.5); k_ = new / acc; acc = new
        for s, S in enumerate(('Left', 'Right')):
            for f, F_ in enumerate(FINGERS):
                for k in range(3):
                    rig.offsets[I[f'{S}Hand{F_}{k + 1}']] *= k_[4 * f + k]
                rig.tips[I[f'{S}Hand{F_}3']] = rig.tips[I[f'{S}Hand{F_}3']] * k_[4 * f + 3]
        if np.abs(d).max() < .01:
            break
    rig.hand_scale = acc
    return rig


def _order21(p, s):
    """SAM hand key points (thumb tip first, wrist last) -> wrist-first order."""
    return p[..., np.array(HAND70[1]) - 21, :]


def thumb_axis(rig, s):
    S = 'Left' if s == 0 else 'Right'
    a = rig.offsets[I[f'{S}HandThumb2']]; q = rig.offsets[I[f'{S}HandPinky1']] - rig.offsets[I[f'{S}HandThumb1']]
    return normalize(np.cross(a, q))


def spread_twist(G, frac):
    """Share wrist pronation with the forearm so skinned forearms do not collapse at the wrist."""
    out = G.copy()
    for S, sg in (('Left', 1.), ('Right', -1.)):
        f, h = I[S + 'ForeArm'], I[S + 'Hand']; ax = np.array([sg, 0, 0])
        L = np.swapaxes(G[:, f], -1, -2) @ G[:, h]
        tw = np.unwrap(twist_angle(L, ax))
        tw -= 2 * np.pi * np.round(np.median(tw) / (2 * np.pi))
        out[:, f] = G[:, f] @ rotvec_to_mat(ax[None] * (np.clip(tw, -2.6, 2.6) * frac)[:, None])
    return out


def calm(G, root, fps, strength=1.0):
    """Removes measurement shiver where the body is still and leaves real motion alone.

    The residual to a zero-phase smoothed copy is kept in full when it is larger than the known noise level (about one degree)
    and dropped when it is below it, so fast moves lose neither height nor timing.
    """
    if strength <= 0 or len(G) < 5:
        return G, root
    w = 2.2 * fps / 30 * strength ** .5; par = np.array(PARENTS); L = G.copy()
    L[:, 1:] = np.swapaxes(G[:, par[1:]], -1, -2) @ G[:, 1:]
    q = mat_to_quat(L.reshape(-1, 3, 3)).reshape(*L.shape[:2], 4)
    flip = np.cumprod(np.where((q[1:] * q[:-1]).sum(-1) < 0, -1.0, 1.0), 0); q[1:] *= flip[..., None]
    sm = gaussian_filter1d(q, w, axis=0, mode='nearest'); S = quat_to_mat(sm / np.linalg.norm(sm, axis=-1, keepdims=True))
    r = mat_to_rotvec((np.swapaxes(S, -1, -2) @ L).reshape(-1, 3, 3)).reshape(*L.shape[:2], 3)
    a = gaussian_filter1d((r ** 2).sum(-1), w, axis=0, mode='nearest'); keep = a ** 2 / (a ** 2 + np.radians(1.2 * strength) ** 4)
    L = S @ rotvec_to_mat((r * keep[..., None]).reshape(-1, 3)).reshape(L.shape); G = L.copy()
    for j in range(1, len(par)):
        G[:, j] = G[:, par[j]] @ L[:, j]
    sr = gaussian_filter1d(root, w, axis=0, mode='nearest'); d = root - sr; a = gaussian_filter1d((d ** 2).sum(-1), w, mode='nearest')
    return G, sr + d * (a ** 2 / (a ** 2 + (.0025 * strength) ** 4))[:, None]


# ---------------------------------------------------------------------------------------------------- whole take
def solve(raws, mhr, opt=None, rig=None, extrinsics=None, shifts=None, progress=None):
    """raws: list of Raw (one per camera, first = reference). Returns Motion."""
    opt = {**DEFAULTS, **(opt or {})}
    say = progress or (lambda f, s: None)
    raws = raws if isinstance(raws, (list, tuple)) else [raws]
    r0 = raws[0]; fps = r0.fps
    span = np.nonzero(r0.seen)[0]; first, last = int(span[0]), int(span[-1]) + 1
    n = last - first
    say(0.02, 'Beden ölçüleri')
    rig = rig or subject(mhr, raws, opt['height'])
    ignore = np.zeros(n, bool)
    for a, b in opt['ignore']:
        ignore[max(a - first, 0):max(b - first + 1, 0)] = True
    # cameras: reference camera at the origin of a y-up world
    from .video import camera_rotations
    cams, moving = [], False
    for ci, r in enumerate(raws):
        sh = first + (0 if shifts is None else int(shifts[ci]))
        if extrinsics is None or ci == 0:
            Rm, mv = camera_rotations(r.H, r.K, r.w, r.h) if opt['camera_moves'] != 'sabit' and len(raws) == 1 else (np.repeat(np.eye(3)[None], r.n, 0), False)
            moving |= mv
            R = Rm[np.clip(np.arange(n) + sh, 0, r.n - 1)] @ FLIP
            cams.append(Cam(r, R, np.zeros(3), sh, n))
        else:
            R, t = extrinsics[ci]
            cams.append(Cam(r, R, t, sh, n))
    for c in cams:
        c.kp[ignore] = 0; c.ok &= ~ignore
    tg = [targets(c, rig, n, ignore) for c in cams]
    if all(t is None for t in tg):
        raise UserError('Bu aralıkta kullanılabilir kişi bulunamadı.')
    base = next(t for t in tg if t is not None)
    G, root = base['G'].copy(), base['root'].copy()
    if len(cams) > 1:
        root = np.mean([t['root'] for t in tg if t is not None], 0)
    # legs visible?
    leg = np.max([c.kp[:, [13, 14, 15, 16], 2].mean(1) * c.ok for c in cams], 0)
    legs_seen = median_filter(leg, 5) > 0.35
    for c in cams:
        S = rig.fk(G, root); X = S[:, [I[b] for _, _, b, _ in BODY2D]] + np.einsum('nmij,mj->nmi', G[:, [I[b] for _, _, b, _ in BODY2D]], np.array([rig.mark[(b, m)] for _, m, b, _ in BODY2D]))
        uv, _ = c.project(X); fix_swaps(c, uv, c.raw.box[c.i, 3] - c.raw.box[c.i, 1])
    say(0.1, 'Gövde çözümü (1/2)')
    G, root = solve_body(cams, tg, rig, G, root, opt, fps, iters=8)
    floor = 0.0; con = np.zeros((n, 2, 3), bool); forced = np.zeros((n, 2), bool)
    grounded = legs_seen.mean() > 0.3
    if opt['floor']:
        up = estimate_up(rig, G, root, fps, legs_seen); v, trust = up_from_lines(cams, up); up = normalize(up * (1 - trust) + v * trust)
        W = rot_between(up, np.array([0, 1.0, 0]))
        G, root = move_world(W, root[0].copy(), G, root, cams, tg)
    if grounded and opt['contacts']:
        say(0.45, 'Ayak temasları')
        S = soles(rig, G, root); low = S[legs_seen][..., 1].min(1); floor = float(np.percentile(low, 15))
        con = detect_contacts(rig, G, root, cams, fps, legs_seen, floor)
        if con.any():
            y = S[..., 1].reshape(n, 2, 3)[con]; floor = float(np.median(y[y < np.percentile(y, 60) + 0.03]))
            con = detect_contacts(rig, G, root, cams, fps, legs_seen, floor)
        if moving and opt['camera_moves'] != 'donuyor' and con.any():
            r2 = recover_translation(rig, G, root, con, fps)
            d = r2 - root
            if np.linalg.norm(d, axis=1).max() > 0.25 or opt['camera_moves'] == 'geziyor':
                for c in cams:                                           # the camera carries the same offset, so pixels still match
                    c.t = c.t - np.einsum('nij,nj->ni', c.R, d)
                root = r2
        if opt['contact_edit'] is not None:
            for a, b, side, on in opt['contact_edit']:
                con[max(a - first, 0):max(b - first + 1, 0), side] = on; forced[max(a - first, 0):max(b - first + 1, 0), side] = on
        say(0.55, 'Gövde çözümü (2/2)')
        if con.any():
            for _ in range(2):
                ft = foot_targets(rig, G, root, con, floor)
                G, root = solve_body(cams, tg, rig, G, root, opt, fps, foot=ft, iters=4)
    if not grounded:                                                    # head-and-shoulders shot: stand the legs up
        L = np.eye(3)
        fwd = G[:, 0] @ np.array([0, 0, 1.0]); yaw = np.arctan2(fwd[:, 0], fwd[:, 2]); yaw = uniform_filter1d(np.unwrap(yaw), max(int(fps), 3), mode='nearest')
        for j in LEGS:
            G[:, j] = axis_mat(1, yaw)
        S = soles(rig, G, root); floor = float(np.median(S[..., 1].min(1)))
    hq = np.zeros((n, 2))
    if opt['fingers']:
        say(0.62, 'El ölçüleri')
        rig = fit_hand_lengths(rig, cams, tg, G, root, opt, fps)
        for s in (0, 1):
            say(0.7 + 0.1 * s, 'Parmaklar (%s)' % ('sol' if s == 0 else 'sağ'))
            G, hq[:, s] = solve_hand(s, cams, tg, rig, G, root, opt, fps)
    G, root = calm(G, root, fps, opt['smooth'])
    if grounded and opt['contacts']:
        G = lock_feet(rig, G, root, con, floor, fps, forced)
    body_err, body_q = reprojection_quality(cams, rig, G, root, legs_seen)
    G = spread_twist(G, opt['twist'])
    say(0.9, 'Yüz ve gözler')
    from .face import solve_face
    face, gaze, fq, gq, finfo = solve_face(cams, G[:, I['Head']], fps, opt, first)
    # final world: floor at 0, start at the origin facing +Z
    o = np.array([root[0, 0], floor, root[0, 2]]); Y = np.eye(3)
    if opt['face_front']:
        m = max(1, int(0.3 * fps)); f = normalize((G[:m, 0] @ np.array([0, 0, 1.0])).mean(0)); Y = axis_mat(1, -np.arctan2(f[0], f[2]))
    G, root = move_world(Y, o, G, root, cams, [])
    conf = dict(govde=body_q, sol_el=hq[:, 0], sag_el=hq[:, 1], yuz=fq, gozler=gq)
    for k in conf:
        conf[k] = np.where(ignore, 0, conf[k])
    meta = dict(hip_height=float(rig.hip_height), height=rig.height, first=first, moving_camera=bool(moving), legs=bool(grounded), reproj_px=float(np.median(body_err)), **finfo)
    mo = Motion(fps, G, root, rig.offsets, face, gaze, conf, con.any(2), rig_extra(rig), meta)
    mo.cams = [(c.K, c.R, c.t, c.shift) for c in cams]; mo.rig = rig
    say(1.0, 'Bitti')
    return mo


def reprojection_quality(cams, rig, G, root, legs_seen):
    b = [I[x] for _, _, x, _ in BODY2D]; X = rig.fk(G, root)[:, b] + np.einsum('nmij,mj->nmi', G[:, b], np.array([rig.mark[(x, m)] for _, m, x, _ in BODY2D]))
    err, q = [], []
    use = [i for i, (c, *_) in enumerate(BODY2D) if 5 <= c <= 22 and c not in (11, 12)]
    for c in cams:
        uv, z = c.project(X); kp = c.kp[:, [i for i, *_ in BODY2D]]; w = score_weight(kp[..., 2])[:, use]
        w = w * np.where(np.array([BODY2D[i][0] >= 13 for i in use]), legs_seen[:, None], 1.0)          # legs outside the picture do not count
        d = np.linalg.norm(uv - kp[..., :2], axis=-1)[:, use]; mm = d * z[:, use] / c.K[0, 0]
        e = (d * w).sum(1) / np.maximum(w.sum(1), 1e-3); em = (mm * w).sum(1) / np.maximum(w.sum(1), 1e-3)
        err.append(np.where(w.sum(1) > 1, e, np.nan)); q.append(np.where(c.ok, np.exp(-(em / 0.05) ** 2) * np.clip(w.sum(1) / np.where(legs_seen, len(use), sum(BODY2D[i][0] < 13 for i in use)) * 1.4, 0, 1), 0))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        e = np.nanmin(np.array(err), 0) if np.isfinite(err).any() else np.zeros(len(G))
    return np.nan_to_num(e), np.max(q, 0)
