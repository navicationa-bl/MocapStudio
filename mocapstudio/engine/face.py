"""Clip-level face solve: person-specific neutral face, head pose, 52 ARKit weights, gaze and blinks.

The landmark network's own blendshape scores miss many shapes and its depth is only a guess, so the 2D landmarks of the whole
clip are explained with one 3D neutral face of the person, a perspective head pose per frame and a shape basis measured on a
ICT-FaceKit scans rendered with known truth and seen through the same network (data/face_model.npz).
"""
import os
import numpy as np
from scipy.ndimage import median_filter, gaussian_filter1d, grey_closing
from .facehand import ARKIT, A, DATA, RIGID, LID_L, LID_R, kabsch, load_canonical
from .rot import rotvec_to_mat, mat_to_rotvec, normalize, rot_between
from .skeleton import FLIP

_B = None
# shapes the bundle solves; blinks and look directions come from the lids and irises
EYEISH = [i for i, n in enumerate(ARKIT) if n.startswith(('eyeLook', 'eyeBlink'))]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
OFF = [A['tongueOut'], A['mouthClose']]
# how much the network's own score counts next to the landmark geometry, per shape (relative weight)
HINT = {'jawOpen': .3, 'mouthSmileLeft': .5, 'mouthSmileRight': .5, 'mouthPucker': 1.0, 'mouthFunnel': .6, 'browDownLeft': .3, 'browDownRight': .3,
        'browInnerUp': .15, 'browOuterUpLeft': .3, 'browOuterUpRight': .3, 'mouthLeft': .3, 'mouthRight': .3, 'eyeSquintLeft': .5, 'eyeSquintRight': .5,
        'mouthUpperUpLeft': .4, 'mouthUpperUpRight': .4, 'mouthLowerDownLeft': .4, 'mouthLowerDownRight': .4, 'mouthRollLower': .6, 'mouthRollUpper': .6,
        'mouthShrugLower': .6, 'mouthShrugUpper': .6, 'mouthPressLeft': .4, 'mouthPressRight': .4, 'mouthStretchLeft': .4, 'mouthStretchRight': .4,
        'jawLeft': .3, 'jawRight': .3}


# movements people rarely make need stronger evidence than everyday ones
RARE = np.ones(52)
for _k, _v in {'jawForward': 4, 'jawLeft': 3, 'jawRight': 3, 'mouthDimple': 2, 'noseSneer': 1.5, 'cheekPuff': 2, 'mouthLeft': 2, 'mouthRight': 2, 'mouthShrugUpper': 2, 'mouthShrugLower': 1.5, 'cheekSquint': 1.5,
               'mouthRoll': 1.3, 'eyeSquint': 1.5}.items():
    for _i, _n in enumerate(ARKIT):
        if _n.startswith(_k):
            RARE[_i] = _v
PAIR = np.array([ARKIT.index(n.replace('Left', '#').replace('Right', 'Left').replace('#', 'Right')) if n.endswith(('Left', 'Right')) and n[:-4] not in ('jaw', 'mouth') and n[:-5] not in ('jaw', 'mouth') else -1
                 for n in ARKIT])


def basis():
    global _B
    if _B is None:
        z = np.load(os.environ.get('MOCAP_FACE') or os.path.join(DATA, 'face_model.npz'))
        _B = dict(N=z['neutral'].astype(float), B=z['shapes'].astype(float), ID=z['identity'].astype(float), sd=z['noise'].astype(float) if 'noise' in z.files else np.full(478, .04), view=z['view'].astype(float) if 'view' in z.files else np.zeros((7, 478, 3)), eye=z['eye'], eye_id=z['eye_id'],
                  iris_r=float(z['iris_r']), wy=z['gaze_yaw'], wp=z['gaze_pitch'])
    return _B


def _proj(K, X):
    z = np.maximum(X[..., 2:], 1e-3)
    return X[..., :2] / z * [K[0, 0], K[1, 1]] + K[:2, 2]


# lam: sparsity, rho: time coupling, hint: trust in network scores, s2: landmark variance (correlated noise, hence large)
CFG = dict(lam=0.8, rho=1.5, hint=0.0, ridge=4.0, s2=0.3, nobs=30.0, s2n=0.3, ids=1.0, free=0.06, reb=0.0, soft=0.25, pprior=0.0, view=1.0, rare=1.0, pair=5.0, lips=3.0)


class FaceFit:
    """Alternating bundle over frames. Units: canonical centimetres; camera axes x right, y down, z forward."""

    def __init__(self, px, K, R0, scale0, hint, view_w, neutral_mask=None):
        b = basis(); self.B = b['B'].copy(); self.B[OFF] = 0; self.px, self.K, self.n = px, K, len(px)
        self.hint, self.neutral_mask = hint, neutral_mask
        w = 1 / (b['sd'] ** 2 + 0.035 ** 2); w[468:] = 0
        self.lw = w / np.median(w[:468]); self.vw = view_w
        rig = np.full(478, CFG['soft']); rig[RIGID] = 1.5; rig[[1, 2, 4, 5, 6, 8, 9, 168, 195, 197]] = 1.5; rig[468:] = 0
        chin = b['N'][:, 1] < b['N'][61, 1] + 1.0
        rig[chin] = CFG['soft'] * .3
        self.pw = rig * np.minimum(self.lw, 2)
        f = K[0, 0]; z = f / scale0; c = px[:, RIGID].mean(1)
        ray = np.c_[(c - K[:2, 2]) / f, np.ones(self.n)]                 # the network sees a centred crop: undo its viewing direction
        self.R = rot_between(np.array([0, 0, 1.0]), normalize(ray)) @ FLIP @ R0          # canonical -> camera (OpenCV)
        self.Rnet = self.R.copy()
        self.t = np.zeros((self.n, 3)); m = b['N'][RIGID].mean(0)
        self.t[:, 2] = z; self.t[:, :2] = (c - K[:2, 2]) / f * z[:, None]; self.t -= self.R @ m * [1, 1, 0]
        self.prior = np.array([1.0, 1, 1]) * CFG['pprior']
        self.a = np.zeros(len(b['ID'])); self.dN = np.zeros((478, 3))
        self.N = b['N'].copy(); self.w = np.zeros((self.n, 52)); self.V = np.zeros((self.n, 478, 3)); self.bend()

    def bend(self):
        """The landmark network shifts its points systematically with the viewing angle; the shift was measured on scans with known truth."""
        if CFG['view']:
            v = normalize(-np.einsum('nji,nj->ni', self.R, self.t) - self.N[RIGID].mean(0)); x, y = v[:, 0].clip(-.62, .62), v[:, 1].clip(-.4, .4)
            self.V = CFG['view'] * np.einsum('nf,fkc->nkc', np.stack([np.ones(self.n), x, y, x * x, y * y, x * y, x ** 3], 1), basis()['view'])

    def shape(self):
        return self.N[None] + self.V + np.einsum('nk,kij->nij', self.w, self.B)

    def pose(self, iters=3):
        self.bend(); X0 = self.shape()
        for _ in range(iters):
            RX = np.einsum('nij,nkj->nki', self.R, X0); X = RX + self.t[:, None]; z = X[..., 2]
            r = _proj(self.K, X) - self.px
            f = self.K[0, 0]; J = np.zeros((self.n, 478, 2, 6))
            Jx = np.zeros((self.n, 478, 2, 3)); Jx[..., 0, 0] = Jx[..., 1, 1] = f / z; Jx[..., 0, 2] = -f * X[..., 0] / z ** 2; Jx[..., 1, 2] = -f * X[..., 1] / z ** 2
            x, y, q = RX[..., 0], RX[..., 1], RX[..., 2]; o = np.zeros_like(x)
            Sk = np.stack([np.stack([o, q, -y], -1), np.stack([-q, o, x], -1), np.stack([y, -x, o], -1)], -2)      # d(w x RX)/dw
            J[..., :3] = Jx @ Sk; J[..., 3:] = Jx
            pxcm = f / self.t[:, 2]; e = np.linalg.norm(r, axis=-1) / pxcm[:, None]
            W = self.pw * self.vw * np.where(e > .25, .25 / np.maximum(e, 1e-9), 1)
            JW = J * W[..., None, None]
            H = np.einsum('nkai,nkaj->nij', JW, J); g = np.einsum('nkai,nka->ni', JW, r)
            # the network's 3D is good at pitch, the projection fit at yaw and roll
            pr = self.R @ np.diag(self.prior) @ np.swapaxes(self.R, -1, -2) * (pxcm ** 2)[:, None, None]
            H[:, :3, :3] += pr; g[:, :3] += np.einsum('nij,nj->ni', pr, mat_to_rotvec(self.R @ np.swapaxes(self.Rnet, -1, -2)))
            H += np.eye(6) * 1e-6 * np.trace(H, axis1=1, axis2=2)[:, None, None]
            d = -np.linalg.solve(H, g[..., None])[..., 0]
            self.R = rotvec_to_mat(d[:, :3]) @ self.R; self.t += d[:, 3:]

    def _lin(self):
        """2x3 projection rows in centimetres: residual_cm ~ P (X - N) - y."""
        X = np.einsum('nij,nkj->nki', self.R, self.N[None] + self.V) + self.t[:, None]; z = X[..., 2]; k = self.t[:, None, 2] / z
        P = np.zeros((self.n, 478, 2, 3))
        R = self.R
        P[..., 0, :] = k[..., None] * R[:, None, 0] - (k * X[..., 0] / z)[..., None] * R[:, None, 2]
        P[..., 1, :] = k[..., None] * R[:, None, 1] - (k * X[..., 1] / z)[..., None] * R[:, None, 2]
        y = (self.px - _proj(self.K, X)) * (self.t[:, 2] / self.K[0, 0])[:, None, None]
        return P, y

    def weights(self, sweeps=40):
        lam, rho, hint_w, ridge, s2 = CFG['lam'], CFG['rho'], CFG['hint'], CFG['ridge'], CFG['s2']
        P, y = self._lin(); act = [k for k in range(52) if k not in OFF]
        W = self.lw * self.vw; W = W * np.where(np.isin(np.arange(478), LIPS), CFG['lips'], 1)
        r0 = np.linalg.norm(y - np.einsum('nkab,nkb->nka', P, np.einsum('nk,kij->nij', self.w, self.B)), axis=-1)
        W = W * np.where(r0 > .3, .3 / np.maximum(r0, 1e-9), 1)
        Q = np.empty((self.n, 52, 52)); c = np.empty((self.n, 52))
        for i in range(self.n):
            M = np.einsum('kab,skb->ska', P[i], self.B) * np.sqrt(W[i])[None, :, None]; M = M.reshape(52, -1)
            Q[i] = M @ M.T; c[i] = M @ (y[i] * np.sqrt(W[i])[:, None]).ravel()
        Q /= s2; c /= s2
        d = np.einsum('nii->ni', Q).copy()
        hw = np.zeros(52)
        for k, g in HINT.items():
            hw[A[k]] = hint_w * g * np.median(d[:, A[k]])
        rare = 1 + (RARE - 1) * CFG['rare']; pair = CFG['pair']
        c += hw * self.hint - lam * rare
        d += hw + ridge * rare
        w = self.w
        fix = self.neutral_mask
        for s in range(sweeps):
            for k in act:
                nb = np.zeros(self.n); cnt = np.zeros(self.n)
                nb[1:] += w[:-1, k]; cnt[1:] += 1; nb[:-1] += w[1:, k]; cnt[:-1] += 1
                if PAIR[k] >= 0 and pair:
                    nb = nb + w[:, PAIR[k]] * pair / rho; cnt = cnt + pair / rho
                g = c[:, k] - np.einsum('nj,nj->n', Q[:, k], w) + Q[:, k, k] * w[:, k] + rho * nb
                w[:, k] = np.clip(g / (d[:, k] + rho * cnt), 0, 1.15)
                if fix is not None:
                    w[fix, k] = 0
        self.w = w

    def neutral(self):
        """Identity of the person: 100 statistical shape modes from real scans plus a small free residual."""
        b = basis(); P, y = self._lin(); W = self.lw * self.vw
        ex = np.einsum('nk,kij->nij', self.w, self.B)
        r = y + np.einsum('nkab,kb->nka', P, self.N) - np.einsum('nkab,nkb->nka', P, ex)              # observation of N itself
        e = np.linalg.norm(r - np.einsum('nkab,kb->nka', P, self.N), axis=-1)
        q = W * np.where(e > .2, .2 / np.maximum(e, 1e-9), 1) / (1 + 2 * np.clip(self.w, 0, 1).sum(1))[:, None]
        q = q * min(1.0, CFG['nobs'] / max(q.mean() * self.n, 1e-9)) / CFG['s2n']
        H = np.einsum('nk,nkab,nkac->kbc', q, P, P); g = np.einsum('nk,nkab,nka->kb', q, P, r)
        ID = b['ID']; m = len(ID)
        HI = np.einsum('kbc,mkc->mkb', H, ID)
        A_ = np.einsum('mkb,qkb->mq', HI, ID) + np.eye(m) / CFG['ids'] ** 2
        c = np.einsum('mkb,kb->m', ID, g - np.einsum('kbc,kc->kb', H, b['N'] + self.dN))
        self.a = np.linalg.solve(A_, c)
        N = b['N'] + np.einsum('m,mkb->kb', self.a, ID)
        L = np.eye(3) / np.array([CFG['free'], CFG['free'], CFG['free']]) ** 2
        self.dN = np.linalg.solve(H + L, (g - np.einsum('kbc,kc->kb', H, N))[..., None])[..., 0]
        self.dN[468:] = 0
        self.N = N + self.dN

    def rebase(self, q=6):
        """An expression that never returns to zero in the clip is part of this person's resting face - unless the network insists."""
        lo = np.percentile(self.w, q, axis=0); h = np.percentile(self.hint, q, axis=0)
        lo = np.where([ARKIT[k] in HINT for k in range(52)], np.maximum(lo - h, 0), lo); lo[EYEISH] = 0
        self.dN = self.dN + CFG['reb'] * np.einsum('k,kij->ij', lo, self.B); self.w = np.maximum(self.w - lo, 0); self.N = basis()['N'] + np.einsum('m,mkb->kb', self.a, basis()['ID']) + self.dN

    def run(self, rounds=8):
        self.pose(6)
        for r in range(rounds):
            self.neutral(); self.pose(3); self.weights(sweeps=12 if r < rounds - 1 else 40)
            if 2 <= r < rounds - 1 and self.neutral_mask is None:
                self.rebase()
            self.pose(3)
        P, y = self._lin(); r = y - np.einsum('nkab,nkb->nka', P, np.einsum('nk,kij->nij', self.w, self.B))
        self.rms = np.sqrt((np.linalg.norm(r[:, :468], axis=-1) ** 2 * self.vw[:, :468]).sum(1) / np.maximum(self.vw[:, :468].sum(1), 1))
        return self


def normals():
    v, f, _ = load_canonical()
    n = np.zeros_like(v); fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    n = normalize(n); n *= np.sign(n[1, 2])
    return np.concatenate([n, np.tile([0, 0, 1.0], (10, 1))])


def view_weights(Rcam, t):
    """Landmarks turned away from the camera are guesses of the network; fade them out."""
    d = normalize(-t)[:, None]
    c = (np.einsum('nij,kj->nki', Rcam, normals()) * d).sum(-1)
    return np.clip((c - 0.05) / 0.45, 0.02, 1) ** 1.5


def fit_faces(px, bs, R0, scale0, K, neutral_mask=None, conf=None, local=None):
    """px (N,478,2) of the frames with a detected face. Returns FaceFit."""
    hint = np.zeros_like(bs, float)
    for k in HINT:                                                      # remove this person's constant false positive
        v = bs[:, A[k]]; base = v[neutral_mask].mean() if neutral_mask is not None and neutral_mask.any() else min(np.percentile(v, 12), .4)
        hint[:, A[k]] = np.clip((v - base) / (1 - base), 0, 1)
    ff = FaceFit(px, K, R0, scale0, hint, np.ones((len(px), 478)), neutral_mask)
    ff.pose(4)
    ff.vw = view_weights(ff.R, ff.t) * (1.0 if conf is None else np.clip(conf, .05, 1)[:, None])
    return ff.run()


# ---------------------------------------------------------------------------------------------------- eyes
def eye_centres(ff):
    b = basis()
    return b['eye'] + np.einsum('m,mei->ei', ff.a, b['eye_id'])


def gaze_features(px, bs, iris, ear, view):
    """Mirror-odd features for yaw and mirror-even ones for pitch. view: unit direction head -> camera in head axes."""
    q = lambda k: bs[:, A[k]]
    H = (q('eyeLookOutLeft') - q('eyeLookInLeft') + q('eyeLookInRight') - q('eyeLookOutRight')) / 2
    D = (q('eyeLookUpLeft') + q('eyeLookUpRight') - q('eyeLookDownLeft') - q('eyeLookDownRight')) / 2
    ax = normalize(px[:, 263] - px[:, 33]); up = normalize(np.stack([ax[:, 1], -ax[:, 0]], 1)); h = normalize(ax[:, :2]); hx, hy = [], []
    for k, (ic, inn, ou) in enumerate(((473, 362, 263), (468, 133, 33))):
        w = np.linalg.norm(px[:, inn] - px[:, ou], axis=1)[:, None]; mid = (px[:, inn, :2] + px[:, ou, :2]) / 2
        for src in (px[:, ic, :2], iris[:, k, :2]):
            d = (src - mid) / w; hx.append((d * h).sum(1)); hy.append((d * up).sum(1))
    hx, hy = np.array(hx), np.array(hy); er = ear.mean(1); vx, vy = view[:, 0], view[:, 1]
    odd = [H, hx[:2].mean(0), hx[2:].mean(0), hx[[0, 2]].mean(0), vx, H * np.abs(H), H * er, vx * er, vx * np.abs(vx), vx * hx.mean(0) ** 2, H * vx ** 2, vx * D, vx * hy.mean(0), vx * vy]
    even = [np.ones(len(px)), D, hy[:2].mean(0), hy[2:].mean(0), hy[[0, 2]].mean(0), er, vy, D * np.abs(D), D * er, q('eyeBlinkLeft') + q('eyeBlinkRight'),
            q('eyeSquintLeft') + q('eyeSquintRight'), vy * er, vx ** 2, H * vx, hx.mean(0) * vx, vy * vy, q('eyeWideLeft') + q('eyeWideRight')]
    return np.array(odd).T, np.array(even).T


def learned_gaze(ff, px, bs, iris, ear):
    """Appearance estimate, trained on 107 scanned identities with known eye rotation. (N,2) yaw, pitch in radians, both eyes together."""
    b = basis(); d = -normalize(ff.t + np.einsum('nij,j->ni', ff.R, ff.N[RIGID].mean(0)))
    O, E = gaze_features(px, bs, iris, ear, np.einsum('nji,nj->ni', ff.R, d))
    return np.radians(np.stack([(O @ b['wy']).clip(-45, 45), (E @ b['wp']).clip(-40, 35)], 1))


CANTHI = ((263, 362), (33, 133))


def raw_gaze(ff, iris):
    """Eye-in-head yaw (+ = subject's left) / pitch (+ = up) by intersecting the iris ray with each eyeball. (N,2,2)"""
    X = np.einsum('nij,nkj->nki', ff.R, ff.shape()) + ff.t[:, None]; res = (ff.px - _proj(ff.K, X)) * (ff.t[:, 2] / ff.K[0, 0])[:, None, None]
    E = eye_centres(ff); r = basis()['iris_r']; K = ff.K; out = np.zeros((ff.n, 2, 2))
    for e in (0, 1):
        C = np.einsum('nij,j->ni', ff.R, E[e]) + ff.t; C[:, :2] += .6 * res[:, CANTHI[e]].mean(1)      # the eyeball sits between the eye corners
        d = normalize(np.stack([(iris[:, e, 0] - K[0, 2]) / K[0, 0], (iris[:, e, 1] - K[1, 2]) / K[1, 1], np.ones(ff.n)], -1))
        b = (d * C).sum(-1); m = C - b[:, None] * d; h = np.linalg.norm(m, axis=-1)
        q = np.where((h < r)[:, None], (b - np.sqrt(np.maximum(r * r - h * h, 0)))[:, None] * d, C - m / np.maximum(h, 1e-9)[:, None] * r)
        g = np.einsum('nji,nj->ni', ff.R, normalize(q - C))
        out[:, e] = np.stack([np.arctan2(g[:, 0], g[:, 2]), np.arcsin(np.clip(g[:, 1], -1, 1))], -1)
    return out


def interp_nan(x, ok):
    if ok.all() or not ok.any():
        return x
    i = np.arange(len(x)); y = x.reshape(len(x), -1).copy()
    for c in range(y.shape[1]):
        y[:, c] = np.interp(i, i[ok], y[ok, c])
    return y.reshape(x.shape)


def smooth(x, sigma):
    return x if sigma < 0.2 or len(x) < 3 else gaussian_filter1d(x, sigma, axis=0, mode='nearest')


def lids(ear, pitch, ok, neutral=None):
    """Eyelid aperture -> blink and wide, normalised to this person's own open and closed eye."""
    n = len(ear); blink, wide = np.zeros((n, 2)), np.zeros((n, 2)); c = 0.15
    lev = ear - c * np.clip(pitch, -.5, .4)
    for e in (0, 1):
        v = lev[ok, e]
        if len(v) < 1:
            continue
        a0 = float(np.median(lev[neutral, e])) if neutral is not None and neutral.any() else float(np.median(v[v >= np.percentile(v, 35)]))
        lo = float(np.percentile(ear[ok, e], 0.5)); cl = np.clip(lo, .15 * a0, .42 * a0) if lo < .6 * a0 else .33 * a0
        x = (a0 - lev[:, e]) / max(a0 - cl, 1e-3)
        blink[:, e] = np.clip((x - .10) / .86, 0, 1)
        wide[:, e] = np.clip((-x - .10) / .35, 0, 1)
    return blink, wide


LOOK_H, LOOK_V = np.radians(35), np.radians(28)                          # eye rotation that corresponds to a full eyeLook shape


def look_shapes(w, gaze):
    for e, s in enumerate(('Left', 'Right')):
        y, p = gaze[:, e, 0], gaze[:, e, 1]; o = y if e == 0 else -y      # outward for this eye
        w[:, A['eyeLookOut' + s]] = np.clip(o / LOOK_H, 0, 1); w[:, A['eyeLookIn' + s]] = np.clip(-o / LOOK_H, 0, 1)
        w[:, A['eyeLookUp' + s]] = np.clip(p / LOOK_V, 0, 1); w[:, A['eyeLookDown' + s]] = np.clip(-p / LOOK_V, 0, 1)


def solve_face(cams, head_G, fps, opt, first):
    """Merges the face of all cameras. Returns weights (N,52), gaze (N,2,2), face and gaze confidence, info."""
    n = len(head_G); W = np.zeros((n, 52)); S = np.zeros(n); GZ = np.zeros((n, 2, 2)); GS = np.zeros((n, 2)); info = {}; heads = []
    from .facehand import eye_opening
    for cam in cams:
        r = cam.raw; ok = r.face_ok[cam.i] & cam.ok
        if ok.sum() < 3:
            continue
        i = cam.i[ok]; f = np.nonzero(ok)[0]
        size = r.face_size[i]
        nm = None
        if opt.get('neutral') is not None and cam is cams[0]:
            nm = np.abs(f + first - int(opt['neutral'])) <= 1; nm = nm if nm.any() else None
        q = np.clip((size - 25) / 90, .1, 1) * np.clip(1.4 - 9 * r.face_spread[i] / np.maximum(size, 1) * 4, .2, 1)
        canon, _, _ = load_canonical(); px = r.face_pts[i].astype(float); sc = np.empty(len(i))
        for a in range(len(i)):
            sc[a] = kabsch(canon[RIGID], px[a][RIGID] * [1, -1, -1])[0]
        ff = fit_faces(px[..., :2], r.face_bs[i].astype(float), r.face_R[i], sc, cam.K, nm, q)
        w = ff.w.copy(); fwd = ff.R[:, :, 2]; facing = np.clip((-(fwd * normalize(ff.t)).sum(-1) - .25) / .5, 0, 1)
        ear = np.array([eye_opening(l) for l in r.face_local[i].astype(float)])
        # gaze
        mp = px[:, [473, 468], :2]; ir = np.nan_to_num(r.iris[i]);            # an unusable iris has weight 0
        a = np.clip(ir[..., 3] * 2, 0, 1)[..., None]
        iris = mp * (1 - a) + ir[..., :2] * a
        g = raw_gaze(ff, iris)
        open_ = ear > .6 * np.percentile(ear, 60, axis=0)
        view = ff.R[:, :, 0] @ np.array([0, 0, 1.0])                     # >0: subject's left side turned away
        ew = open_ * np.stack([np.clip(1 - 2.2 * np.maximum(view, 0), .05, 1), np.clip(1 - 2.2 * np.maximum(-view, 0), .05, 1)], 1) * facing[:, None]
        lg = learned_gaze(ff, px, r.face_bs[i].astype(float), ir, ear); z = np.zeros((2, 2))
        for e in (0, 1):                                                 # each eyeball centre is off by a constant: the learned estimate fixes it
            m = ew[:, e] > .3
            z[e] = np.median((g[:, e] - lg)[m], 0) * min(1, m.sum() / 10) if m.sum() >= 3 else 0
        g = lg[:, None] + (g - z - lg[:, None]).clip(-.5, .5) * [.5, .15]
        z = _gaze_zero(g, f + first, opt, ff); g = g - z
        T = len(f) / fps; info['gaze_zero_deg'] = np.degrees(z).round(1).tolist()
        blink, wide = lids(ear, np.where(open_, g[..., 1], 0), facing > .3, nm)
        for e, s in enumerate(('Left', 'Right')):
            w[:, A['eyeBlink' + s]] = blink[:, e]; w[:, A['eyeWide' + s]] = wide[:, e] * (blink[:, e] < .05)
            w[:, A['eyeSquint' + s]] *= 1 - blink[:, e]
        qual = np.clip((size - 20) / 100, 0.05, 1) * facing * np.clip(1.25 - ff.rms / .5, .2, 1)
        W[f] += w * qual[:, None]; S[f] += qual
        GZ[f] += g * (ew * qual[:, None])[..., None]; GS[f] += ew * qual[:, None]
        heads.append((cam, f, ff.R, qual))
        info['face_rms_mm'] = float(np.median(ff.rms) * 10)
    if S.max() <= 0:
        return np.zeros((n, 52)), np.zeros((n, 2, 2)), np.zeros(n), np.zeros(n), info
    ok = S > 0.02
    W = interp_nan(np.where(ok[:, None], W / np.maximum(S, 1e-6)[:, None], 0), ok)
    gone = _distance(ok) / fps; W *= np.clip(1.6 - gone, 0, 1)[:, None]    # nothing seen for long: relax to neutral
    k = opt['smooth'] * fps / 30
    fast = [A['eyeBlinkLeft'], A['eyeBlinkRight']]; keep = W[:, fast].copy(); W = smooth(W, .9 * k); W[:, fast] = smooth(keep, .35 * k)
    # both eyes look at the same thing: share direction, keep only plausible vergence
    c = (GZ.sum(1)) / np.maximum(GS.sum(1), 1e-6)[:, None]; gok = GS.sum(1) > .08
    c = interp_nan(c, gok) if gok.any() else np.zeros((n, 2))
    c = _fixation_filter(c, fps, opt['smooth'])
    gaze = np.repeat(c[:, None], 2, 1); gaze[..., 0] = np.clip(gaze[..., 0], -.8, .8); gaze[..., 1] = np.clip(gaze[..., 1], -.7, .6)
    gaze *= np.clip(1.6 - _distance(gok) / fps, 0, 1)[:, None, None]
    W *= opt['face_gain'] if opt['face_gain'] != 1 else 1
    W = np.clip(W, 0, 1); look_shapes(W, gaze)
    return W, gaze, np.clip(S / len(cams) * 1.05, 0, 1), np.clip(GS.sum(1) / 2 / len(cams) * 1.1, 0, 1) * gok, info


def _distance(ok):
    i = np.arange(len(ok)); k = i[ok]
    if len(k) == 0:
        return np.full(len(ok), 1e9)
    j = np.searchsorted(k, i).clip(1, len(k) - 1) if len(k) > 1 else np.zeros(len(i), int)
    return np.minimum(np.abs(i - k[j]), np.abs(i - k[np.maximum(j - 1, 0)]))


def _gaze_zero(g, frame, opt, ff):
    """Exact personal offset when the user marks a frame looking into the lens."""
    if opt.get('look') is not None:
        k = np.abs(frame - int(opt['look'])) <= 1
        if k.any():
            C = np.einsum('nij,ej->nei', ff.R[k], eye_centres(ff)) + ff.t[k][:, None]
            d = np.einsum('nji,nej->nei', ff.R[k], normalize(-C)); want = np.stack([np.arctan2(d[..., 0], d[..., 2]), np.arcsin(d[..., 1])], -1)
            return (g[k] - want).mean(0)
    return np.zeros((2, 2))


def _fixation_filter(c, fps, amount):
    """Smooths inside fixations, leaves saccades sharp (edge-preserving)."""
    if len(c) < 5:
        return c
    x = median_filter(c, (3, 1), mode='nearest'); r = max(1, int(round(3 * amount * fps / 30))); out = np.zeros_like(x); wt = np.zeros(len(x))
    g = smooth(x, .8 * fps / 30); i = np.arange(len(x))
    for d in range(-r, r + 1):
        j = np.clip(i + d, 0, len(x) - 1); w = np.exp(-(d / (r * .6 + .1)) ** 2 / 2) * np.exp(-(np.linalg.norm(g[j] - g, axis=1) / np.radians(5)) ** 2 / 2)
        out += x[j] * w[:, None]; wt += w
    return out / wt[:, None]
