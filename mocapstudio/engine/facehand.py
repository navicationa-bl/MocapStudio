"""Face (478 landmarks, 52 ARKit blendshapes, iris gaze) and hand landmarks on de-rotated high-resolution crops.

MediaPipe Tasks, Apache-2.0.
"""
import os
import cv2
import numpy as np
from .rot import mat_to_euler

ARKIT = ("eyeBlinkLeft eyeLookDownLeft eyeLookInLeft eyeLookOutLeft eyeLookUpLeft eyeSquintLeft eyeWideLeft eyeBlinkRight "
    "eyeLookDownRight eyeLookInRight eyeLookOutRight eyeLookUpRight eyeSquintRight eyeWideRight jawForward jawRight jawLeft jawOpen "
    "mouthClose mouthFunnel mouthPucker mouthRight mouthLeft mouthSmileLeft mouthSmileRight mouthFrownLeft mouthFrownRight "
    "mouthDimpleLeft mouthDimpleRight mouthStretchLeft mouthStretchRight mouthRollLower mouthRollUpper mouthShrugLower mouthShrugUpper "
    "mouthPressLeft mouthPressRight mouthLowerDownLeft mouthLowerDownRight mouthUpperUpLeft mouthUpperUpRight browDownLeft browDownRight "
    "browInnerUp browOuterUpLeft browOuterUpRight cheekPuff cheekSquintLeft cheekSquintRight noseSneerLeft noseSneerRight tongueOut").split()
A = {n: i for i, n in enumerate(ARKIT)}

DATA = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')


def mirror_name(n):
    return n.replace('Left', '#').replace('Right', 'Left').replace('#', 'Right')


def mirror_index(canon):
    """Index of the mirrored landmark for all 478 points."""
    m = np.array([np.argmin(np.linalg.norm(canon * [-1, 1, 1] - p, axis=1)) for p in canon[:468]])
    return np.r_[m, 473, 476, 475, 474, 477, 468, 471, 470, 469, 472]


def load_canonical():
    v, f, uv = [], [], []
    with open(os.path.join(DATA, 'canonical_face_model.obj')) as fh:
        for line in fh:
            p = line.split()
            if not p:
                continue
            if p[0] == 'v':
                v.append([float(x) for x in p[1:4]])
            elif p[0] == 'vt':
                uv.append([float(x) for x in p[1:3]])
            elif p[0] == 'f':
                f.append([int(x.split('/')[0]) - 1 for x in p[1:4]])
    return np.array(v), np.array(f), np.array(uv)


# rigid part of the face: forehead, nose bridge, temples, eye corners (barely move with expression)
RIGID = np.array([10, 338, 297, 332, 284, 251, 389, 109, 67, 103, 54, 21, 162, 127, 356, 168, 6, 197, 195, 5, 151, 9, 8,
                  33, 133, 362, 263, 234, 454, 93, 323])


def kabsch(P, Q, w=None):
    """Similarity (s,R,t) with Q ~ s R P + t."""
    w = np.ones(len(P)) if w is None else w
    w = w / max(w.sum(), 1e-12)
    mp, mq = w @ P, w @ Q
    X, Y = P - mp, Q - mq
    U, D, Vt = np.linalg.svd((Y * w[:, None]).T @ X)
    S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / max(w @ (X ** 2).sum(1), 1e-12)
    return s, R, mq - s * R @ mp


def rot_crop(img, center, size, angle, out):
    """Square crop rotated by `angle` (rad) around center. Returns crop and 2x3 matrix full->crop."""
    k = out / size
    c, s = np.cos(angle), np.sin(angle)
    M = k * np.array([[c, s], [-s, c]])
    M = np.concatenate([M, (np.array([out / 2, out / 2]) - M @ center)[:, None]], 1)
    if k < 0.6:
        img = cv2.GaussianBlur(img, (0, 0), 0.4 / k)
    return cv2.warpAffine(img, M, (out, out), flags=cv2.INTER_CUBIC if k > 1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), M


def inv_affine(M, p):
    return (p - M[:, 2]) @ np.linalg.inv(M[:, :2]).T


class FaceTracker:
    def __init__(self, path):
        import mediapipe as mp
        from mediapipe.tasks.python import vision, BaseOptions
        self.mp = mp
        with open(path, 'rb') as f:
            buf = f.read()
        self.lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=buf), num_faces=1, min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3, output_face_blendshapes=True, output_facial_transformation_matrixes=False))
        self.canon, _, _ = load_canonical()
        self.mir = mirror_index(self.canon)
        self.bmir = np.array([A[mirror_name(n)] for n in ARKIT])
        self.views = 5                                                  # test-time augmentation: 1 = off

    def _more(self, rgb, c, size, ang, p, bs):
        """Averages mirrored / rescaled looks at the same face; cancels left-right bias and most frame-to-frame jitter."""
        P, B = [p], [bs]
        flip = np.ascontiguousarray(rgb[:, ::-1]); W = rgb.shape[1] - 1
        for mir, k, dx, dy in ((1, 1.75, 0, 0), (0, 1.55, .03, -.02), (1, 1.95, .02, .03), (0, 2.1, -.03, .02))[:self.views - 1]:
            c1 = c + np.array([dx, dy]) * size
            r = self._run(flip if mir else rgb, np.array([W - c1[0], c1[1]]) if mir else c1, size * k, -ang if mir else ang)
            if r is None:
                continue
            q, b, M = r; f = inv_affine(M, q[:, :2]); z = q[:, 2:] / np.sqrt(abs(np.linalg.det(M[:, :2])))
            if mir:
                f[:, 0] = W - f[:, 0]; f, z, b = f[self.mir], z[self.mir], b[self.bmir]
            f = np.concatenate([f, z], 1)
            if np.linalg.norm(f[:, :2] - p[:, :2], axis=1).mean() < 0.06 * size:
                P.append(f); B.append(b)
        return np.mean(P, 0), np.mean(B, 0), np.std(P, 0)[:, :2].mean()

    def _run(self, rgb, center, size, angle):
        crop, M = rot_crop(rgb, center, size, angle, 512)
        r = self.lm.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop)))
        if not r.face_landmarks:
            return None
        p = np.array([[l.x, l.y, l.z] for l in r.face_landmarks[0]]) * 512
        bs = np.zeros(52)
        for c in r.face_blendshapes[0]:
            if c.category_name in A:
                bs[A[c.category_name]] = c.score
        return p, bs, M

    def __call__(self, rgb, kp, prev=None):
        """kp: RTMW (133,3) for this person. Returns dict or None."""
        f = kp[23:91]
        good = f[:, 2] > 0.3
        hd = kp[:5]
        if good.sum() >= 20:
            q = f[good, :2]
            c, size = (q.min(0) + q.max(0)) / 2, np.ptp(q, axis=0).max()
            e = kp[23 + 42:23 + 48, :2].mean(0) - kp[23 + 36:23 + 42, :2].mean(0)         # iBUG 42-47: subject's left eye
        elif (hd[:, 2] > 0.3).sum() >= 3:
            q = hd[hd[:, 2] > 0.3, :2]
            c, size = q.mean(0), max(np.ptp(q, axis=0).max() * 1.3, 8)
            e = hd[1, :2] - hd[2, :2]
        else:
            return None
        if size < 12:
            return None
        ang = np.arctan2(e[1], e[0]) if np.linalg.norm(e) > 0.12 * size else 0.0
        r = self._run(rgb, c, size * 1.9, ang) or self._run(rgb, c, size * 2.8, ang)
        if r is None:
            return None
        p, bs, M = r
        # second pass, centred precisely on the landmarks just found: removes crop-dependent bias
        full = inv_affine(M, p[:, :2])
        eL, eR = full[[362, 263]].mean(0), full[[33, 133]].mean(0)
        ang2 = np.arctan2(*(eL - eR)[::-1]) if np.linalg.norm(eL - eR) > 0.12 * size else ang
        c2, s2 = (full.min(0) + full.max(0)) / 2, np.ptp(full, axis=0).max()
        r2 = self._run(rgb, c2, s2 * 1.75, ang2)
        if r2 is not None:
            p, bs, M = r2; ang = ang2
        full = inv_affine(M, p[:, :2])
        k = np.sqrt(abs(np.linalg.det(M[:, :2])))
        pts = np.concatenate([full, p[:, 2:] / k], 1)
        spread = 0.0
        if self.views > 1:
            pts, bs, spread = self._more(rgb, c2, s2, ang, pts, bs)
        # canonical head frame: x = subject's left, y up, z out of the face
        cam = pts * [1, -1, -1]
        s, R, t = kabsch(self.canon[RIGID], cam[RIGID])
        local = (cam - t) @ R / s
        g = gaze_from_local(local)
        return dict(pts=pts, bs=bs, R=R, scale=s, local=local, gaze=g, size=s2, spread=spread, iris=refine_iris(rgb, pts), ear=eye_opening(local), mouth=mouth_metrics(local))


def eye_opening(l):
    """Eyelid aperture / eye width for left, right (subject's)."""
    def ear(top, bot, a, b):
        return np.mean(np.linalg.norm(l[top] - l[bot], axis=1)) / np.linalg.norm(l[a] - l[b])
    return np.array([ear([386, 385, 387], [374, 380, 373], 362, 263), ear([159, 158, 160], [145, 153, 144], 133, 33)])


def mouth_metrics(l):
    w = np.linalg.norm(l[291] - l[61])
    gap = np.linalg.norm(l[13] - l[14])
    return np.array([gap, w, l[13, 2] + l[14, 2] - l[2, 2] - l[152, 2], l[152, 1] - l[1, 1]])


def gaze_from_local(l):
    """Eye-in-head yaw/pitch (rad) from iris centres. +yaw = subject's left, +pitch = up. Rows: left, right."""
    out = []
    for iris, inner, outer, top, bot in ((473, 362, 263, 386, 374), (468, 133, 33, 159, 145)):
        a, b = l[inner], l[outer]
        c = (a + b) / 2
        w = np.linalg.norm(a - b)
        d = l[iris] - c
        out.append([d[0] / w, d[1] / w])
    return np.array(out)


class HandTracker:
    """21 landmarks per hand (pixels + metric) on a crop around each wrist."""

    def __init__(self, path):
        import mediapipe as mp
        from mediapipe.tasks.python import vision, BaseOptions
        self.mp = mp
        with open(path, 'rb') as f:
            buf = f.read()
        self.lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=buf), num_hands=2, min_hand_detection_confidence=0.25,
            min_hand_presence_confidence=0.25))

    def _all(self, rgb, center, size, angle):
        crop, M = rot_crop(rgb, np.asarray(center, float), size, angle, 384)
        r = self.lm.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop)))
        ca, sa = np.cos(angle), np.sin(angle); U = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]]).T
        for h, w, c in zip(r.hand_landmarks, r.hand_world_landmarks, r.handedness):
            yield inv_affine(M, np.array([[l.x, l.y] for l in h]) * 384), np.array([[l.x, l.y, l.z] for l in w]) @ U, c[0].score, c[0].category_name == 'Left'      # label is mirrored

    # scale, extra angle (None: upright image, otherwise relative to the forearm), mirrored, centre: 0 forearm geometry, 1 hand key points
    VIEWS = ((2.0, None, 0, 1), (2.8, None, 0, 0), (2.8, None, 1, 0), (2.2, 0., 0, 0), (2.2, 0., 1, 0), (2.2, -.5, 0, 0), (2.2, -.5, 1, 0), (2.0, None, 1, 1))

    def candidates(self, rgb, kp, side, views=8):
        """Looks at one hand several times. Returns [(px (21,2), world (21,3), quality)], palm size in pixels.

        A single look sometimes confuses palm and back or swaps finger order; which look is right is decided later over time.
        """
        w, e = kp[9 + side, :2], kp[7 + side, :2]; h = kp[(91, 112)[side]:(112, 133)[side]]
        fore, body = np.linalg.norm(w - e), np.linalg.norm(kp[5, :2] - kp[6, :2]); size = max(.55 * fore, .42 * body, 1e-3)
        if (kp[9 + side, 2] < .25 and h[:, 2].mean() < .25) or size < 9:
            return [], size
        d = (w - e) / max(fore, 1); c0 = w + d * size * .55 * min(1, fore / max(.9 * body, 1)); up = np.arctan2(d[0], -d[1]) if fore > .25 * body else 0.0
        g = h[:, 2] > .2; q = h[g, :2]
        c1, s1 = ((q.min(0) + q.max(0)) / 2, max(np.ptp(q, axis=0).max(), .8 * size)) if len(q) > 8 and np.linalg.norm(np.median(q, 0) - w) < 1.3 * size else (c0, size)
        W = rgb.shape[1] - 1; flip = None; out = []
        for sc, an, mir, own in self.VIEWS[:views]:
            c, s_ = (c1, s1) if own else (c0, size); an = 0.0 if an is None else up + an
            if mir and flip is None:
                flip = np.ascontiguousarray(rgb[:, ::-1])
            for px, X, score, right in self._all(flip if mir else rgb, np.array([W - c[0], c[1]]) if mir else c, s_ * sc, -an if mir else an):
                if mir:
                    px[:, 0] = W - px[:, 0]; X = X * [-1, 1, 1]; right = not right
                if np.linalg.norm(px[0] - w) < 1.2 * size:
                    out.append((px, X, score * (1.0 if right == bool(side) else .85)))
        return out, size


def choose_hands(cand, size, views):
    """Consistent sequence through per-frame candidates (consensus inside the frame, continuity between frames).

    cand: list over frames of [(px, world, q)]. Returns px (N,21,2), world (N,21,3), confidence (N,).
    """
    n = len(cand); px, world, conf = np.full((n, 21, 2), np.nan), np.full((n, 21, 3), np.nan), np.zeros(n); st = []
    for i, c in enumerate(cand):
        cl = []
        if c:
            X, W, q = np.array([a[0] for a in c]), np.array([a[1] for a in c]), np.array([a[2] for a in c]); z = size[i]
            D = np.linalg.norm(X[:, None] - X[None], axis=-1).mean(-1) / z; used = np.zeros(len(X), bool); sup = (np.exp(-(D / .1) ** 2) * q).sum(1)
            for a in np.argsort(-sup):
                if used[a] or len(cl) == 4:
                    continue
                g = (D[a] < .2) & ~used; used |= g; w = q[g] * np.exp(-(D[a][g] / .1) ** 2); w /= w.sum(); x = np.einsum('c,cki->ki', w, X[g])
                for _ in range(3):                                      # per-point robust mean
                    u = w[:, None] / (np.linalg.norm(X[g] - x, axis=-1) + .025 * z); x = np.einsum('ck,cki->ki', u / u.sum(0), X[g])
                cl.append((x, np.einsum('c,cki->ki', w, W[g]), sup[a] / views, np.linalg.norm(X[g] - x, axis=-1).mean() / z))
        st.append(cl)
    idx = [i for i in range(n) if st[i]]
    if not idx:
        return px, world, conf
    cost, back = [np.array([-np.log(c[2] + .03) for c in st[idx[0]]])], [None]
    shape = lambda c: c[0] - c[0].mean(0)
    for j, i in zip(idx[:-1], idx[1:]):
        T = np.array([[min(np.linalg.norm(shape(a) - shape(b), axis=-1).mean() / size[i], .55) * 6.5 / (i - j) for b in st[j]] for a in st[i]]) + cost[-1][None]
        back.append(T.argmin(1)); cost.append(np.array([-np.log(c[2] + .03) for c in st[i]]) + T.min(1))
    k = int(cost[-1].argmin())
    for t in range(len(idx) - 1, -1, -1):
        c = st[idx[t]][k]; i = idx[t]; px[i], world[i] = c[0], c[1]
        conf[i] = np.clip(c[2] * 1.7, 0, 1) * np.clip(1.25 - 5 * c[3], .2, 1)
        k = int(back[t][k]) if t else 0
    return px, world, conf


LID_L = np.array([362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382])
LID_R = np.array([133, 173, 157, 158, 159, 160, 161, 246, 33, 7, 163, 144, 145, 153, 154, 155])
_TH = np.linspace(0, 2 * np.pi, 48, endpoint=False)


def refine_iris(rgb, pts):
    """Sub-pixel iris circles from the limbus edge. Returns (2,4): x, y, radius (pixels), score for left and right eye.

    The landmark network gives the starting point; the circle is then fitted to the image itself using only the part of the
    iris border that lies between the eyelids.
    """
    out = np.zeros((2, 4))
    for e, (c0, lid, a, b) in enumerate(((473, LID_L, 362, 263), (468, LID_R, 133, 33))):
        ctr = pts[c0, :2]; w = np.linalg.norm(pts[a, :2] - pts[b, :2])
        ring = np.linalg.norm(pts[c0 + 1:c0 + 5, :2] - ctr, axis=1).mean()
        out[e] = [*ctr, ring, 0]
        if w < 9:
            continue
        S = 4.0 if w > 60 else (160.0 / w); size = int(np.ceil(1.5 * w * S)); size = min(size, 520); S = size / (1.5 * w)
        org = (pts[a, :2] + pts[b, :2]) / 2 - 0.75 * w
        M = np.array([[S, 0, -S * org[0]], [0, S, -S * org[1]]])
        g = cv2.warpAffine(rgb, M, (size, size), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        g = g[..., 0] * .5 + g[..., 1] * .4 + g[..., 2] * .1            # red-weighted: sclera/iris contrast without skin veins
        g = cv2.GaussianBlur(g, (0, 0), max(1.2, 0.012 * size))
        P = (pts[lid, :2] - org) * S
        mask = np.zeros((size, size), np.uint8); cv2.fillPoly(mask, [np.round(P).astype(np.int32)], 1)
        mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=max(1, int(0.006 * size)))
        if mask.sum() < 60:
            continue
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8
        c, r0 = (ctr - org) * S, max(ring * S, 0.15 * w * S)
        ca, sa = np.cos(_TH), np.sin(_TH)

        def score(cx, cy, r):
            x = cx[..., None] + r[..., None] * ca; y = cy[..., None] + r[..., None] * sa
            X, Y = np.clip(x.astype(np.float32), 0, size - 1), np.clip(y.astype(np.float32), 0, size - 1)
            sh = X.shape; X, Y = X.reshape(-1, 48), Y.reshape(-1, 48)
            q = lambda im: cv2.remap(im, X, Y, cv2.INTER_LINEAR).reshape(sh)
            m = q(mask.astype(np.float32)); d = q(gx) * ca + q(gy) * sa
            side = 0.3 + 0.7 * np.abs(ca)                               # left/right borders are the reliable ones
            v = np.clip(d, -2, 30) * m * side; n = (m * side).sum(-1)
            lr = np.minimum((v * (ca > .5)).sum(-1), (v * (ca < -.5)).sum(-1))
            return (v.sum(-1) + 0.7 * lr) / (n + 6.0), n
        best = np.array([c[0], c[1], r0]); step, dr = np.array([0.44, 0.34]) * r0, 0.16 * r0; top = None
        for it in range(3):                                              # the mean over all good circles, not the single best one, so tiny input changes cannot make it jump
            u = np.linspace(-1, 1, 9); cx, cy, rr = np.meshgrid(best[0] + u * step[0], best[1] + u * step[1], np.clip(best[2] + np.linspace(-1, 1, 5) * dr, .8 * r0, 1.25 * r0), indexing='ij')
            s, n = score(cx, cy, rr); top = max(s.max(), 0.1) if top is None else top
            s = s - 0.25 * ((cx - c[0]) ** 2 + (cy - c[1]) ** 2) / r0 ** 2 * top
            q = np.exp((s - s.max()) / (0.06 * top)); q /= q.sum(); best = np.array([(q * cx).sum(), (q * cy).sum(), (q * rr).sum()]); n = (q * n).sum(); step = step * 0.5; dr *= 0.5
        contrast = g[mask > 0].std() + 2
        out[e] = [*(best[:2] / S + org), best[2] / S, float(np.clip(s.max() / (0.05 * contrast), 0, 1) * np.clip(n / 10, 0, 1))]
    return out
