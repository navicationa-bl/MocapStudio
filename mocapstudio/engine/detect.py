"""Stage 1: everything that needs the neural networks. Produces a `Raw` record that the solver can re-use without the video."""
import json
import os
import time
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from .video import Video, Exposure, CameraMotion, intrinsics, scene_lines

FILES = dict(det='yolox.onnx', pose='rtmwx.onnx', face='face_landmarker.task', hand='hand_landmarker.task', sam='sam3d_vith')
QUALITY = {'en_yuksek': dict(stride=1, det=1, views=8, face=5), 'dengeli': dict(stride=3, det=2, views=5, face=3), 'hizli': dict(stride=8, det=4, views=2, face=1)}


class Cancelled(Exception):
    pass


class Raw:
    """Per-frame measurements of one person in one camera (plain arrays, saved as npz)."""

    def __init__(self, **k):
        self.__dict__.update(k)

    def save(self, path):
        d = {k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in self.__dict__.items()}
        np.savez_compressed(path, **d)

    @staticmethod
    def load(path):
        z = np.load(path, allow_pickle=False); d = {}
        for k in z.files:
            v = z[k]
            if v.dtype.kind == 'U' and v.ndim == 0:
                v = str(v); v = json.loads(v) if v.startswith('{') else v
            elif v.ndim == 0:
                v = v.item()
            d[k] = v
        return Raw(**d)


def iou(a, b):
    x0, y0 = np.maximum(a[:, None, :2], b[None, :, :2]).transpose(2, 0, 1)
    x1, y1 = np.minimum(a[:, None, 2:4], b[None, :, 2:4]).transpose(2, 0, 1)
    i = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    A = lambda q: (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1])
    return i / np.maximum(A(a)[:, None] + A(b)[None] - i, 1e-6)


def _hist(rgb, b):
    x0, y0, x1, y1 = b[:4]; w, h = x1 - x0, y1 - y0
    c = rgb[int(max(y0 + .1 * h, 0)):int(y1 - .1 * h) + 1:4, int(max(x0 + .22 * w, 0)):int(x1 - .22 * w) + 1:4].reshape(-1, 3)
    if len(c) < 4:
        return np.zeros(512)
    q = c.astype(int) // 32
    v = np.bincount(q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2], minlength=512).astype(float)
    return np.sqrt(v / v.sum())


def _look(rgb, box):
    """Typical colour of the upper and lower clothing: middle of the box, so mostly the person and little background."""
    x0, y0, x1, y1 = box[:4]; w, h = x1 - x0, y1 - y0; H, W = rgb.shape[:2]; out = []
    for a, b in ((0.20, 0.45), (0.55, 0.85)):
        q = rgb[int(np.clip(y0 + a * h, 0, H)):int(np.clip(y0 + b * h, 0, H)):2, int(np.clip(x0 + 0.33 * w, 0, W)):int(np.clip(x0 + 0.67 * w, 0, W)):2]
        out.append(np.median(cv2.cvtColor(q, cv2.COLOR_RGB2LAB).reshape(-1, 3), 0) * [100 / 255, 1, 1] if q.size > 60 else np.full(3, np.nan))
    return np.concatenate(out)


def _nanmedian(c):
    c = np.array(c); return np.array([np.median(x[np.isfinite(x)]) if np.isfinite(x).any() else np.nan for x in c.T])


def match_people(ref, other):
    """Which person of another camera is each person of the first one? By clothing colour, all people together.
    Returns the index per person (-1: nobody) and whether that choice was clear."""
    A, B = np.array([t['look'] for t in ref], float), np.array([t['look'] for t in other], float)
    main = lambda T: np.array([len(t['box']) for t in T]) >= 0.3 * max(len(t['box']) for t in T)
    a, b = A[main(ref)], B[main(other)]
    if len(a) > 1 and len(a) == len(b):                                 # same people in both: remove the difference in exposure and white balance
        with np.errstate(all='ignore'):
            d = np.nanmean(b, 0) - np.nanmean(a, 0)
        A = A + np.nan_to_num(np.clip(d, -25, 25))
    D = np.nan_to_num(np.abs(A[:, None] - B[None]), nan=40.0).mean(-1)
    L = np.array([len(t['box']) for t in other]); C = D + 15 * (1 - L / L.max())[None]
    out = np.full(len(A), -1); sure = np.zeros(len(A), bool)
    for i, j in zip(*linear_sum_assignment(C)):
        out[i] = j; rest = np.delete(C[i], j); sure[i] = len(rest) == 0 or rest.min() - C[i, j] > 4
    return out, sure


class Tracker:
    """Hungarian tracking with constant-velocity prediction and clothing colour, so crossings and gaps keep identity."""

    def __init__(self, max_gap=45):
        self.t = []; self.max_gap = max_gap

    def add(self, k, det, rgb):
        hs = [_hist(rgb, d) for d in det]
        live = [t for t in self.t if k - t['k'][-1] <= self.max_gap]
        used = set()
        if live and len(det):
            pred = np.array([self._pred(t, k) for t in live])
            I = iou(pred, det)
            c = lambda q: np.c_[(q[:, 0] + q[:, 2]) / 2, (q[:, 1] + q[:, 3]) / 2]
            hgt = np.maximum(pred[:, 3] - pred[:, 1], 1)
            D = np.linalg.norm(c(pred)[:, None] - c(det)[None], axis=-1) / hgt[:, None]
            col = np.array([[1 - float(t['h'] @ h) for h in hs] for t in live])
            gap = np.array([k - t['k'][-1] for t in live])[:, None]
            C = (1 - I) + 1.2 * col + 0.5 * np.minimum(D, 2)
            bad = (I < 0.05) & (D > 0.35 + 0.02 * gap) | (col > 0.8) & (gap > 5)      # after a gap, other clothes mean another person
            C[bad] = 50
            for i, j in zip(*linear_sum_assignment(C)):
                if C[i, j] < 2.0:
                    t = live[i]; t['k'].append(k); t['b'].append(det[j]); t['c'].append(_look(rgb, det[j])); t['h'] = 0.95 * t['h'] + 0.05 * hs[j]; used.add(j)
        for j in range(len(det)):
            if j not in used and det[j, 4] > 0.5:
                self.t.append(dict(k=[k], b=[det[j]], h=hs[j], c=[_look(rgb, det[j])]))

    @staticmethod
    def _pred(t, k):
        b = t['b'][-1][:4].copy()
        if len(t['k']) >= 3:
            v = (t['b'][-1][:4] - t['b'][-3][:4]) / max(t['k'][-1] - t['k'][-3], 1)
            v = np.tile((v[:2] + v[2:]) / 2, 2)
            b += v * min(k - t['k'][-1], 12)
        return b

    def _join(self):
        """Something passing in front can cut one person into two pieces of track. Pieces that follow each other in time, place, size and
        clothing are one person again."""
        T = [dict(t) for t in self.t if len(t['k']) >= 2 or len(self.t) == 1]; ends = lambda q: np.median(np.array(q)[:, 3] - np.array(q)[:, 1])
        while True:
            best = (1.0, None)
            for i, a in enumerate(T):
                for j, b in enumerate(T):
                    if i == j or b['k'][0] <= a['k'][0] or len(set(a['k']) & set(b['k'])) > 2 or (inside := b['k'][-1] <= a['k'][-1]) and any(b['k'][0] <= k <= b['k'][-1] for k in a['k']):
                        continue
                    e = max(int(np.searchsorted(a['k'], b['k'][0], side='right')) - 1, 0) if inside else len(a['k']) - 1; gap = b['k'][0] - a['k'][e]
                    if not -4 <= gap <= self.max_gap:
                        continue
                    ha, hb = ends(a['b'][max(e - 4, 0):e + 1]), ends(b['b'][:5]); p, q = a['b'][e], b['b'][0]; H = max(ha, hb, 1)
                    dist = np.hypot((p[0] + p[2] - q[0] - q[2]) / 2, (p[1] + p[3] - q[1] - q[3]) / 2) / H / (0.5 + 0.015 * max(gap, 0))
                    col = np.nan_to_num(np.abs(_nanmedian(a['c']) - _nanmedian(b['c'])), nan=20.0).mean() / 16
                    if min(ha, hb) / H > 0.5 and max(dist, col) < best[0]:
                        best = (max(dist, col), (i, j))
            if best[1] is None:
                return T
            i, j = best[1]; a, b = T[i], T[j]; m = {}
            for k, q in zip(a['k'] + b['k'], a['b'] + b['b']):             # both pieces seen in the same frame: the person spans both
                m[k] = np.r_[np.minimum(m[k][:2], q[:2]), np.maximum(m[k][2:4], q[2:4]), max(m[k][4], q[4])] if k in m else np.asarray(q)
            ks = sorted(m); T[i] = dict(a, k=ks, b=[m[k] for k in ks], c=a['c'] + b['c'], h=a['h'] if ks[-1] == a['k'][-1] else b['h']); del T[j]

    def tracks(self, n, w, h, min_len=0.05):
        out = []
        for t in self._join():
            if len(t['k']) < 2 and n > 10:
                continue
            k, b = np.array(t['k']), np.array(t['b'])
            f = np.arange(k[0], k[-1] + 1)
            box = np.stack([np.interp(f, k, b[:, c]) for c in range(5)], -1)
            area = ((box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1]) / (w * h)) ** 0.5
            cx = np.abs((box[:, 0] + box[:, 2]) / 2 / w - 0.5)
            out.append(dict(start=int(k[0]), box=box, score=float((area * (1 - 0.5 * cx) * box[:, 4]).sum() / n), look=_nanmedian(t['c'])))
        out = [t for t in out if len(t['box']) >= min_len * n] or out
        return sorted(out, key=lambda t: -t['score'])


class Analyzer:
    def __init__(self, models, device='auto', threads=0, log=None):
        from .runtime import session_factory
        self.dir = models; self.make = session_factory(device, threads); self.log = log or (lambda s: None)
        self._m = {}

    def model(self, k):
        if k not in self._m:
            p = os.path.join(self.dir, FILES[k])
            if k == 'det':
                from .pose2d import PersonDetector
                self._m[k] = PersonDetector(self.make(p))
            elif k == 'pose':
                from .pose2d import WholeBody2D
                self._m[k] = WholeBody2D(self.make(p))
            elif k == 'face':
                from .facehand import FaceTracker
                self._m[k] = FaceTracker(p)
            elif k == 'hand':
                from .facehand import HandTracker
                self._m[k] = HandTracker(p)
            else:
                from .sam3d import SAM3D
                self._m[k] = SAM3D(p, self.make)
        return self._m[k]

    def close(self):
        for k in ('face', 'hand'):
            if k in self._m:
                self._m[k].lm.close()
        self._m = {}

    # -- people ------------------------------------------------------------------------------------------------
    def find_people(self, video, every=1, progress=None, camera=True):
        """First pass: person tracks, exposure and background motion."""
        n = len(video); tr = Tracker(int(1.5 * video.fps)); ex = Exposure(); cm = CameraMotion(video.w, video.h) if camera else None
        det = self.model('det'); boxes = np.zeros((0, 5))
        for k, rgb in video.frames():
            if k % every == 0 or k == n - 1:
                img = ex(rgb)
                boxes = det(img); tr.add(k, boxes, img)
            if cm:
                cm.add(rgb, boxes)
            if progress:
                progress(k + 1, n)
        return dict(tracks=tr.tracks(n, video.w, video.h), H=cm.result() if cm and len(cm.H) == n else np.repeat(np.eye(3)[None], n, 0),
                    cam_err=np.array(cm.err[:n]) if cm and len(cm.H) == n else np.zeros(n))

    # -- measurements ------------------------------------------------------------------------------------------
    def analyze(self, video, people, person=0, quality='dengeli', K=None, progress=None, fingers=True, face=True, stride=None):
        """Second pass on one person. Returns Raw."""
        n = len(video); K = intrinsics(video.w, video.h, meta=video.metadata_focal()) if K is None else np.asarray(K, float)
        t = people['tracks'][person]; box = np.full((n, 5), np.nan); s = t['start']; box[s:s + len(t['box'])] = t['box']
        seen = np.isfinite(box[:, 0])
        stride = stride or QUALITY[quality]['stride']
        idx = np.nonzero(seen)[0]
        key = set(idx[::stride].tolist()) | {int(idx[-1])}
        r = dict(kp=np.zeros((n, 133, 3)), hands=np.full((n, 2, 21, 2), np.nan), hands_w=np.full((n, 2, 21, 3), np.nan), hands_s=np.zeros((n, 2)),
                 face_ok=np.zeros(n, bool), face_pts=np.full((n, 478, 3), np.nan, np.float32), face_local=np.full((n, 478, 3), np.nan, np.float32),
                 face_bs=np.zeros((n, 52), np.float32), face_R=np.repeat(np.eye(3)[None], n, 0), face_size=np.zeros(n), face_blur=np.zeros(n), face_spread=np.zeros(n), iris=np.zeros((n, 2, 4)))
        sam = dict(k=[], rots=[], kp3d=[], cam_t=[], kp2d=[], scale=[], shape=[], hand_ok=[], hand2d=[], hand_box=[])
        from .facehand import choose_hands
        if face:
            self.model('face').views = QUALITY[quality]['face']
        cand = [[[] for _ in range(n)] for _ in (0, 1)]; hsize = np.ones((2, n)); views = QUALITY[quality]['views']
        look = set(idx[np.linspace(0, len(idx) - 1, min(6, len(idx))).astype(int)].tolist()); lines = [np.zeros((0, 5))]
        ex = Exposure(); t0 = time.time(); done = 0; total = len(idx) * 0.12 + len(key)
        for k, rgb in video.frames(int(idx[0]), int(idx[-1]) + 1):
            img = ex(rgb, box[k])
            if k in look:
                seg = scene_lines(img, [t['box'][k - t['start']][:4] for t in people['tracks'] if 0 <= k - t['start'] < len(t['box'])]); lines.append(np.c_[np.full(len(seg), k), seg])
            b = box[k, :4].copy()
            q = self.model('pose')([img], [b])[0]
            good = q[:23, 2] > 0.4
            if good.sum() >= 6:                                         # second look with a box tight around what was found
                p = q[np.r_[:23, 91:133]]; p = p[p[:, 2] > 0.35, :2]
                m = 0.06 * np.ptp(p, axis=0).max()
                b2 = np.r_[np.minimum(p.min(0) - m, b[:2] + 0.12 * (b[2:] - b[:2])), np.maximum(p.max(0) + m, b[2:] - 0.12 * (b[2:] - b[:2]))]
                b2 = np.r_[np.maximum(b2[:2], -0.05 * video.w), np.minimum(b2[2:], np.array([video.w, video.h]) * 1.05)]
                if np.abs(b2 - b).max() > 0.05 * (b[3] - b[1]):
                    q2 = self.model('pose')([img], [b2])[0]
                    if q2[:23, 2].mean() > q[:23, 2].mean() - 0.02:
                        q, b = q2, b2
            r['kp'][k] = q
            if fingers:
                for s_ in (0, 1):
                    cand[s_][k], hsize[s_][k] = self.model('hand').candidates(img, q, s_, views)
            if face:
                f = self.model('face')(img, q)
                if f is not None and _face_agrees(f, q):
                    r['face_ok'][k] = True
                    r['face_pts'][k], r['face_local'][k], r['face_bs'][k], r['face_R'][k], r['face_size'][k] = f['pts'], f['local'], f['bs'], f['R'], f['size']
                    r['iris'][k], r['face_spread'][k] = f['iris'], f['spread']
                    r['face_blur'][k] = sharpness(img, f['pts'])
            if k in key:
                o = self.model('sam').infer([img], [b], K[None], hands=fingers)
                sam['k'].append(k)
                for c in ('rots', 'kp3d', 'cam_t', 'kp2d', 'scale', 'shape'):
                    sam[c].append(o[c][0].astype(np.float32))
                sam['hand_ok'].append(o['hand_ok'][0])
                sam['hand2d'].append(o['hand2d'][0].astype(np.float32) if 'hand2d' in o else np.full((2, 21, 2), np.nan, np.float32))
                sam['hand_box'].append(o['hand_box'][0] if 'hand_box' in o else np.full((2, 4), np.nan))
            done += 0.12 + (k in key)
            if progress:
                progress(done / total, (time.time() - t0) / done * (total - done))
        if fingers:
            for s_ in (0, 1):
                r['hands'][:, s_], r['hands_w'][:, s_], r['hands_s'][:, s_] = choose_hands(cand[s_], hsize[s_], views)
        return Raw(n=n, fps=video.fps, w=video.w, h=video.h, K=K, box=box, seen=seen, H=people['H'], cam_err=people['cam_err'], quality=quality, stride=stride, lines=np.concatenate(lines),
                   **r, **{'sam_' + c: np.array(v) for c, v in sam.items()})


def _face_agrees(f, q):
    """Reject a neighbour's face: the mesh must sit on this person's 2D face."""
    m = q[:5, 2] > 0.3
    if m.sum() < 2:
        return True
    c = f['pts'][:, :2].mean(0)
    return np.linalg.norm(c - q[:5][m, :2].mean(0)) < 0.8 * f['size']


def sharpness(img, pts):
    """Detail in the eye region relative to its contrast; low when the face is motion-blurred or tiny."""
    import cv2
    p = pts[[33, 263, 133, 362, 105, 334], :2]; m = 0.15 * np.ptp(p[:, 0])
    x0, y0 = np.maximum(p.min(0) - m, 0).astype(int); x1, y1 = (p.max(0) + m).astype(int)
    c = img[y0:y1 + 1, x0:x1 + 1]
    if min(c.shape[:2]) < 6:
        return 0.0
    g = cv2.resize(cv2.cvtColor(c, cv2.COLOR_RGB2GRAY), (96, 40), interpolation=cv2.INTER_AREA).astype(np.float32)
    return float(np.sqrt((cv2.Sobel(g, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(g, cv2.CV_32F, 0, 1) ** 2).mean()) / (g.std() + 4))
