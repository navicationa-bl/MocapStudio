"""Video / image-sequence reading at a constant frame rate, exposure rescue and camera (focal length, rotation) estimation."""
import glob
import os
import re
import cv2
from .errors import UserError
import numpy as np

IMG = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff')
# horizontal field of view presets on the long side of the frame, as 35 mm equivalent focal length
LENSES = {'otomatik': None, 'telefon': 28.0, 'telefon_genis': 15.0, 'telefon_tele': 65.0, 'webcam': 30.0, 'aksiyon': 17.0, '35mm': 35.0, '50mm': 50.0, '85mm': 85.0}


class Video:
    """Iterates RGB frames on a constant-rate time grid; variable-frame-rate phone clips keep their true timing."""

    def __init__(self, path, fps=None):
        self.path = path
        self.files = None
        if os.path.isdir(path):
            self.files = sorted([f for f in glob.glob(os.path.join(glob.escape(path), '*')) if f.lower().endswith(IMG)], key=_natural)
            if not self.files:
                raise UserError('Klasörde görüntü bulunamadı.')
            im = imread(self.files[0])
            self.h, self.w = im.shape[:2]
            self.fps = float(fps or 30.0)
            self.times = np.arange(len(self.files)) / self.fps
            self.pick = np.arange(len(self.files))
            return
        c = self._open()
        n = int(c.get(cv2.CAP_PROP_FRAME_COUNT)); nominal = c.get(cv2.CAP_PROP_FPS)
        ts = []
        while c.grab():
            ts.append(c.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        ok, im = self._open().read()
        if not ts or not ok:
            raise UserError('Video çözülemedi: ' + os.path.basename(path))
        self.h, self.w = im.shape[:2]
        ts = np.array(ts)
        if len(ts) > 1 and (np.diff(ts) <= 0).mean() > 0.02:               # container without usable timestamps
            ts = np.arange(len(ts)) / (nominal if nominal and 1 < nominal < 1000 else 30.0)
        ts = np.maximum.accumulate(ts - ts[0])
        d = np.diff(ts)
        real = 1 / np.median(d) if len(d) else (nominal or 30.0)
        if nominal and abs(nominal - real) / real < 0.02:
            real = nominal
        self.native_fps = float(real)
        self.fps = float(fps or real)
        m = int(np.floor(ts[-1] * self.fps + 1e-3)) + 1
        self.times = np.arange(m) / self.fps
        i = np.searchsorted(ts, self.times).clip(1, max(len(ts) - 1, 1)) if len(ts) > 1 else np.zeros(m, int)
        if len(ts) > 1:
            i = np.where(self.times - ts[i - 1] < ts[i] - self.times, i - 1, i)
        self.pick = i

    def _open(self):
        c = cv2.VideoCapture(self.path)
        if not c.isOpened():
            raise UserError('Video açılamadı: ' + os.path.basename(self.path))
        c.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        return c

    def __len__(self):
        return len(self.times)

    def frames(self, start=0, stop=None, step=1):
        """Yields (index, RGB uint8)."""
        stop = len(self) if stop is None else min(stop, len(self))
        want = list(range(start, stop, step))
        if self.files is not None:
            for k in want:
                yield k, imread(self.files[self.pick[k]])
            return
        c = self._open()
        pos, last = -1, None
        for k in want:
            t = int(self.pick[k])
            while pos < t:
                if not c.grab():
                    return
                pos += 1
                if pos == t:
                    ok, im = c.retrieve()
                    if not ok:
                        return
                    last = im[:, :, ::-1].copy()
            yield k, last
        c.release()

    def frame(self, k):
        """Random access (for the viewer)."""
        if self.files is not None:
            return imread(self.files[self.pick[k]])
        if not hasattr(self, '_c'):
            self._c, self._p = self._open(), -1
        t = int(self.pick[k])
        if t == self._p:
            return self._last
        if t < self._p or t > self._p + 40:
            back = max(0, t - 2)
            self._c.set(cv2.CAP_PROP_POS_FRAMES, back); self._p = int(self._c.get(cv2.CAP_PROP_POS_FRAMES)) - 1
            if self._p + 1 > t or self._p + 1 < back - 60:              # inexact seek: decode from the start
                self._c = self._open(); self._p = -1
        im = None
        while self._p < t:
            if not self._c.grab():
                break
            self._p += 1
        ok, im = self._c.retrieve()
        if not ok:
            self._c = self._open(); self._p = -1
            return np.zeros((self.h, self.w, 3), np.uint8)
        self._last = im[:, :, ::-1].copy()
        return self._last

    def metadata_focal(self):
        """35 mm equivalent focal length written by some phones (QuickTime tag), or None."""
        if self.files is not None:
            return None
        try:
            size = os.path.getsize(self.path)
            with open(self.path, 'rb') as f:
                blob = f.read(4 << 20)
                if size > 8 << 20:
                    f.seek(-(4 << 20), 2); blob += f.read()
        except OSError:
            return None
        i = blob.find(b'camera.focal_length.35mm_equivalent')
        if i < 0:
            return None
        k = blob.find(b'data', i)
        if k < 0:
            return None
        kind = int.from_bytes(blob[k + 4:k + 8], 'big'); raw = blob[k + 12:k + 20]
        try:
            v = {21: lambda: int.from_bytes(raw[:4], 'big'), 22: lambda: int.from_bytes(raw[:4], 'big'), 23: lambda: np.frombuffer(raw[:4], '>f4')[0],
                 24: lambda: np.frombuffer(raw[:8], '>f8')[0], 1: lambda: float(re.match(rb'[\d.]+', raw).group())}[kind]()
        except (KeyError, ValueError, AttributeError, IndexError):
            return None
        return float(v) if 8 < v < 400 else None


def _natural(p):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r'(\d+)', os.path.basename(p))]


def imread(p):
    im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)               # works with non-ASCII Windows paths
    if im is None:
        raise UserError('Görüntü okunamadı: ' + os.path.basename(p))
    return im[:, :, ::-1].copy()


def intrinsics(w, h, lens='otomatik', eq35=None, meta=None):
    """Pinhole matrix. 35 mm equivalents refer to the 36 mm long side."""
    eq = eq35 or LENSES.get(lens) or meta or 29.0
    f = eq / 36.0 * max(w, h)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


class Exposure:
    """Lifts dark or flat footage before detection. The gain follows the clip slowly, so it never flickers."""

    def __init__(self):
        self.g = None

    def __call__(self, rgb, box=None):
        s = rgb[::8, ::8] if box is None else rgb[int(max(box[1], 0)):int(box[3]) + 1:6, int(max(box[0], 0)):int(box[2]) + 1:6]
        if s.size == 0:
            return rgb
        y = s @ np.array([.299, .587, .114])
        lo, hi = np.percentile(y, (2, 98)); mid = np.median(y)
        want = np.array([min(lo, 60.0), max(hi, 110.0, lo + 50), mid])
        self.g = want if self.g is None else 0.9 * self.g + 0.1 * want
        lo, hi, mid = self.g
        if mid > 70 and hi - lo > 110:
            return rgb
        m = np.clip((mid - lo) / (hi - lo), 0.02, 0.98)
        gam = np.clip(np.log(0.42) / np.log(m), 0.4, 1.3)
        lut = np.clip(((np.arange(256) - lo) / (hi - lo)).clip(0, 1) ** gam * 245 + 5, 0, 255).astype(np.uint8)
        out = lut[rgb]
        if mid < 35:                                                    # strong sensor noise in dark clips
            out = cv2.bilateralFilter(out, 5, 28, 3)
        return out


class CameraMotion:
    """Tracks the static background and returns the homography of every frame relative to the first."""

    def __init__(self, w, h):
        self.k = min(1.0, 640 / max(w, h)); self.S = np.diag([self.k, self.k, 1.0])
        self.H = []; self.key = None; self.err = []

    def add(self, rgb, boxes):
        g = cv2.cvtColor(cv2.resize(rgb, None, fx=self.k, fy=self.k, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        mask = np.full(g.shape, 255, np.uint8)
        for b in boxes:
            x0, y0, x1, y1 = np.asarray(b[:4]) * self.k; p = 0.12 * max(x1 - x0, y1 - y0)
            mask[max(int(y0 - p), 0):max(int(y1 + p), 0), max(int(x0 - p), 0):max(int(x1 + p), 0)] = 0
        if self.key is None:
            self._rekey(g, mask, np.eye(3)); self.H.append(np.eye(3)); self.err.append(0.0); self.first = (g, self.key[1])
            return
        if self._still(g, mask):
            self.H.append(np.eye(3)); return
        kg, kp, kH = self.key
        H = None
        if kp is not None and len(kp) >= 12:
            q, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, self.cur, None, winSize=(21, 21), maxLevel=3)
            ok = (st.ravel() == 1) & (mask[np.clip(q[:, 0, 1].astype(int), 0, g.shape[0] - 1), np.clip(q[:, 0, 0].astype(int), 0, g.shape[1] - 1)] > 0)
            if ok.sum() >= 12:
                M, inl = cv2.findHomography(kp[ok], q[ok], cv2.RANSAC, 1.5); c0 = self.cur[ok]; jump = False
                if M is not None and inl.sum() >= 10 and inl.mean() > 0.4:
                    H = M @ kH; jump = self._jump(H, self.H[-1], c0, q[ok], g.shape)
                    if not jump:
                        self.key = (kg, kp[ok], kH); self.cur = q[ok]; self.err.append(1 - float(inl.mean()))
                if H is None or jump:                                   # few or crowded points bend a homography; shift, turn and zoom stay well behaved
                    H = None; A, inl = cv2.estimateAffinePartial2D(c0, q[ok], method=cv2.RANSAC, ransacReprojThreshold=1.0)
                    if A is not None and inl.sum() >= 8 and inl.mean() > 0.35:
                        H = np.r_[A, [[0, 0, 1.0]]] @ self.H[-1]
                        if self._jump(H, self.H[-1], c0, q[ok], g.shape):
                            H = None
                        else:
                            self.err.append(1 - float(inl.mean())); self._rekey(g, mask, H)
        self.prev = g
        if H is None:
            H = self.H[-1]; self.err.append(1.0)
        self.H.append(H)
        if len(self.cur) < 40 or self.err[-1] == 1.0:
            self._rekey(g, mask, H)

    def _still(self, g, mask):
        """Compared directly with the first frame: has the background stayed where it was? Then nothing that walks through the picture and no
        accumulated drift can pretend that the camera moved."""
        g0, p0 = self.first
        if p0 is None or len(p0) < 12:
            return False
        q, st, _ = cv2.calcOpticalFlowPyrLK(g0, g, p0, p0.copy(), winSize=(21, 21), maxLevel=1, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        x = np.clip(p0[:, 0].astype(int), 0, [g.shape[1] - 1, g.shape[0] - 1]); vis = mask[x[:, 1], x[:, 0]] > 0
        near = (st.ravel() == 1) & (np.linalg.norm((q - p0)[:, 0], axis=1) < 0.5)
        if vis.sum() < 12 or near[vis].mean() < 0.45:
            return False
        ok = near & vis; self.key = (g0, p0[ok], np.eye(3)); self.cur = q[ok]; self.prev = g; self.err.append(1 - float(near[vis].mean()))
        return True

    @staticmethod
    def _jump(H1, H0, a, b, shape):
        """Does this step move the picture's corners far more than the tracked points really moved?"""
        h, w = shape; c = np.array([[0, 0, 1.0], [w, 0, 1], [0, h, 1], [w, h, 1]]).T; p, q = H1 @ c, H0 @ c
        if (p[2] <= 0.05).any() or (q[2] <= 0.05).any():
            return True
        d = np.linalg.norm(p[:2] / p[2] - q[:2] / q[2], axis=0).max(); m = float(np.median(np.linalg.norm((b - a)[:, 0], axis=1)))
        return d > 4 * m + 0.02 * max(h, w)

    def _rekey(self, g, mask, H):
        p = cv2.goodFeaturesToTrack(g, 300, 0.01, 8, mask=mask)
        self.key = (g, p, H); self.cur = p if p is not None else np.zeros((0, 1, 2), np.float32); self.prev = g

    def result(self):
        """(N,3,3) pixel homographies frame0 -> frame i in full resolution, median background travel (fraction of width) and reliability."""
        Si = np.linalg.inv(self.S)
        H = np.array([Si @ h @ self.S for h in self.H])
        return H / H[:, 2:, 2:]


def camera_rotations(H, K, w, h):
    """Per-frame world->camera rotation (OpenCV axes) from background homographies; identity for a tripod shot."""
    n = len(H)
    g = np.stack(np.meshgrid(np.linspace(0.1 * w, 0.9 * w, 4), np.linspace(0.1 * h, 0.9 * h, 4)), -1).reshape(-1, 2)
    gh = np.c_[g, np.ones(len(g))]
    q = np.einsum('nij,mj->nmi', H, gh); q = q[..., :2] / q[..., 2:]
    travel = np.linalg.norm(q - g, axis=-1).mean(1) / max(w, h)
    if np.percentile(travel, 95) < 0.006:
        return np.repeat(np.eye(3)[None], n, 0), False
    Ki = np.linalg.inv(K); R = np.empty((n, 3, 3))
    for i in range(n):
        U, s, Vt = np.linalg.svd(Ki @ H[i] @ K)
        r = U @ Vt
        R[i] = r if np.linalg.det(r) > 0 else -r
    from scipy.signal import savgol_filter
    from .rot import mat_to_rotvec, rotvec_to_mat
    if n >= 9:                                                          # remove tracking jitter, keep real pans and shakes
        d = mat_to_rotvec(R); d = savgol_filter(np.unwrap(d, axis=0), 5, 2, axis=0) if np.abs(d).max() < 2.5 else d
        R = rotvec_to_mat(d)
    return R, True


def scene_lines(rgb, boxes, keep=160):
    """Long straight edges of the room outside the people, (M,4) pixels. Doors, walls and furniture show where 'up' is."""
    h, w = rgb.shape[:2]; k = min(1.0, 1100 / max(h, w)); g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else g
    r = cv2.createLineSegmentDetector().detect(g)[0]
    if r is None:
        return np.zeros((0, 4))
    r = r.reshape(-1, 4) / k; L = np.linalg.norm(r[:, 2:] - r[:, :2], axis=1); ok = L > 0.035 * np.hypot(w, h); m = (r[:, :2] + r[:, 2:]) / 2
    for b in boxes:
        q = 0.04 * (b[3] - b[1]); ok &= ~((m[:, 0] > b[0] - q) & (m[:, 0] < b[2] + q) & (m[:, 1] > b[1] - q) & (m[:, 1] < b[3] + q))
    r, L = r[ok], L[ok]
    return r[np.argsort(-L)[:keep]]
