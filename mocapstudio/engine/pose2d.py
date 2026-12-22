"""Person detection (YOLOX-m HumanArt) and 133-point whole-body 2D pose (RTMW). Both Apache-2.0 (OpenMMLab)."""
import cv2
import numpy as np

M2, S2 = np.array([123.675, 116.28, 103.53], np.float32), np.array([58.395, 57.12, 57.375], np.float32)


class PersonDetector:
    def __init__(self, sess):
        self.s = sess
        self.size = 640

    def __call__(self, rgb, thr=0.35):
        h, w = rgb.shape[:2]
        r = min(self.size / h, self.size / w)
        im = cv2.resize(rgb, (max(1, int(w * r)), max(1, int(h * r))), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
        pad = np.full((self.size, self.size, 3), 114, np.uint8)
        pad[:im.shape[0], :im.shape[1]] = im
        x = pad[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32)
        out = self.s.run(None, {self.s.get_inputs()[0].name: x})
        d = out[0]
        d = d[0] if d.ndim == 3 else d
        if d.shape[-1] >= 5:                    # exported with NMS: x0 y0 x1 y1 score
            box, sc = d[:, :4] / r, d[:, 4]
        else:
            box, sc = d[:, :4] / r, out[1].ravel()
        k = sc > thr
        box = box[k]; box[:, [0, 2]] = box[:, [0, 2]].clip(0, w); box[:, [1, 3]] = box[:, [1, 3]].clip(0, h)
        return np.concatenate([box, sc[k, None]], 1).astype(float)


class WholeBody2D:
    """Returns (N,133,3): x, y, score in image pixels."""

    def __init__(self, sess, batch=4):
        self.s = sess
        self.h, self.w = 384, 288
        self.batch = batch
        self.dyn = not isinstance(sess.get_inputs()[0].shape[0], int)

    def _affine(self, box, pad=1.25):
        x0, y0, x1, y1 = box[:4]
        w, h = (x1 - x0) * pad, (y1 - y0) * pad
        a = self.w / self.h
        w, h = (w, w / a) if w > h * a else (h * a, h)
        k = self.w / max(w, 1e-3)
        return np.array([[k, 0, self.w / 2 - k * (x0 + x1) / 2], [0, k, self.h / 2 - k * (y0 + y1) / 2]])

    def __call__(self, imgs, boxes):
        A = [self._affine(b) for b in boxes]
        x = np.empty((len(imgs), 3, self.h, self.w), np.float32)
        for i, (im, a) in enumerate(zip(imgs, A)):
            if a[0, 0] < 0.5:
                im = cv2.GaussianBlur(im, (0, 0), 0.4 / a[0, 0])
            c = cv2.warpAffine(im, a, (self.w, self.h), flags=cv2.INTER_LINEAR)
            x[i] = ((c.astype(np.float32) - M2) / S2).transpose(2, 0, 1)
        res = []
        step = self.batch if self.dyn else 1
        for i in range(0, len(x), step):
            sx, sy = self.s.run(None, {self.s.get_inputs()[0].name: x[i:i + step]})
            res.append(self._decode(sx, sy))
        p = np.concatenate(res)
        for i, a in enumerate(A):
            p[i, :, :2] = (p[i, :, :2] - a[:, 2]) / a[0, 0]
        return p

    @staticmethod
    def _decode(sx, sy, split=2.0):
        def peak(s):
            k = s.argmax(-1)
            v = np.take_along_axis(s, k[..., None], -1)[..., 0]
            i = np.clip(k, 1, s.shape[-1] - 2)
            l, c, r = (np.take_along_axis(s, (i + d)[..., None], -1)[..., 0] for d in (-1, 0, 1))
            den = l - 2 * c + r
            off = np.where(np.abs(den) > 1e-6, 0.5 * (l - r) / np.where(np.abs(den) > 1e-6, den, 1), 0)     # sub-bin
            return k + np.clip(off, -0.5, 0.5) * (i == k), v
        px, vx = peak(sx); py, vy = peak(sy)
        return np.stack([px / split, py / split, np.minimum(vx, vy)], -1).astype(float)
