"""The solved performance: everything the exporters, the viewer and the project file need."""
import json
import numpy as np
from .rot import mat_to_quat, quat_to_mat, quat_continuous, slerp
from .skeleton import NAMES, PARENTS, I
from .facehand import ARKIT


class Motion:
    """fps, per-frame global joint rotations (world, relative to the T-pose), hips position, face and gaze.

    World: Y up, metres, floor at y = 0. gaze: (N,2,2) eye-in-head yaw/pitch in rad for left/right eye.
    conf: dict of per-frame confidence 0..1 for 'govde', 'sol_el', 'sag_el', 'yuz', 'gozler'.
    """

    def __init__(self, fps, G, root, offsets, face=None, gaze=None, conf=None, contacts=None, extra=None, meta=None):
        n = len(G)
        self.fps, self.G, self.root, self.offsets = float(fps), np.asarray(G, float), np.asarray(root, float), np.asarray(offsets, float)
        self.face = np.zeros((n, len(ARKIT))) if face is None else np.asarray(face, float)
        self.gaze = np.zeros((n, 2, 2)) if gaze is None else np.asarray(gaze, float)
        self.conf = conf or {}
        self.contacts = np.zeros((n, 2), bool) if contacts is None else np.asarray(contacts, bool)
        self.extra = extra or {}            # tips, toe_tip, eyes, head_top (rest offsets)
        self.meta = meta or {}
        self.cams = []                      # [(K, R (N,3,3), t (N,3), frame shift)] world -> camera, for overlays

    def __len__(self):
        return len(self.G)

    def positions(self):
        P = np.empty(self.G.shape[:2] + (3,))
        P[:, 0] = self.root
        for j in range(1, len(PARENTS)):
            P[:, j] = P[:, PARENTS[j]] + self.G[:, PARENTS[j]] @ self.offsets[j]
        return P

    def resampled(self, fps, start=None, end=None):
        """Constant-rate resampling with slerp; also trims to [start, end] seconds."""
        n = len(self)
        t0 = 0.0 if start is None else max(0.0, start)
        t1 = (n - 1) / self.fps if end is None else min((n - 1) / self.fps, end)
        m = int(np.floor((t1 - t0) * fps + 1e-6)) + 1
        x = np.clip((t0 + np.arange(m) / fps) * self.fps, 0, n - 1)
        i = np.minimum(x.astype(int), max(n - 2, 0)); k = np.minimum(i + 1, n - 1); a = x - i
        lin = lambda v: v[i] * (1 - a.reshape((-1,) + (1,) * (v.ndim - 1))) + v[k] * a.reshape((-1,) + (1,) * (v.ndim - 1))
        q = quat_continuous(mat_to_quat(self.G))
        G = quat_to_mat(slerp(q[i], q[k], a[:, None, None]))
        near = np.where(a < .5, i, k)
        return Motion(fps, G, lin(self.root), self.offsets, lin(self.face), lin(self.gaze), {c: lin(v) for c, v in self.conf.items()},
                      self.contacts[near], self.extra, dict(self.meta))

    def save(self, path):
        ex = {'ex_' + k: v for k, v in self.extra.items()}
        cf = {'cf_' + k: v for k, v in self.conf.items()}
        np.savez_compressed(path, fps=self.fps, G=self.G.astype(np.float32), root=self.root, offsets=self.offsets, face=self.face.astype(np.float32),
                            gaze=self.gaze, contacts=self.contacts, names=NAMES, meta=json.dumps(self.meta), **ex, **cf,
                            **{f'cam{i}_{k}': v for i, c in enumerate(self.cams) for k, v in zip('KRts', c)})

    @staticmethod
    def load(path):
        z = np.load(path, allow_pickle=False)
        G = quat_to_mat(mat_to_quat(z['G'].astype(float)))
        m = Motion(float(z['fps']), G, z['root'], z['offsets'], z['face'], z['gaze'], {k[3:]: z[k] for k in z.files if k.startswith('cf_')},
                      z['contacts'], {k[3:]: z[k] for k in z.files if k.startswith('ex_')}, json.loads(str(z['meta'])))
        i = 0
        while f'cam{i}_K' in z.files:
            m.cams.append((z[f'cam{i}_K'], z[f'cam{i}_R'], z[f'cam{i}_t'], int(z[f'cam{i}_s']))); i += 1
        return m
