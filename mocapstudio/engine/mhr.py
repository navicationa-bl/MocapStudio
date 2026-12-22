"""MHR body model (Momentum Human Rig, Apache-2.0) evaluated in NumPy/SciPy, batched over frames."""
import os
import numpy as np
from scipy import sparse
from .rot import quat_mul, quat_to_mat, axis_mat, mat_to_euler, normalize, euler_to_mat

BODY_3DOF = np.array([(0, 2, 4), (6, 8, 10), (12, 13, 14), (15, 16, 17), (18, 19, 20), (21, 22, 23), (24, 25, 26), (27, 28, 29),
    (34, 35, 36), (37, 38, 39), (44, 45, 46), (53, 54, 55), (64, 65, 66), (85, 69, 73), (86, 70, 79), (87, 71, 82), (88, 72, 76),
    (91, 92, 93), (112, 96, 100), (113, 97, 106), (114, 98, 109), (115, 99, 103), (130, 131, 132)]).ravel()
BODY_1DOF = np.array([1, 3, 5, 7, 9, 11, 30, 31, 32, 33, 40, 41, 42, 43, 47, 48, 49, 50, 51, 52, 56, 57, 58, 59, 60, 61, 62, 63, 67, 68,
    74, 75, 77, 78, 80, 81, 83, 84, 89, 90, 94, 95, 101, 102, 104, 105, 107, 108, 110, 111, 116, 117, 118, 119, 120, 121, 122, 123])
BODY_TRANS = np.arange(124, 130)
HAND_DOF = [3, 1, 1, 3, 1, 1, 3, 1, 1, 3, 1, 1, 2, 3, 1, 1]
HAND_PARAMS = np.arange(62, 116)

JOINTS = ("body_world root l_upleg l_lowleg l_foot l_talocrural l_subtalar l_transversetarsal l_ball l_lowleg_twist1 l_lowleg_twist2 "
    "l_lowleg_twist3 l_lowleg_twist4 l_upleg_twist0 l_upleg_twist1 l_upleg_twist2 l_upleg_twist3 l_upleg_twist4 r_upleg r_lowleg r_foot "
    "r_talocrural r_subtalar r_transversetarsal r_ball r_lowleg_twist1 r_lowleg_twist2 r_lowleg_twist3 r_lowleg_twist4 r_upleg_twist0 "
    "r_upleg_twist1 r_upleg_twist2 r_upleg_twist3 r_upleg_twist4 c_spine0 c_spine1 c_spine2 c_spine3 r_clavicle r_uparm r_lowarm "
    "r_wrist_twist r_wrist r_pinky0 r_pinky1 r_pinky2 r_pinky3 r_pinky_null r_ring1 r_ring2 r_ring3 r_ring_null r_middle1 r_middle2 "
    "r_middle3 r_middle_null r_index1 r_index2 r_index3 r_index_null r_thumb0 r_thumb1 r_thumb2 r_thumb3 r_thumb_null r_lowarm_twist1 "
    "r_lowarm_twist2 r_lowarm_twist3 r_lowarm_twist4 r_uparm_twist0 r_uparm_twist1 r_uparm_twist2 r_uparm_twist3 r_uparm_twist4 "
    "l_clavicle l_uparm l_lowarm l_wrist_twist l_wrist l_pinky0 l_pinky1 l_pinky2 l_pinky3 l_pinky_null l_ring1 l_ring2 l_ring3 "
    "l_ring_null l_middle1 l_middle2 l_middle3 l_middle_null l_index1 l_index2 l_index3 l_index_null l_thumb0 l_thumb1 l_thumb2 "
    "l_thumb3 l_thumb_null l_lowarm_twist1 l_lowarm_twist2 l_lowarm_twist3 l_lowarm_twist4 l_uparm_twist0 l_uparm_twist1 l_uparm_twist2 "
    "l_uparm_twist3 l_uparm_twist4 c_neck c_neck_twist1 c_neck_twist0 c_head c_jaw c_teeth c_jaw_null c_tongue0 c_tongue1 c_tongue2 "
    "c_tongue3 c_tongue4 r_eye r_eye_null l_eye l_eye_null c_head_null").split()
J = {n: i for i, n in enumerate(JOINTS)}


def _xyz_from_6d(p):
    x = normalize(p[..., :3])
    z = normalize(np.cross(x, p[..., 3:]))
    y = np.cross(z, x)
    sy = np.hypot(x[..., 0], x[..., 1])
    sing = sy < 1e-6
    ex = np.where(sing, np.arctan2(-z[..., 1], y[..., 1]), np.arctan2(y[..., 2], z[..., 2]))
    ey = np.arctan2(-x[..., 2], sy)
    ez = np.where(sing, 0.0, np.arctan2(x[..., 1], x[..., 0]))
    return np.stack([ex, ey, ez], -1)


def decode_body(cont):
    """260-d continuous body code -> 133 model parameters."""
    b = cont.shape[0]
    n3 = len(BODY_3DOF)
    n1 = len(BODY_1DOF)
    out = np.zeros((b, 133))
    out[:, BODY_3DOF] = _xyz_from_6d(cont[:, :2 * n3].reshape(b, -1, 6)).reshape(b, -1)
    sc = cont[:, 2 * n3:2 * n3 + 2 * n1].reshape(b, -1, 2)
    out[:, BODY_1DOF] = np.arctan2(sc[..., 0], sc[..., 1])
    out[:, BODY_TRANS] = cont[:, 2 * n3 + 2 * n1:]
    return out


_c3 = np.concatenate([np.full(2 * k, k == 3) for k in HAND_DOF])
_m3 = np.concatenate([np.full(k, k == 3) for k in HAND_DOF])


def decode_hand(cont):
    """54-d continuous hand code -> 27 model parameters."""
    b = cont.shape[0]
    out = np.zeros((b, 27))
    out[:, _m3] = _xyz_from_6d(cont[:, _c3].reshape(b, -1, 6)).reshape(b, -1)
    sc = cont[:, ~_c3].reshape(b, -1, 2)
    out[:, ~_m3] = np.arctan2(sc[..., 0], sc[..., 1])
    return out


class MHR:
    def __init__(self, folder):
        with open(os.path.join(folder, 'body_model.lbs'), 'rb') as f:
            buf = f.read()
        h = np.frombuffer(buf, '<u4', 8)
        if h[0] != 0x4C425300 or h[1] != 3:
            raise ValueError('body_model.lbs biçimi tanınmadı')
        nj, ns, nv, nsh, nf, pc = (int(v) for v in h[2:8])
        self._o = 32

        def rd(n, t='<f4', shape=None):
            a = np.frombuffer(buf, t, n, self._o)
            self._o += n * 4
            return (a.reshape(shape) if shape else a).astype(np.float64 if t == '<f4' else np.int64)
        self.nj, self.nv = nj, nv
        self.PT = rd(nj * 7 * pc, shape=(nj * 7, pc))[:, :204]
        self.offsets = rd(nj * 3, shape=(nj, 3))
        self.prerot = rd(nj * 4, shape=(nj, 4))
        self.parents = rd(nj, '<i4')
        ib = rd(nj * 8, shape=(nj, 8))
        self.ib_t, self.ib_R, self.ib_s = ib[:, :3], quat_to_mat(ib[:, 3:7]), ib[:, 7]
        self.skin_j, self.skin_w, self.skin_v = rd(ns, '<i4'), rd(ns), rd(ns, '<i4')
        self.base = rd(nv * 3, shape=(nv, 3))
        self.shape_vec = rd(nsh * nv * 3, shape=(nsh, nv * 3)).astype(np.float32)
        self._o += nf * nv * 3 * 4
        self.scale_mean = rd(68)
        self.scale_comps = rd(28 * 68, shape=(28, 68))
        self.hand_mean = rd(54)
        rd(54 * 54)
        self.hand_l, self.hand_r = rd(27, '<i4'), rd(27, '<i4')

        with open(os.path.join(folder, 'correctives.bin'), 'rb') as f:
            c = f.read()
        _, _, _, _, nfeat, nhid, nout, n1, n2 = np.frombuffer(c, '<i4', 9)
        o = 36
        arr = []
        for n in (n1, n2):
            r = np.frombuffer(c, '<i4', n, o); k = np.frombuffer(c, '<i4', n, o + 4 * n); v = np.frombuffer(c, '<f4', n, o + 8 * n)
            o += 12 * n
            arr.append((r, k, v))
        self.c1 = sparse.csr_matrix((arr[0][2], (arr[0][0], arr[0][1])), shape=(nhid, nfeat))
        self.c2 = sparse.csr_matrix((arr[1][2], (arr[1][0], arr[1][1])), shape=(nout, nhid))

        with open(os.path.join(folder, 'hand_runtime.bin'), 'rb') as f:
            hb = f.read()
        fl = np.frombuffer(hb, '<f4', nj * 9 + 15, 16).astype(float)
        self.joint_rotation = fl[:nj * 9].reshape(nj, 3, 3)
        self.r_wrist, self.root = fl[nj * 9:nj * 9 + 3], fl[nj * 9 + 3:nj * 9 + 6]
        self.l2w_wrist = fl[nj * 9 + 6:].reshape(3, 3)
        self.nonhand = np.frombuffer(hb, '<i4', 145, 16 + 4 * (nj * 9 + 15)).astype(int)

        with open(os.path.join(folder, 'keypoint_mapping.bin'), 'rb') as f:
            kb = f.read()
        nr, nc, nnz = np.frombuffer(kb, '<u4', 3)
        rec = np.frombuffer(kb, np.dtype([('r', '<i4'), ('c', '<i4'), ('v', '<f4')]), nnz, 12)
        used = np.unique(rec['c'][rec['c'] < nv])
        slot = np.full(nc, -1); slot[used] = np.arange(len(used)); slot[nv:] = len(used) + np.arange(nj)
        self.kp = sparse.csr_matrix((rec['v'], (rec['r'], slot[rec['c']])), shape=(nr, len(used) + nj))
        self.sub = self._subset(used)
        self.full = None

    def _subset(self, idx):
        slot = np.full(self.nv, -1); slot[idx] = np.arange(len(idx))
        keep = slot[self.skin_v] >= 0
        rows = (idx[:, None] * 3 + np.arange(3)).ravel()
        W = sparse.csr_matrix((self.skin_w[keep], (slot[self.skin_v[keep]], self.skin_j[keep])), shape=(len(idx), self.nj)).toarray()
        return dict(base=self.base[idx], shape=self.shape_vec[:, rows].astype(float), c2=self.c2[rows], W=W, n=len(idx))

    def skeleton(self, mp):
        """model params (B,204) -> joint params, global rotations, positions (cm) and scales."""
        b = len(mp)
        jp = (mp @ self.PT.T).reshape(b, self.nj, 7)
        cx, sx, cy, sy, cz, sz = np.cos(jp[..., 3]), np.sin(jp[..., 3]), np.cos(jp[..., 4]), np.sin(jp[..., 4]), np.cos(jp[..., 5]), np.sin(jp[..., 5])
        E = np.stack([np.stack([cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx], -1),
                      np.stack([sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx], -1),
                      np.stack([-sy, cy * sx, cy * cx], -1)], -2)
        Rl = quat_to_mat(self.prerot)[None] @ E
        tl = self.offsets[None] + jp[..., :3]
        sl = np.exp2(jp[..., 6])
        R = np.empty((b, self.nj, 3, 3)); t = np.empty((b, self.nj, 3)); s = np.empty((b, self.nj))
        for j in range(self.nj):
            p = self.parents[j]
            if p < 0:
                R[:, j], t[:, j], s[:, j] = Rl[:, j], tl[:, j], sl[:, j]
            else:
                R[:, j] = R[:, p] @ Rl[:, j]
                t[:, j] = t[:, p] + s[:, p, None] * np.einsum('bij,bj->bi', R[:, p], tl[:, j])
                s[:, j] = s[:, p] * sl[:, j]
        return E, R, t, s

    def verts(self, sub, E, R, t, s, shape):
        b = len(R)
        v = sub['base'][None] + (shape @ sub['shape']).reshape(b, -1, 3)
        feat = np.concatenate([E[:, 2:, :, 0], E[:, 2:, :, 1]], -1)
        feat[..., 0] -= 1; feat[..., 4] -= 1
        hid = np.maximum(self.c1 @ feat.reshape(b, -1).T, 0)
        v = v + (sub['c2'] @ hid).T.reshape(b, -1, 3)
        Rs = R @ self.ib_R[None] * (s * self.ib_s)[..., None, None]
        ts = t + s[..., None] * np.einsum('bjik,jk->bji', R, self.ib_t)
        M = np.einsum('vj,bjik->bvik', sub['W'], Rs, optimize=True)
        T = np.einsum('vj,bji->bvi', sub['W'], ts, optimize=True)
        return np.einsum('bvik,bvk->bvi', M, v) + T

    def forward(self, g_rot, body, hand, scale, shape, hand_model=False, keypoints=True, mesh=False):
        """Returns dict in camera axes (x right, y down, z forward), metres, root relative; rotations in MHR axes."""
        b = len(g_rot)
        g_tr = np.zeros((b, 3))
        if hand_model:
            Rg = euler_to_mat('ZYX', g_rot[:, ::-1])
            new = mat_to_euler('ZYX', Rg @ self.l2w_wrist)[:, ::-1]
            g_tr = -(np.einsum('bij,j->bi', euler_to_mat('ZYX', new[:, ::-1]), self.r_wrist - self.root) + self.root)
            g_rot = new
        mp = np.concatenate([g_tr * 10, g_rot, body[:, :130], self.scale_mean + scale @ self.scale_comps], 1)
        if hand is not None:
            mp[:, self.hand_l] = decode_hand(self.hand_mean + hand[:, :54])
            mp[:, self.hand_r] = decode_hand(self.hand_mean + hand[:, 54:])
        if hand_model:
            mp[:, self.nonhand] = 0
        E, R, t, s = self.skeleton(mp)
        flip = np.array([1.0, -1.0, -1.0])
        out = dict(model_params=mp, rots=R, joints=t / 100 * flip)
        if keypoints:
            v = self.verts(self.sub, E, R, t, s, shape)
            allp = np.concatenate([v, t], 1) / 100
            k = (self.kp @ allp.transpose(1, 0, 2).reshape(allp.shape[1], -1)).reshape(-1, b, 3).transpose(1, 0, 2)
            if hand_model:
                k[:, :21] = 0; k[:, 42:] = 0
            out['kp3d'] = k * flip
        if mesh:
            if self.full is None:
                self.full = self._subset(np.arange(self.nv))
            out['verts'] = self.verts(self.full, E, R, t, s, shape) / 100 * flip
        return out
