"""Whole-clip pose optimisation.

Unknowns per frame: a small world-axis rotation for every joint plus the root translation. Bone lengths are constant. All
frames are solved together (block-banded Gauss-Newton), so every frame is supported by its neighbours in time.
"""
import numpy as np
from scipy.linalg import solveh_banded
from .rot import rotvec_to_mat, mat_to_rotvec


def skew(v):
    o = np.zeros_like(v[..., 0])
    return np.stack([np.stack([o, -v[..., 2], v[..., 1]], -1), np.stack([v[..., 2], o, -v[..., 0]], -1),
                     np.stack([-v[..., 1], v[..., 0], o], -1)], -2)


class Problem:
    def __init__(self, parents, offsets, G, root):
        self.par, self.off = np.asarray(parents), np.asarray(offsets, float)
        self.G, self.root = G.copy(), root.copy()
        self.n, self.j = G.shape[:2]
        self.D = 3 * self.j + 3
        self.chain = []
        for b in range(self.j):
            c = [b]
            while self.par[c[-1]] >= 0:
                c.append(int(self.par[c[-1]]))
            self.chain.append(c)
        self.points, self.rot_prior, self.root_prior, self.hinges, self.acc = [], [], None, [], None

    # terms ----------------------------------------------------------------------------------------------------
    def add_projection(self, bones, marks, uv, w, K, Rc, tc, sigma, huber=2.5):
        """2D observations uv (N,M,2) with weights w (N,M). Rc (N|1,3,3), tc (N|1,3): world -> camera."""
        self.points.append(dict(kind='2d', b=np.asarray(bones), m=np.asarray(marks, float), z=np.nan_to_num(uv), w=np.where(np.isfinite(uv).all(-1), w, 0.0),
                                K=np.asarray(K, float), R=np.broadcast_to(Rc, (self.n, 3, 3)), t=np.broadcast_to(tc, (self.n, 3)), s=sigma, h=huber))

    def add_position(self, bones, marks, target, w, sigma, huber=None, relative=False):
        """3D targets (N,M,3); w (N,M) or (N,M,3). relative=True compares positions relative to the root."""
        w = np.asarray(w, float)
        self.points.append(dict(kind='3d', b=np.asarray(bones), m=np.asarray(marks, float), z=np.nan_to_num(target),
                                w=w if w.ndim == 3 else np.repeat(w[..., None], 3, -1), s=sigma, h=huber, rel=relative))

    def add_rotation(self, target, w, sigma):
        """Global orientation prior: target (N,J,3,3), w (N,J), sigma scalar or (J,) in rad."""
        self.rot_prior.append((target, w / np.broadcast_to(sigma, (self.j,)) ** 2))

    def set_smooth(self, sig_rot, sig_root, scale=None):
        """Standard deviations of angular (J,) and linear (3,) acceleration per frame^2."""
        w = np.concatenate([np.repeat(1 / np.broadcast_to(sig_rot, (self.j,)) ** 2, 3), 1 / np.broadcast_to(sig_root, (3,)) ** 2])
        self.acc = w

    def add_hinge(self, child, axis, sigma, limits=None):
        """child bends relative to its parent mostly about `axis` (parent rest frame)."""
        self.hinges.append((child, np.asarray(axis, float), sigma, limits))

    # evaluation -----------------------------------------------------------------------------------------------
    def fk(self):
        P = np.empty((self.n, self.j, 3))
        for b in range(self.j):
            p = self.par[b]
            P[:, b] = self.root if p < 0 else P[:, p] + self.G[:, p] @ self.off[b]
        return P

    def marks(self, bones, marks, P=None):
        P = self.fk() if P is None else P
        return P[:, bones] + np.einsum('nmij,mj->nmi', self.G[:, bones], marks)

    def _jac(self, bones, marks, rel):
        """d(point)/d(variables): (N,M,3,D)."""
        J = np.zeros((self.n, len(bones), 3, self.D))
        for k, (b, m) in enumerate(zip(bones, marks)):
            v = m
            for a in self.chain[b]:
                J[:, k, :, 3 * a:3 * a + 3] = -skew(self.G[:, a] @ v)
                v = self.off[a]
        if not rel:
            J[..., -3:] = np.eye(3)
        return J

    def _accumulate(self):
        n, D = self.n, self.D
        H = np.zeros((n, D, D)); g = np.zeros((n, D))
        P = self.fk()
        cost = 0.0
        for o in self.points:
            p = self.marks(o['b'], o['m'], P)
            if o['kind'] == '2d':
                c = np.einsum('nij,nmj->nmi', o['R'], p) + o['t'][:, None]
                z = np.maximum(c[..., 2], 0.1)
                fx, fy, cx, cy = o['K'][0, 0], o['K'][1, 1], o['K'][0, 2], o['K'][1, 2]
                r = np.stack([c[..., 0] / z - (o['z'][..., 0] - cx) / fx, c[..., 1] / z - (o['z'][..., 1] - cy) / fy], -1)
                zref = z.mean(1, keepdims=True)                      # express residuals in metres at the subject's depth
                Q = np.zeros(c.shape[:2] + (2, 3))
                Q[..., 0, 0] = Q[..., 1, 1] = 1 / z
                Q[..., 0, 2], Q[..., 1, 2] = -c[..., 0] / z ** 2, -c[..., 1] / z ** 2
                r = r * zref[..., None]; Q = Q * zref[..., None, None]
                L = Q @ o['R'][:, None]
                w = o['w']
                e = np.linalg.norm(r, axis=-1) / o['s']
                rw = w * np.where(e > o['h'], o['h'] / np.maximum(e, 1e-9) * np.where(e > 4 * o['h'], (4 * o['h'] / np.maximum(e, 1e-9)) ** 2, 1), 1) / o['s'] ** 2
                Jp = L @ self._jac(o['b'], o['m'], False)
                sw = np.sqrt(rw)[..., None]
                A = (Jp * sw[..., None]).reshape(n, -1, D); y = (r * sw).reshape(n, -1)
            else:
                t = o['z']
                r = p - (P[:, :1] if o['rel'] else 0) - t
                w = o['w'] / o['s'] ** 2
                if o['h']:
                    e = np.linalg.norm(r, axis=-1, keepdims=True) / o['s']
                    w = w * np.where(e > o['h'], o['h'] / np.maximum(e, 1e-9), 1)
                sw = np.sqrt(w)
                A = (self._jac(o['b'], o['m'], o['rel']) * sw[..., None]).reshape(n, -1, D); y = (r * sw).reshape(n, -1)
            At = np.swapaxes(A, 1, 2)
            H += At @ A
            g += np.einsum('nij,nj->ni', At, y)
            cost += float((y ** 2).sum())
        di = np.arange(D)
        for T, w in self.rot_prior:
            e = mat_to_rotvec(self.G @ np.swapaxes(T, -1, -2))
            a = np.linalg.norm(e, axis=-1)
            w = w * np.where(a > 0.6, 0.6 / np.maximum(a, 1e-9), 1)        # robust to flipped single-frame estimates
            d = np.repeat(w, 3, 1)
            H[:, di[:-3], di[:-3]] += d
            g[:, :-3] += d * e.reshape(n, -1)
            cost += float((d * e.reshape(n, -1) ** 2).sum())
        if self.root_prior is not None:
            t, w = self.root_prior
            H[:, di[-3:], di[-3:]] += w; g[:, -3:] += w * (self.root - t)
        for c, ax, sg, lim in self.hinges:
            p = self.par[c]
            Rl = np.swapaxes(self.G[:, p], -1, -2) @ self.G[:, c]
            e = mat_to_rotvec(Rl)
            B = np.eye(3) - np.outer(ax, ax)
            M = B[None] @ np.swapaxes(self.G[:, p], -1, -2)                # maps world perturbation to off-axis parent frame
            r = e @ B.T
            w = np.full(n, 1 / sg ** 2)
            Hh = np.swapaxes(M, 1, 2) @ M * w[:, None, None]; gh = np.einsum('nji,nj->ni', M, r) * w[:, None]
            self._pair(H, g, c, p, Hh, gh)
            if lim is not None:
                ang = e @ ax
                viol = np.minimum(ang - lim[0], 0) + np.maximum(ang - lim[1], 0)
                aw = self.G[:, p] @ ax
                w2 = (viol != 0) / 0.05 ** 2
                self._pair(H, g, c, p, aw[:, :, None] * aw[:, None, :] * w2[:, None, None], aw * (viol * w2)[:, None])
        return H, g, cost

    @staticmethod
    def _pair(H, g, c, p, Hh, gh):
        ci, pi = slice(3 * c, 3 * c + 3), slice(3 * p, 3 * p + 3)
        H[:, ci, ci] += Hh; H[:, pi, pi] += Hh; H[:, ci, pi] -= Hh; H[:, pi, ci] -= np.swapaxes(Hh, 1, 2)
        g[:, ci] += gh; g[:, pi] -= gh

    def _temporal(self):
        w = mat_to_rotvec(self.G[1:] @ np.swapaxes(self.G[:-1], -1, -2))
        a = (w[1:] - w[:-1]).reshape(self.n - 2, -1)
        ar = self.root[2:] - 2 * self.root[1:-1] + self.root[:-2]
        return np.concatenate([a, ar], 1)

    def step(self, damping=1e-3):
        n, D = self.n, self.D
        H, g, cost = self._accumulate()
        u = 2 * D if n >= 3 else D - 1
        ab = np.zeros((u + 1, n * D))
        i, k = np.triu_indices(D)
        base = np.arange(n) * D
        for a, b in zip(i, k):
            ab[u + a - b, base + b] = H[:, a, b]
        ab[u] += damping * ab[u] + 1e-6
        if n >= 3 and self.acc is not None:
            r = self._temporal()
            W = self.acc
            for c0, off in ((1.0, 0), (-2.0, 1), (1.0, 2)):
                g[off:n - 2 + off] += c0 * W * r
                for c1, off1 in ((1.0, 0), (-2.0, 1), (1.0, 2)):
                    if off1 >= off:
                        idx = (np.arange(n - 2)[:, None] + off1) * D + np.arange(D)
                        ab[u - (off1 - off) * D, idx.ravel()] += np.tile(c0 * c1 * W, n - 2)
            cost += float((W * r ** 2).sum())
        x = -solveh_banded(ab, g.ravel(), overwrite_ab=True, check_finite=False).reshape(n, D)
        th = x[:, :-3].reshape(n, self.j, 3)
        a = np.linalg.norm(th, axis=-1, keepdims=True)
        th = th * np.minimum(1, 0.7 / np.maximum(a, 1e-9))
        self.G = rotvec_to_mat(th) @ self.G
        self.root = self.root + x[:, -3:]
        return cost, float(np.abs(th).max())

    def solve(self, iters=8, tol=2e-3):
        for _ in range(iters):
            c, d = self.step()
            if d < tol:
                break
        return c
