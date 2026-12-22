"""Vectorised rotation helpers (NumPy only). Matrices act on column vectors; quaternions are xyzw."""
import numpy as np


def normalize(v, axis=-1, eps=1e-9):
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), eps)


def quat_mul(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz], -1)


def quat_to_mat(q):
    q = normalize(q)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def mat_to_quat(m):
    m = np.asarray(m, float)
    shape = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    t = np.einsum('nii->n', m)
    cand = np.stack([1 + 2 * m[:, 0, 0] - t, 1 + 2 * m[:, 1, 1] - t, 1 + 2 * m[:, 2, 2] - t, 1 + t], -1)
    k = cand.argmax(-1)
    q = np.zeros((len(m), 4))
    a, b, c = m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]
    xy, xz, yz = m[:, 0, 1] + m[:, 1, 0], m[:, 0, 2] + m[:, 2, 0], m[:, 1, 2] + m[:, 2, 1]
    rows = [np.stack([cand[:, 0], xy, xz, a], -1), np.stack([xy, cand[:, 1], yz, b], -1),
            np.stack([xz, yz, cand[:, 2], c], -1), np.stack([a, b, c, cand[:, 3]], -1)]
    for i in range(4):
        s = k == i
        q[s] = rows[i][s]
    return normalize(q).reshape(shape + (4,))


def rotvec_to_mat(v):
    v = np.asarray(v, float)
    a = np.linalg.norm(v, axis=-1, keepdims=True)
    half = a / 2
    s = np.where(a > 1e-8, np.sin(half) / np.maximum(a, 1e-12), 0.5)
    return quat_to_mat(np.concatenate([v * s, np.cos(half)], -1))


def quat_to_rotvec(q):
    q = normalize(q)
    q = np.where(q[..., 3:] < 0, -q, q)
    n = np.linalg.norm(q[..., :3], axis=-1, keepdims=True)
    ang = 2 * np.arctan2(n, q[..., 3:])
    return q[..., :3] * np.where(n > 1e-9, ang / np.maximum(n, 1e-12), 2.0)


def mat_to_rotvec(m):
    return quat_to_rotvec(mat_to_quat(m))


def axis_mat(axis, a):
    """Rotation matrices about a principal axis (0=x, 1=y, 2=z)."""
    a = np.asarray(a, float)
    c, s, o, i = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    if axis == 0:
        r = [[i, o, o], [o, c, -s], [o, s, c]]
    elif axis == 1:
        r = [[c, o, s], [o, i, o], [-s, o, c]]
    else:
        r = [[c, -s, o], [s, c, o], [o, o, i]]
    return np.stack([np.stack(x, -1) for x in r], -2)


def euler_to_mat(order, ang):
    """Intrinsic euler: order 'ZYX' -> Rz(a0) Ry(a1) Rx(a2)."""
    ax = ['XYZ'.index(c) for c in order]
    return axis_mat(ax[0], ang[..., 0]) @ axis_mat(ax[1], ang[..., 1]) @ axis_mat(ax[2], ang[..., 2])


def mat_to_euler(order, m):
    """Inverse of euler_to_mat for the six Tait-Bryan orders."""
    i, j, k = ['XYZ'.index(c) for c in order]
    s = 1.0 if (j - i) % 3 == 1 else -1.0
    b = np.arcsin(np.clip(s * m[..., i, k], -1, 1))
    a = np.arctan2(-s * m[..., j, k], m[..., k, k])
    c = np.arctan2(-s * m[..., i, j], m[..., i, i])
    lock = np.abs(m[..., i, k]) > 0.9999999
    a = np.where(lock, np.arctan2(s * m[..., k, j], m[..., j, j]), a)
    c = np.where(lock, 0.0, c)
    return np.stack([a, b, c], -1)


def quat_continuous(q):
    """Flip signs along axis 0 so that consecutive quaternions stay in one hemisphere."""
    q = np.array(q, float)
    d = np.sum(q[1:] * q[:-1], -1)
    sign = np.cumprod(np.where(d < 0, -1.0, 1.0), axis=0)
    q[1:] *= sign[..., None]
    return q


def slerp(a, b, t):
    d = np.sum(a * b, -1, keepdims=True)
    b = np.where(d < 0, -b, b)
    d = np.clip(np.abs(d), -1, 1)
    th = np.arccos(d)
    s = np.sin(th)
    t = np.asarray(t, float)
    small = s < 1e-6
    wa = np.where(small, 1 - t, np.sin((1 - t) * th) / np.maximum(s, 1e-12))
    wb = np.where(small, t, np.sin(t * th) / np.maximum(s, 1e-12))
    return normalize(wa * a + wb * b)


def rot_between(a, b):
    """Smallest rotation matrix taking direction a to direction b (broadcasts)."""
    a, b = normalize(np.asarray(a, float)), normalize(np.asarray(b, float))
    a, b = np.broadcast_arrays(a, b)
    v = np.cross(a, b)
    w = 1 + np.sum(a * b, -1, keepdims=True)
    alt = np.cross(a, np.where(np.abs(a[..., :1]) < 0.9, [1.0, 0, 0], [0, 1.0, 0]))
    v = np.where(w < 1e-6, alt, v)
    w = np.where(w < 1e-6, 0.0, w)
    return quat_to_mat(np.concatenate([v, w], -1))


def twist_angle(R, axis):
    """Signed twist (rad) of rotation matrix R about unit axis (swing-twist)."""
    q = mat_to_quat(R)
    p = np.sum(q[..., :3] * axis, -1)
    a = 2 * np.arctan2(p, q[..., 3])
    return (a + np.pi) % (2 * np.pi) - np.pi


def frame_from(primary, secondary, pa=1, sa=2):
    """Orthonormal frame (columns) whose axis `pa` follows primary and axis `sa` leans to secondary."""
    p = normalize(primary)
    s = secondary - np.sum(secondary * p, -1, keepdims=True) * p
    s = normalize(s)
    ta = 3 - pa - sa
    sign = 1.0 if (sa - pa) % 3 == 1 else -1.0
    t = np.cross(p, s) * sign
    out = [None] * 3
    out[pa], out[sa], out[ta] = p, s, t
    return np.stack(out, -1)
