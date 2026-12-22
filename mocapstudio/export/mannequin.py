"""Procedural dummy character: capsule body, articulated fingers, ICT-FaceKit head (MIT) with the 52 ARKit morphs, eyes, teeth."""
import os
import numpy as np
from ..engine.skeleton import I, NAMES, FINGERS, PARENTS
from ..engine.facehand import DATA
from ..engine.rot import frame_from, normalize

MATERIALS = [('Govde', (.62, .65, .70)), ('Eklem', (.20, .23, .28)), ('Yuz', (.80, .62, .53)), ('GozAki', (.95, .95, .95)), ('Iris', (.10, .22, .35)),
             ('AgizIci', (.28, .07, .07)), ('Dis', (.93, .91, .85)), ('Dudak', (.70, .36, .34)), ('Kas', (.20, .13, .09)), ('DisEti', (.55, .22, .22)), ('Bebek', (.01, .01, .01))]

class _B:
    def __init__(self):
        self.v, self.t, self.m, self.w, self.n = [], [], [], [], 0

    def add(self, v, t, mat, weights):
        """weights: joint index or (V,k) list of [(joint, w)...] arrays."""
        v = np.asarray(v, float); t = np.asarray(t, int)
        self.v.append(v); self.t.append(t + self.n); self.m.append(np.full(len(t), mat) if np.isscalar(mat) else np.asarray(mat))
        if np.isscalar(weights):
            W = np.zeros((len(v), 4)); K = np.zeros((len(v), 4), int); W[:, 0] = 1; K[:, 0] = weights
        else:
            K, W = weights
        self.w.append((K, W)); s = self.n; self.n += len(v)
        return s


def _loft(rings, close=(True, True)):
    r, k = len(rings), len(rings[0])
    v = [p for ring in rings for p in ring]
    t = []
    for i in range(r - 1):
        for j in range(k):
            a, b = i * k + j, i * k + (j + 1) % k
            t += [(a, b, b + k), (a, b + k, a + k)]
    for e, ring, flip in ((0, rings[0], True), (r - 1, rings[-1], False)):
        if close[0 if flip else 1]:
            c = len(v); v.append(np.mean(ring, 0))
            for j in range(k):
                a, b = e * k + j, e * k + (j + 1) % k
                t.append((b, a, c) if flip else (a, b, c))
    return np.array(v), np.array(t)


def _capsule(a, b, ra, rb, seg=10, cap=3):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a; L = np.linalg.norm(d)
    F = frame_from(d if L > 1e-6 else np.array([0, 1.0, 0]), np.array([0.13, 0.2, 1.0]), 1, 2)
    ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    circ = np.stack([np.cos(ang), 0 * ang, -np.sin(ang)], 1)
    rings = []
    for k in range(cap):
        th = np.pi / 2 * (1 - (k + .3) / cap)
        rings.append(a + (circ * ra * np.cos(th) + [0, -ra * np.sin(th), 0]) @ F.T)
    rings.append(a + circ * ra @ F.T); rings.append(b + circ * rb @ F.T)
    for k in range(cap):
        th = np.pi / 2 * (k + .7) / cap
        rings.append(b + (circ * rb * np.cos(th) + [0, rb * np.sin(th), 0]) @ F.T)
    return _loft(rings)


def _sphere(c, r, F=np.eye(3), nu=14, nv=9):
    rings = []
    for i in range(1, nv):
        th = np.pi * i / nv
        a = np.linspace(0, 2 * np.pi, nu, endpoint=False)
        rings.append(np.asarray(c) + (np.stack([np.sin(th) * np.cos(a), np.sin(th) * np.sin(a), np.full(nu, np.cos(th))], 1) * r) @ np.asarray(F).T)
    v, t = _loft(rings)
    v[-2], v[-1] = np.asarray(c) + np.asarray(F) @ [0, 0, r], np.asarray(c) - np.asarray(F) @ [0, 0, r]
    return v, t[:, ::-1]


_head = None


def head_mesh():
    global _head
    if _head is None:
        z = np.load(os.path.join(DATA, 'head_mesh.npz')); _head = {k: z[k] for k in z.files}
        _head['v'] = _head['v'].astype(float); _head['t'] = _head['t'].astype(int); _head['part'] = _head['part'].astype(int)
    return _head


def normals(v, t):
    fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, t[:, k], fn)
    return normalize(n)


def build(motion, rest, shift=0):
    b = _B()
    ex = motion.extra
    P = {n: rest[i] for i, n in enumerate(NAMES)}
    j = lambda n: I[n] + shift
    # torso: lofted ellipses with weights blended along the spine
    hips, neck = P['Hips'], P['Neck']
    hw = abs(P['LeftUpLeg'][0]) + .065
    sw = abs(P['LeftArm'][0])
    ys = np.array([P['LeftUpLeg'][1] - .075, P['LeftUpLeg'][1] - .03, hips[1] + .03, P['Spine'][1] + .02, P['Spine1'][1] + .03, (P['Spine1'][1] + P['Spine2'][1]) / 2 + .02,
                   P['Spine2'][1] + .03, P['LeftArm'][1] + .015, P['LeftArm'][1] + .055, neck[1] + .01])
    wx = np.array([hw * .55, hw * .98, hw * 1.02, hw * .86, hw * .86, sw * .92, sw * .98, sw * .86, sw * .5, .055])
    wz = np.array([.06, .105, .115, .10, .105, .12, .12, .095, .075, .055])
    cz = np.interp(ys, [hips[1], P['Spine'][1], P['Spine1'][1], P['Spine2'][1], neck[1]], [0, 0, -.0, -.0, 0]) + .012
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    sup = lambda u: np.sign(u) * np.abs(u) ** .82
    rings = [np.stack([x * sup(np.cos(a)), np.full(24, y), z0 - z * sup(np.sin(a))], 1) for y, x, z, z0 in zip(ys, wx, wz, cz)]
    v, t = _loft(rings)
    chain = ['Hips', 'Spine', 'Spine1', 'Spine2', 'Neck']
    key = np.array([(P['Hips'][1] + P['Spine'][1]) / 2, P['Spine'][1] + .05, P['Spine1'][1] + .06, P['Spine2'][1] + .02, P['Neck'][1] + .03])
    K = np.zeros((len(v), 4), int); W = np.zeros((len(v), 4))
    f = np.interp(v[:, 1], key, np.arange(5)); i0 = np.minimum(f.astype(int), 3); fr = f - i0
    K[:, 0] = [j(chain[q]) for q in i0]; K[:, 1] = [j(chain[q + 1]) for q in i0]; W[:, 0] = 1 - fr; W[:, 1] = fr
    b.add(v, t, 0, (K, W))
    # limbs
    for S in ('Left', 'Right'):
        for n0, n1, r0, r1 in (('Arm', 'ForeArm', .050, .038), ('ForeArm', 'Hand', .038, .026), ('UpLeg', 'Leg', .083, .052), ('Leg', 'Foot', .052, .034)):
            v, t = _capsule(P[S + n0], P[S + n1], r0, r1, 14, 4); b.add(v, t, 0, j(S + n0))
        for n0, r in (('Arm', .056), ('ForeArm', .041), ('Hand', .029), ('Leg', .056), ('Foot', .040)):
            v, t = _sphere(P[S + n0], r); b.add(v, t, 1, j(S + n0))
        ft, ball = P[S + 'Foot'], P[S + 'ToeBase']
        toe = ball + ex['toe_l' if S == 'Left' else 'toe_r'] if 'toe_l' in ex else ball + [0, 0, .07]
        heel = np.array([ft[0], ball[1] + .008, ft[2] - .045])
        v, t = _capsule(heel, ball, .034, .037, 14, 4); b.add(v, t, 0, j(S + 'Foot'))
        v, t = _capsule(ft, (heel + ball) / 2 + [0, .01, 0], .036, .034, 14, 4); b.add(v, t, 0, j(S + 'Foot'))
        v, t = _capsule(ball, ball + (toe - ball) * .8, .035, .024, 14, 4); b.add(v, t, 1, j(S + 'ToeBase'))
        w = P[S + 'Hand']
        for fi, f in enumerate(FINGERS):
            q = [P[f'{S}Hand{f}{k}'] for k in (1, 2, 3)]
            tip = q[2] + (ex['tips'][fi + (0 if S == 'Left' else 5)] if 'tips' in ex else (q[2] - q[1]) * .8)
            r = .0095 if f == 'Thumb' else (.0070 if f == 'Pinky' else .0082)
            v, t = _capsule(w + (q[0] - w) * .22, q[0], .015, .0115 if f != 'Thumb' else .012, 10, 3); b.add(v, t, 0, j(S + 'Hand'))
            for k, (p0, p1) in enumerate(((q[0], q[1]), (q[1], q[2]), (q[2], tip - normalize(tip - q[2]) * r * .7))):
                v, t = _capsule(p0, p1, r * (1.06 - .06 * k), r * (1 - .08 * k), 10, 3); b.add(v, t, 0, j(f'{S}Hand{f}{k + 1}'))
                v, t = _sphere(p0, r * 1.14, nu=10, nv=7); b.add(v, t, 1, j(f'{S}Hand{f}{k + 1}'))
    # head: USC ICT-FaceKit geometry scaled to this subject's eye distance
    hd = head_mesh(); H = P['Head']; hj = j('Head')
    eyes = ex.get('eyes', np.array([[.032, .088, .07], [-.032, .088, .07]]))
    s = float(np.clip(np.linalg.norm(eyes[0] - eyes[1]) / np.linalg.norm(hd['eye'][0] - hd['eye'][1]), .0085, .0125))
    T = eyes.mean(0) - hd['eye'].mean(0) * s + H
    hv = hd['v'] * s + T; part = hd['part']
    K = np.zeros((len(hv), 4), int); W = np.zeros((len(hv), 4)); K[:, 0] = hj; K[:, 1] = j('Neck')
    chin = H[1] + .012; w = np.clip((hv[:, 1] - (P['Neck'][1] + .03)) / max(chin - P['Neck'][1] - .03, .02), 0, 1)
    w = np.where((part == 0) & (hv[:, 2] < H[2] + .075), w * w * (3 - 2 * w), 1.0); W[:, 0] = w; W[:, 1] = 1 - w
    if 'eyes' in ex:
        for e in (0, 1):
            q = np.isin(part, (1, 2)) & ((hv[:, 0] > 0) == (e == 0)); K[q, 0] = len(NAMES) + e + shift; W[q] = [1, 0, 0, 0]
    # collar between torso and the cut edge of the neck
    rim = hv[hd['rim']]; rc = rim.mean(0); an = np.arctan2(-(rim[:, 2] - rc[2]), rim[:, 0] - rc[0]); o = np.argsort(an); th = np.linspace(-np.pi, np.pi, 28, endpoint=False)
    top = np.stack([np.interp(th, an[o], rim[o, k], period=2 * np.pi) for k in range(3)], 1); base = np.stack([.074 * np.cos(th), np.full(28, neck[1] - .035), .012 - .068 * np.sin(th)], 1)
    grow = lambda q, m: q + (q - q.mean(0)) * [m, 0, m]
    v, t = _loft([base, grow(top * .45 + base * .55, .02), grow(top, .07) - [0, .004, 0], grow(top, .09) + [0, .006, 0], grow(top, .0) + [0, .008, 0], grow(top, -.12) + [0, .002, 0]], (False, False)); b.add(v, t, 1, j('Neck'))
    f0 = b.add(hv, hd['t'], np.array([2, 3, 4, 5, 9, 6, 7, 8, 10])[hd['mat']], (K, W))
    V = np.concatenate(b.v); T_ = np.concatenate(b.t); M = np.concatenate(b.m)
    K = np.concatenate([w[0] for w in b.w]); W = np.concatenate([w[1] for w in b.w])
    # morph targets
    morph = np.zeros((52, len(V), 3), np.float32)
    for k in range(52):
        q = slice(hd['mp'][k], hd['mp'][k + 1]); morph[k, f0 + hd['mi'][q].astype(int)] = hd['md'][q].astype(np.float32) * s
    return dict(v=V, t=T_, mat=M, joints=K, weights=W, morph=morph, normals=normals(V, T_), materials=MATERIALS)
