"""Export skeleton (Mixamo / Unity-Humanoid topology) and its relation to the MHR body model.

Rig space: +X = subject's left, +Y = up, +Z = subject's front, metres. The rest pose is a T-pose in which every joint
frame is the identity, so an animated *global* rotation G[j] directly rotates rest-pose vectors into the world.
"""
import numpy as np
from .rot import frame_from, normalize
from .mhr import J as MJ

FINGERS = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']
_B = [('Hips', None, 'root'), ('Spine', 'Hips', 'c_spine1'), ('Spine1', 'Spine', 'c_spine2'), ('Spine2', 'Spine1', 'c_spine3'),
      ('Neck', 'Spine2', 'c_neck'), ('Head', 'Neck', 'c_head')]
for S, s in (('Left', 'l'), ('Right', 'r')):
    _B += [(S + 'Shoulder', 'Spine2', s + '_clavicle'), (S + 'Arm', S + 'Shoulder', s + '_uparm'), (S + 'ForeArm', S + 'Arm', s + '_lowarm'),
           (S + 'Hand', S + 'ForeArm', s + '_wrist')]
for S, s in (('Left', 'l'), ('Right', 'r')):
    _B += [(S + 'UpLeg', 'Hips', s + '_upleg'), (S + 'Leg', S + 'UpLeg', s + '_lowleg'), (S + 'Foot', S + 'Leg', s + '_foot'),
           (S + 'ToeBase', S + 'Foot', s + '_ball')]
NBODY = len(_B)
for S, s in (('Left', 'l'), ('Right', 'r')):
    for f in FINGERS:
        for k in (1, 2, 3):
            _B.append((f'{S}Hand{f}{k}', S + 'Hand' if k == 1 else f'{S}Hand{f}{k - 1}', f'{s}_{f.lower()}{k}'))
NAMES = [b[0] for b in _B]
I = {n: i for i, n in enumerate(NAMES)}
PARENTS = np.array([-1 if b[1] is None else I[b[1]] for b in _B])
MHR_OF = np.array([MJ[b[2]] for b in _B])
# joints whose orientation is better read from another MHR joint
_ORI = {'LeftFoot': 'l_transversetarsal', 'RightFoot': 'r_transversetarsal'}
ORI_OF = np.array([MJ[_ORI.get(n, b[2])] for n, b in zip(NAMES, _B)])
HAND_JOINTS = {0: [I['LeftHand']] + [i for i, n in enumerate(NAMES) if n.startswith('LeftHand') and n != 'LeftHand'],
               1: [I['RightHand']] + [i for i, n in enumerate(NAMES) if n.startswith('RightHand') and n != 'RightHand']}
FLIP = np.diag([1.0, -1.0, -1.0])              # camera axes (x right, y down, z forward) <-> rig axes

# MHR-70 keypoint indices of the 21 hand points in MediaPipe / COCO-WholeBody order
HAND70 = {0: [62, 45, 44, 43, 42, 49, 48, 47, 46, 53, 52, 51, 50, 57, 56, 55, 54, 61, 60, 59, 58],
          1: [41, 24, 23, 22, 21, 28, 27, 26, 25, 32, 31, 30, 29, 36, 35, 34, 33, 40, 39, 38, 37]}
# (COCO-WholeBody index, MHR-70 index, bone, base weight)
BODY2D = [(0, 0, 'Head', .7), (1, 1, 'Head', .7), (2, 2, 'Head', .7), (3, 3, 'Head', .5), (4, 4, 'Head', .5),
          (5, 5, 'LeftArm', .8), (6, 6, 'RightArm', .8), (7, 7, 'LeftForeArm', 1), (8, 8, 'RightForeArm', 1),
          (9, 62, 'LeftHand', 1), (10, 41, 'RightHand', 1), (11, 9, 'LeftUpLeg', .35), (12, 10, 'RightUpLeg', .35),
          (13, 11, 'LeftLeg', 1), (14, 12, 'RightLeg', 1), (15, 13, 'LeftFoot', 1), (16, 14, 'RightFoot', 1),
          (17, 15, 'LeftToeBase', .8), (18, 16, 'LeftToeBase', .6), (19, 17, 'LeftFoot', .8),
          (20, 18, 'RightToeBase', .8), (21, 19, 'RightToeBase', .6), (22, 20, 'RightFoot', .8),
          (96, 49, 'LeftHand', .5), (100, 53, 'LeftHand', .5), (108, 61, 'LeftHand', .5),
          (117, 28, 'RightHand', .5), (121, 32, 'RightHand', .5), (129, 40, 'RightHand', .5)]
SOLE = {'L': [('LeftFoot', 17), ('LeftToeBase', 15), ('LeftToeBase', 16)], 'R': [('RightFoot', 20), ('RightToeBase', 18), ('RightToeBase', 19)]}


class Rig:
    """Subject-specific skeleton: T-pose offsets, keypoint markers and the MHR -> rig rotation alignment."""

    def __init__(self, mhr, scale, shape):
        o = mhr.forward(np.zeros((1, 3)), np.zeros((1, 133)), None, scale[None], shape[None])
        flip = np.diag(FLIP)
        rj = o['joints'][0] * flip
        rk = o['kp3d'][0] * flip
        self.R0 = o['rots'][0]
        pos = rj[MHR_OF]
        n = len(NAMES)
        X, Y, Z = np.eye(3)
        A = np.repeat(np.eye(3)[None], n, 0)
        for S, sg in (('Left', 1.0), ('Right', -1.0)):
            p = lambda b: pos[I[S + b]]
            ua, fa = p('ForeArm') - p('Arm'), p('Hand') - p('ForeArm')
            hinge = np.cross(ua, fa)
            for b, d in (('Arm', ua), ('ForeArm', fa)):
                A[I[S + b]] = frame_from(sg * X, np.cross(sg * X, Z)) @ frame_from(d, hinge).T
            m = p('HandMiddle1') - p('Hand')
            palm = np.cross(p('HandPinky1') - p('Hand'), p('HandIndex1') - p('Hand')) * sg      # out of the palm
            Ah = frame_from(sg * X, -Y) @ frame_from(m, palm).T
            A[I[S + 'Hand']] = Ah
            tips = HAND70[0 if sg > 0 else 1]
            for fi, f in enumerate(FINGERS):
                tip = rk[tips[4 + 4 * fi]]
                for k in (1, 2, 3):
                    j = I[f'{S}Hand{f}{k}']
                    if f == 'Thumb':
                        A[j] = Ah
                        continue
                    d = (pos[I[f'{S}Hand{f}{k + 1}']] if k < 3 else tip) - pos[j]
                    A[j] = frame_from(sg * X, -Y) @ frame_from(d, palm).T
            for b, c in (('UpLeg', 'Leg'), ('Leg', 'Foot')):
                A[I[S + b]] = frame_from(-Y, Z) @ frame_from(p(c) - p(b), Z).T
        self.A = A
        self.parents = PARENTS
        self.offsets = np.zeros((n, 3))
        for j in range(n):
            if PARENTS[j] >= 0:
                self.offsets[j] = A[PARENTS[j]] @ (pos[j] - pos[PARENTS[j]])
        self.offsets[0] = 0
        self.tips = {}
        for h, S in ((0, 'Left'), (1, 'Right')):
            for fi, f in enumerate(FINGERS):
                b = I[f'{S}Hand{f}3']
                self.tips[b] = A[b] @ (rk[HAND70[h][4 + 4 * fi]] - pos[b])
        self.toe_tip = {}
        for S, a in (('Left', 15), ('Right', 18)):
            b = I[S + 'ToeBase']
            self.toe_tip[b] = A[b] @ (rk[a] - pos[b])
        self.mark = {}
        for c, k, b, _ in BODY2D:
            self.mark[(b, k)] = A[I[b]] @ (rk[k] - pos[I[b]])
        for side in SOLE.values():
            for b, k in side:
                self.mark[(b, k)] = A[I[b]] @ (rk[k] - pos[I[b]])
        head = I['Head']
        self.eyes = np.stack([rj[MJ['l_eye']], rj[MJ['r_eye']]]) - pos[head]
        self.head_top = rj[MJ['c_head_null']] - pos[head]
        self.rest_pos = self.fk(np.repeat(np.eye(3)[None, None], n, 1), np.zeros((1, 3)))[0]
        foot = min((self.rest_pos[I[b]] + self.mark[(b, k)])[1] for side in SOLE.values() for b, k in side)
        self.hip_height = -foot

    def fk(self, G, root):
        """G (N,J,3,3) global rotations, root (N,3) hips position -> joint positions (N,J,3)."""
        P = np.empty(G.shape[:2] + (3,))
        P[:, 0] = root
        for j in range(1, len(self.parents)):
            p = self.parents[j]
            P[:, j] = P[:, p] + G[:, p] @ self.offsets[j]
        return P

    def from_mhr(self, rots):
        """MHR global rotations (N,127,3,3) -> rig global rotations in camera-aligned rig axes."""
        D = rots[:, ORI_OF] @ np.swapaxes(self.R0[ORI_OF], -1, -2)[None]
        return D @ np.swapaxes(self.A, -1, -2)[None]


def local_from_global(G, parents=PARENTS):
    L = G.copy()
    for j in range(len(parents)):
        if parents[j] >= 0:
            L[:, j] = np.swapaxes(G[:, parents[j]], -1, -2) @ G[:, j]
    return L


def global_from_local(L, parents=PARENTS):
    G = L.copy()
    for j in range(len(parents)):
        if parents[j] >= 0:
            G[:, j] = G[:, parents[j]] @ L[:, j]
    return G


def rig_extra(rig):
    """Rest offsets of the points that are not joints (finger tips, toes, eyes, head top)."""
    return dict(tips=np.array([rig.tips[I[f'{S}Hand{f}3']] for S in ('Left', 'Right') for f in FINGERS]),
                toe_l=rig.toe_tip[I['LeftToeBase']], toe_r=rig.toe_tip[I['RightToeBase']], eyes=rig.eyes, head_top=rig.head_top)
