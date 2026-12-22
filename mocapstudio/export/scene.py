"""Neutral scene description shared by all exporters: joints with rest frames, sampled animation, skinned dummy mesh."""
import numpy as np
from ..engine.rot import frame_from, axis_mat, mat_to_quat, quat_continuous
from ..engine.skeleton import NAMES, PARENTS, I, FINGERS
from ..engine.facehand import ARKIT

UE = {'Hips': 'pelvis', 'Spine': 'spine_01', 'Spine1': 'spine_02', 'Spine2': 'spine_03', 'Neck': 'neck_01', 'Head': 'head',
      'LeftEye': 'eye_l', 'RightEye': 'eye_r'}
for _S, _s in (('Left', 'l'), ('Right', 'r')):
    UE.update({_S + 'Shoulder': 'clavicle_' + _s, _S + 'Arm': 'upperarm_' + _s, _S + 'ForeArm': 'lowerarm_' + _s, _S + 'Hand': 'hand_' + _s,
               _S + 'UpLeg': 'thigh_' + _s, _S + 'Leg': 'calf_' + _s, _S + 'Foot': 'foot_' + _s, _S + 'ToeBase': 'ball_' + _s})
    for _f in FINGERS:
        for _k in (1, 2, 3):
            UE[f'{_S}Hand{_f}{_k}'] = f'{_f.lower()}_0{_k}_{_s}'

PRESETS = {
    'unity': dict(prefix='', names=None, axis='y', ends=True, root=False),
    'mixamo': dict(prefix='mixamorig:', names=None, axis='y', ends=True, root=False),
    'blender': dict(prefix='', names=None, axis='y', ends=True, root=False),
    'unreal': dict(prefix='', names=UE, axis='x', ends=False, root=True),
}


class Scene:
    """names, parent, rest_pos (J,3), rest_R (J,3,3) global; anim_R (N,J,3,3) global, anim_pos (N,J,3); mesh; face."""

    def __init__(self, motion, preset='unity', mesh=True, in_place=False):
        ps = PRESETS[preset]
        self.preset, self.fps = preset, motion.fps
        n = len(motion)
        ex = motion.extra
        names, par = list(NAMES), list(PARENTS)
        off = [o for o in motion.offsets]
        G = [motion.G[:, j] for j in range(len(names))]
        head = I['Head']
        if 'eyes' in ex:
            for k, e in enumerate(('LeftEye', 'RightEye')):
                y, p = motion.gaze[:, k, 0], motion.gaze[:, k, 1]
                names.append(e); par.append(head); off.append(ex['eyes'][k]); G.append(motion.G[:, head] @ axis_mat(1, y) @ axis_mat(0, -p))
        if ps['ends']:
            ends = []
            if 'head_top' in ex:
                ends.append(('HeadTop_End', head, ex['head_top']))
            for b, key, suffix in ((I['LeftToeBase'], 'toe_l', 'LeftToe_End'), (I['RightToeBase'], 'toe_r', 'RightToe_End')):
                if key in ex:
                    ends.append((suffix, b, ex[key]))
            if 'tips' in ex:
                q = 0
                for S in ('Left', 'Right'):
                    for f in FINGERS:
                        ends.append((f'{S}Hand{f}4', I[f'{S}Hand{f}3'], ex['tips'][q])); q += 1
            for nm, p, o in ends:
                names.append(nm); par.append(p); off.append(o); G.append(motion.G[:, p])
        off, par = np.array(off, float), np.array(par)
        G = np.stack(G, 1)
        root = motion.root.copy()
        J = len(names)
        rest = np.zeros((J, 3))
        hip_y = float(motion.meta.get('hip_height', 0.95))
        rest[0] = [0, hip_y, 0]
        for j in range(1, J):
            rest[j] = rest[par[j]] + off[j]
        if in_place:
            root[:, [0, 2]] -= root[:, [0, 2]] - root[:1, [0, 2]]
        P = np.empty((n, J, 3)); P[:, 0] = root
        for j in range(1, J):
            P[:, j] = P[:, par[j]] + G[:, par[j]] @ off[j]
        # bone-aligned rest frames
        O = np.repeat(np.eye(3)[None], J, 0)
        kids = [[c for c in range(J) if par[c] == j] for j in range(J)]
        prefer = {'Hips': 'Spine', 'Spine2': 'Neck', 'Head': 'HeadTop_End', 'LeftHand': 'LeftHandMiddle1', 'RightHand': 'RightHandMiddle1'}
        d = np.zeros((J, 3))
        for j in range(J):
            nm = names[j]
            if nm in ('LeftEye', 'RightEye'):
                d[j] = [0, 0, 1]
                continue
            c = names.index(prefer[nm]) if prefer.get(nm) in names else (kids[j][0] if kids[j] else None)
            if nm == 'Head':
                d[j] = [0, 1, 0]
            elif c is not None and np.linalg.norm(off[c]) > 1e-5:
                d[j] = off[c]
            elif nm.endswith('3') and 'tips' in ex:
                k = [f'{S}Hand{f}3' for S in ('Left', 'Right') for f in FINGERS].index(nm); d[j] = ex['tips'][k]
            elif nm.endswith('ToeBase'):
                d[j] = [0, 0, 1]
            else:
                d[j] = d[par[j]] if par[j] >= 0 else [0, 1, 0]
        for j in range(J):
            v = d[j] / np.linalg.norm(d[j])
            sec = np.array([0, 0, 1.0]) if abs(v[2]) < 0.8 else np.array([0, 1.0, 0])
            if ps['axis'] == 'y':
                O[j] = frame_from(v, sec, 1, 2)
            else:                                                    # Unreal: +X along the bone (left), -X (right)
                sg = -1.0 if names[j].startswith('Right') else 1.0
                O[j] = frame_from(v * sg, sec * sg, 0, 1)
        R = G @ O[None]
        self.is_end = [nm.endswith('_End') or (nm[-1:] == '4' and 'Hand' in nm) for nm in names]
        if ps['names']:
            names = [ps['names'].get(nm, nm) for nm in names]
        names = [ps['prefix'] + nm for nm in names]
        if ps['root']:                                               # Unreal root-motion bone at the origin
            names = ['root'] + names; par = np.concatenate([[-1], par + 1])
            Rz = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])      # local Z up: identity once Unreal converts to Z-up
            rest = np.concatenate([np.zeros((1, 3)), rest]); O = np.concatenate([Rz[None], O])
            zero = np.zeros((n, 1, 3)); eye = np.broadcast_to(Rz, (n, 1, 3, 3))
            P = np.concatenate([zero, P], 1); R = np.concatenate([eye, R], 1); self.is_end = [False] + self.is_end
        self.names, self.parent, self.rest_pos, self.rest_R = names, par, rest, O
        self.anim_pos, self.anim_R = P, R
        self.face, self.face_names = motion.face, list(ARKIT)
        self.mesh = None
        if mesh:
            from .mannequin import build
            shift = 1 if ps['root'] else 0
            self.mesh = build(motion, rest[shift:], shift)

    def local(self):
        """Local rest (pos,R) and animated (pos (N,J,3), R (N,J,3,3))."""
        J = len(self.names)
        rp, rR = self.rest_pos.copy(), self.rest_R.copy()
        ap, aR = self.anim_pos.copy(), self.anim_R.copy()
        for j in range(J):
            p = self.parent[j]
            if p >= 0:
                rp[j] = self.rest_R[p].T @ (self.rest_pos[j] - self.rest_pos[p]); rR[j] = self.rest_R[p].T @ self.rest_R[j]
                T = np.swapaxes(self.anim_R[:, p], -1, -2)
                ap[:, j] = np.einsum('nij,nj->ni', T, self.anim_pos[:, j] - self.anim_pos[:, p]); aR[:, j] = T @ self.anim_R[:, j]
        return rp, rR, ap, aR

    def local_quats(self):
        rp, rR, ap, aR = self.local()
        return rp, mat_to_quat(rR), ap, quat_continuous(mat_to_quat(aR))
