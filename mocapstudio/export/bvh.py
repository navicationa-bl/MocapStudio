"""BVH (T-pose, centimetres, ZXY)."""
import numpy as np
from ..engine.rot import mat_to_euler


def write_bvh(path, scene):
    s = scene
    # BVH has no rest rotations: use the identity-rest global rotations
    G = s.anim_R @ np.swapaxes(s.rest_R, -1, -2)[None]
    J = len(s.names)
    top = 1 if s.names[0] == 'root' else 0                           # a static Unreal root has no meaning in BVH; start at the pelvis
    kids = [[c for c in range(J) if s.parent[c] == j] for j in range(J)]
    order, out = [], ['HIERARCHY']

    def rec(j, d):
        ind = '\t' * d
        off = (s.rest_pos[j] - (s.rest_pos[s.parent[j]] if j != top else 0)) * 100
        if s.is_end[j]:
            out.extend([ind + 'End Site', ind + '{', ind + '\tOFFSET %.5f %.5f %.5f' % tuple(off), ind + '}'])
            return
        out.append(ind + ('ROOT ' if d == 0 else 'JOINT ') + s.names[j].replace(':', '_'))
        out.append(ind + '{'); out.append(ind + '\tOFFSET %.5f %.5f %.5f' % tuple(off))
        out.append(ind + ('\tCHANNELS 6 Xposition Yposition Zposition' if d == 0 else '\tCHANNELS 3') + ' Zrotation Xrotation Yrotation')
        order.append(j)
        if kids[j]:
            for c in kids[j]:
                rec(c, d + 1)
        else:
            out.extend([ind + '\tEnd Site', ind + '\t{', ind + '\t\tOFFSET 0 1 0', ind + '\t}'])
        out.append(ind + '}')
    rec(top, 0)
    n = len(G)
    cols = []
    for j in order:
        p = s.parent[j]
        L = G[:, j] if j == top else np.swapaxes(G[:, p], -1, -2) @ G[:, j]
        e = np.unwrap(mat_to_euler('ZXY', L), axis=0)
        if j == top:
            cols.append(s.anim_pos[:, j] * 100)
        cols.append(np.degrees(e))
    M = np.concatenate(cols, 1)
    out += ['MOTION', f'Frames: {n}', 'Frame Time: %.8f' % (1 / s.fps)]
    with open(path, 'w', newline='\n') as f:
        f.write('\n'.join(out) + '\n')
        np.savetxt(f, M, fmt='%.5f')
