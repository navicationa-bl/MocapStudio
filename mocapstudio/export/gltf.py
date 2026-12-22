"""GLB (glTF 2.0) writer: skinned mesh, morph targets, baked animation. Metres, Y-up, +Z forward."""
import json
import struct
import numpy as np
from ..engine.rot import mat_to_quat, quat_continuous


def write_glb(path, s, take='Mocap', blendshapes=True):
    bin_, views, acc = bytearray(), [], []

    def put(a, target=None, mm=False):
        a = np.ascontiguousarray(a)
        while len(bin_) % 4:
            bin_.append(0)
        views.append(dict(buffer=0, byteOffset=len(bin_), byteLength=a.nbytes, **({'target': target} if target else {})))
        bin_.extend(a.tobytes())
        ct = {'f4': 5126, 'u4': 5125, 'u2': 5123, 'u1': 5121}[a.dtype.str[1:]]
        ty = 'SCALAR' if a.ndim == 1 else {2: 'VEC2', 3: 'VEC3', 4: 'VEC4', 16: 'MAT4'}[a.shape[1]]
        d = dict(bufferView=len(views) - 1, componentType=ct, count=len(a), type=ty)
        if mm:
            d['min'], d['max'] = np.atleast_1d(a.min(0)).tolist(), np.atleast_1d(a.max(0)).tolist()
        acc.append(d)
        return len(acc) - 1
    f4 = lambda x: np.asarray(x, np.float32)

    def put_sparse(a):
        """Morph displacement stored only where it is not zero."""
        k = np.nonzero(np.abs(a).max(1) > 1e-6)[0]
        if len(k) == 0:
            k = np.array([0])
        put(k.astype(np.uint32)); iv = len(views) - 1; acc.pop(); put(f4(a[k])); vv = len(views) - 1; acc.pop()
        acc.append(dict(componentType=5126, count=len(a), type='VEC3', min=np.minimum(a.min(0), 0).tolist(), max=np.maximum(a.max(0), 0).tolist(),
                        sparse=dict(count=len(k), indices=dict(bufferView=iv, componentType=5125), values=dict(bufferView=vv))))
        return len(acc) - 1
    rp, rq, ap, aq = s.local_quats()
    J, n = len(s.names), len(s.anim_pos)
    nodes = []
    for j in range(J):
        d = dict(name=s.names[j], translation=rp[j].tolist(), rotation=rq[j].tolist())
        k = [c for c in range(J) if s.parent[c] == j]
        if k:
            d['children'] = k
        nodes.append(d)
    roots = [j for j in range(J) if s.parent[j] < 0]
    g = dict(asset=dict(version='2.0', generator='MocapStudio'), scene=0)
    ms = s.mesh
    if ms is not None:
        M = np.repeat(np.eye(4)[None], J, 0); M[:, :3, :3] = s.rest_R; M[:, :3, 3] = s.rest_pos
        ibm = put(f4(np.swapaxes(np.linalg.inv(M), 1, 2).reshape(J, 16)))
        a = dict(POSITION=put(f4(ms['v']), 34962, True), NORMAL=put(f4(ms['normals']), 34962), JOINTS_0=put(ms['joints'].astype(np.uint16), 34962), WEIGHTS_0=put(f4(ms['weights']), 34962))
        tg = [dict(POSITION=put_sparse(ms['morph'][k])) for k in range(52)] if blendshapes else []
        prims = []
        for k in range(len(ms['materials'])):
            t = ms['t'][ms['mat'] == k]
            if len(t):
                pr = dict(attributes=a, indices=put(t.ravel().astype(np.uint32), 34963), material=k)
                if tg:
                    pr['targets'] = tg
                prims.append(pr)
        mesh = dict(name='Manken', primitives=prims)
        if tg:
            mesh['weights'] = [0.0] * 52; mesh['extras'] = dict(targetNames=s.face_names)
        g['meshes'] = [mesh]
        g['materials'] = [dict(name=nm, doubleSided=True, pbrMetallicRoughness=dict(baseColorFactor=list(c) + [1.0], metallicFactor=0.0, roughnessFactor=0.7)) for nm, c in ms['materials']]
        g['skins'] = [dict(name='Iskelet', joints=list(range(J)), inverseBindMatrices=ibm, skeleton=roots[0])]
        nodes.append(dict(name='Manken', mesh=0, skin=0)); roots.append(J)
    tm = put(f4(np.arange(n) / s.fps), mm=True)
    smp, chn = [], []

    def ch(node, pth, out):
        smp.append(dict(input=tm, output=out, interpolation='LINEAR')); chn.append(dict(sampler=len(smp) - 1, target=dict(node=node, path=pth)))
    for j in range(J):
        if s.is_end[j]:
            continue
        if s.parent[j] < 0 or np.ptp(ap[:, j], axis=0).max() > 1e-5:
            ch(j, 'translation', put(f4(ap[:, j])))
        ch(j, 'rotation', put(f4(aq[:, j])))
    if ms is not None and blendshapes:
        ch(J, 'weights', put(f4(s.face).ravel()))
    g.update(nodes=nodes, scenes=[dict(nodes=roots)], animations=[dict(name=take, samplers=smp, channels=chn)], accessors=acc, bufferViews=views)
    while len(bin_) % 4:
        bin_.append(0)
    g['buffers'] = [dict(byteLength=len(bin_))]
    js = json.dumps(g, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
    with open(path, 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bin_)))
        f.write(struct.pack('<II', len(js), 0x4E4F534A) + js); f.write(struct.pack('<II', len(bin_), 0x004E4942) + bytes(bin_))
