import os, sys, subprocess, tempfile, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from demo_motion import make
from mocapstudio.export.scene import Scene, PRESETS
from mocapstudio.export.fbx import write_fbx
from mocapstudio.export.gltf import write_glb
from mocapstudio.export.bvh import write_bvh
from mocapstudio.export.facecsv import write_face_csv

BLENDER_PY = os.environ.get('MOCAP_BLENDER_PY')          # Python with the bpy module
CHECK = r'''
import bpy, sys, numpy as np, json
f, ref = sys.argv[1], np.load(sys.argv[2])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.render.fps = int(ref['fps'])
if f.endswith('.fbx'): bpy.ops.import_scene.fbx(filepath=f)
elif f.endswith('.glb'): bpy.ops.import_scene.gltf(filepath=f)
else: bpy.ops.import_anim.bvh(filepath=f, global_scale=.01, axis_forward='-Z', axis_up='Y')
arm = [o for o in bpy.data.objects if o.type == 'ARMATURE'][0]
names = [str(x) for x in ref['names']]; P = ref['pos']; face = ref['face']; fn = [str(x) for x in ref['face_names']]
act = arm.animation_data.action; f0 = act.frame_range[0]
mesh = [o for o in bpy.data.objects if o.type == 'MESH' and o.data.shape_keys]
err, miss, ferr, verr = 0, [], 0, 0
C = np.array([[1,0,0],[0,0,-1],[0,1,0]])                   # Y-up -> Blender Z-up
for i in range(0, len(P), 7):
    x = f0 + i; bpy.context.scene.frame_set(int(np.floor(x + 1e-6)), subframe=max(0, min(.9999, x - np.floor(x + 1e-6))))
    for j, n in enumerate(names):
        n = n.replace(':', '_') if f.endswith('.bvh') else n
        b = arm.pose.bones.get(n)
        if b is None:
            if i == 0: miss.append(n)
            continue
        err = max(err, np.abs(np.array(arm.matrix_world @ b.head) - C @ P[i, j]).max())
    if mesh:
        kb = mesh[0].data.shape_keys.key_blocks
        for k, n in enumerate(fn): ferr = max(ferr, abs(kb[n].value - face[i, k]))
        dg = bpy.context.evaluated_depsgraph_get(); ev = mesh[0].evaluated_get(dg); m = ev.to_mesh()
        co = np.array([ev.matrix_world @ v.co for v in m.vertices]); lo, hi = ref['lo'][i], ref['hi'][i]
        verr = max(verr, np.abs(np.sort((co @ C).min(0)) - np.sort(lo)).max(), np.abs(np.sort((co @ C).max(0)) - np.sort(hi)).max())
print('RESULT', json.dumps(dict(err=float(err), miss=miss, ferr=float(ferr), verr=float(verr), nb=len(arm.data.bones), keys=len(mesh[0].data.shape_keys.key_blocks) if mesh else 0, frames=float(act.frame_range[1] - act.frame_range[0]))))
'''


def skinned_bounds(s, idx):
    m = s.mesh; lo, hi = np.zeros((len(s.anim_pos), 3)), np.zeros((len(s.anim_pos), 3))
    for i in idx:
        v = m['v'] + np.einsum('k,kvi->vi', s.face[i], m['morph'])
        R = s.anim_R[i] @ np.swapaxes(s.rest_R, -1, -2)
        out = 0
        for k in range(4):
            j = m['joints'][:, k]
            out = out + m['weights'][:, k, None] * (np.einsum('vij,vj->vi', R[j], v - s.rest_pos[j]) + s.anim_pos[i, j])
        lo[i], hi[i] = out.min(0), out.max(0)
    return lo, hi


def run(presets=('unity', 'mixamo', 'unreal'), exts=('fbx', 'glb', 'bvh')):
    mo = make()
    with tempfile.TemporaryDirectory() as d:
        chk = os.path.join(d, 'chk.py'); open(chk, 'w').write(CHECK)
        jobs = []
        for ps in presets:
            s = Scene(mo, ps)
            lo, hi = skinned_bounds(s, range(0, len(mo), 7))
            ref = os.path.join(d, ps + '.npz')
            np.savez(ref, names=s.names, pos=s.anim_pos, face=s.face, face_names=s.face_names, fps=s.fps, lo=lo, hi=hi)
            for e in exts:
                p = os.path.join(d, f'{ps}.{e}')
                dict(fbx=write_fbx, glb=write_glb, bvh=write_bvh)[e](p, s)
                print(ps, e, os.path.getsize(p) // 1024, 'KB')
                if BLENDER_PY:
                    jobs.append((ps, e, subprocess.Popen([BLENDER_PY, chk, p, ref], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))
        write_face_csv(os.path.join(d, 'f.csv'), mo)
        for ps, e, j in jobs:
            out = j.communicate()[0]
            line = [l for l in out.splitlines() if l.startswith('RESULT')]
            assert line, out[-2500:]
            r = json.loads(line[0][7:]); print(ps, e, r)
            ends = [m for m in r['miss'] if not (m.endswith('_End') or m[-1] == '4' or (e == 'bvh' and m == 'root'))]
            assert not ends, ends
            assert r['err'] < 2e-3, (ps, e, r['err'])
            if e != 'bvh':
                assert r['keys'] == 53 and r['ferr'] < 2e-3 and r['verr'] < 3e-3, r


def test_exports_roundtrip_in_blender():
    if not BLENDER_PY:
        import pytest
        pytest.skip('MOCAP_BLENDER_PY (bpy kurulu bir Python) verilmedi; dosyalar Blender ile karşılaştırılmadı')
    run()


if __name__ == '__main__':
    run()
    print('ok' if BLENDER_PY else 'UYARI: MOCAP_BLENDER_PY verilmedi, yalnızca yazma denendi')
