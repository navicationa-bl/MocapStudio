"""Run inside Blender's Python: retargets a MocapStudio file to other characters and compares limb directions in world space.
usage: python blender_eklenti.py source.glb target1.glb target2.fbx ..."""
import importlib.util
import math
import os
import sys
import bpy

here = os.path.dirname(os.path.abspath(__file__)); sp = importlib.util.spec_from_file_location("addon", os.path.join(here, "..", "eklentiler", "blender", "mocapstudio_aktar.py")); A = importlib.util.module_from_spec(sp); sp.loader.exec_module(A)


def imp(f):
    old = set(bpy.data.objects); (bpy.ops.import_scene.gltf if f.endswith(("glb", "gltf")) else bpy.ops.import_scene.fbx)(filepath=f); new = [o for o in bpy.data.objects if o not in old]
    return next(o for o in new if o.type == "ARMATURE"), new


bad = 0
for t in sys.argv[2:]:
    bpy.ops.wm.read_factory_settings(use_empty=True); A.register()
    src, _ = imp(sys.argv[1]); src.name = "kaynak"; dst, dn = imp(t)
    if dst.animation_data:
        dst.animation_data_clear()
    p = bpy.context.scene.mocapstudio; p.source, p.target = src, dst; a = src.animation_data.action.frame_range; print("==", os.path.basename(t), "kare", a[:]); m = A.guess(dst); miss = [k for k in A.ALL if k not in m]
    r = bpy.ops.mocapstudio.apply(); sm = A.guess(src); err = {}
    turn = lambda o, q: (A._head(o, q["LeftUpLeg"]) - A._head(o, q["RightUpLeg"])).normalized()
    T = turn(src, sm).rotation_difference(turn(dst, m)).to_matrix()
    for f in (int(a[0]), int((a[0] + a[1]) / 2), int(a[1])):
        bpy.context.scene.frame_set(f)
        w = lambda o, q, k: o.matrix_world @ o.pose.bones[q[k]].head
        for k, c in A.CHILD.items():
            if any(x in k for x in ("Spine", "Hips", "Neck", "Shoulder", "Foot")) or k not in m or c not in m:
                continue
            u, v = T @ (w(src, sm, c) - w(src, sm, k)), w(dst, m, c) - w(dst, m, k)
            err[k] = max(err.get(k, 0), math.degrees(u.angle(v)))
    e = max(err.values()); worst = max(err, key=err.get); mv = sum(1 for o in dn if o.type == "MESH" and o.data.shape_keys and o.data.shape_keys.animation_data and o.data.shape_keys.animation_data.action)
    print("   sonuç", r, "eşlenen", len(m), "eksik", miss, "| en büyük yön farkı %.2f° (%s)" % (e, worst), "| yüz eğrisi olan mesh", mv); bad += e > 1.0 or "FINISHED" not in r
    A.unregister()
print("BAŞARILI" if not bad else "HATALI", bad); sys.exit(bool(bad))
