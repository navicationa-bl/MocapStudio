# MocapStudio – Blender eklentisi (Blender 3.6 ve üzeri)
# Yakalanan hareketi ve yüz ifadelerini kendi karakterinize tek tıkla aktarır.
bl_info = {"name": "MocapStudio Aktarıcı", "author": "MocapStudio", "version": (1, 0, 0), "blender": (3, 6, 0), "location": "3B Görünüm > Yan panel (N) > MocapStudio",
           "description": "MocapStudio hareketini ve yüz ifadelerini kendi karakterinize aktarır", "category": "Animation"}
import re
import bpy
from mathutils import Matrix, Quaternion, Vector

FING = ("Thumb", "Index", "Middle", "Ring", "Pinky")
CORE = ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "RightShoulder", "RightArm", "RightForeArm", "RightHand",
        "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase", "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase", "LeftEye", "RightEye")
ALL = CORE + tuple(f"{s}Hand{f}{k}" for s in ("Left", "Right") for f in FING for k in (1, 2, 3))
PARENT = {"Spine": "Hips", "Spine1": "Spine", "Spine2": "Spine1", "Neck": "Spine2", "Head": "Neck", "LeftEye": "Head", "RightEye": "Head"}
for _s in ("Left", "Right"):
    PARENT.update({_s + "Shoulder": "Spine2", _s + "Arm": _s + "Shoulder", _s + "ForeArm": _s + "Arm", _s + "Hand": _s + "ForeArm", _s + "UpLeg": "Hips", _s + "Leg": _s + "UpLeg", _s + "Foot": _s + "Leg", _s + "ToeBase": _s + "Foot"})
    for _f in FING:
        PARENT.update({f"{_s}Hand{_f}1": _s + "Hand", f"{_s}Hand{_f}2": f"{_s}Hand{_f}1", f"{_s}Hand{_f}3": f"{_s}Hand{_f}2"})
# rest direction of each bone is measured towards this child
CHILD = {"Hips": "Spine", "Spine": "Spine1", "Spine1": "Spine2", "Spine2": "Neck", "Neck": "Head"}
for _s in ("Left", "Right"):
    CHILD.update({_s + "Shoulder": _s + "Arm", _s + "Arm": _s + "ForeArm", _s + "ForeArm": _s + "Hand", _s + "Hand": _s + "HandMiddle1", _s + "UpLeg": _s + "Leg", _s + "Leg": _s + "Foot", _s + "Foot": _s + "ToeBase"})
    for _f in FING:
        CHILD.update({f"{_s}Hand{_f}1": f"{_s}Hand{_f}2", f"{_s}Hand{_f}2": f"{_s}Hand{_f}3"})


def _rules():
    side = {"Left": r"(?:left|(?:^|[ ._\-])l(?=$|[ ._\-])|_l$|\.l$)", "Right": r"(?:right|(?:^|[ ._\-])r(?=$|[ ._\-])|_r$|\.r$)"}
    body = {"Shoulder": r"(clavicle|shoulder|collar)", "Arm": r"(upper_?arm|uparm|arm_?upper|(?<!fore)(?<!lower)arm)", "ForeArm": r"(fore_?arm|lower_?arm|elbow)", "Hand": r"(hand|wrist)",
            "UpLeg": r"(up_?leg|thigh|upper_?leg)", "Leg": r"(calf|shin|lower_?leg|knee|(?<!up)(?<!upper_)leg)", "Foot": r"(foot|ankle)", "ToeBase": r"(toe|ball)", "Eye": r"eye"}
    return side, body


SIDE, BODY = _rules()
SKIP = re.compile(r"(twist|roll|ik|pole|ctrl|control|helper|end$|_end|nub|target|corrective|metacarpal|lid|brow|lash|mch|org-|vis_)", re.I)


def guess(arm):
    """Maps MocapStudio bone names to the bones of any humanoid armature (Mixamo, Unreal, Rigify, VRM, CC, Daz...)."""
    names = [b.name for b in arm.data.bones]; out = {}
    clean = {n: re.sub(r"^(mixamorig\d*:|DEF-|def_|bip0*1[ _]|cc_base_|j_bip_[clr]_|genesis\d*\w*:)", "", n, flags=re.I) for n in names}
    low = {re.sub(r"[ ._\-]", "", c).lower(): n for n, c in clean.items()}
    for w in ALL:                                                       # exact Mixamo style names
        if w.lower() in low:
            out[w] = low[w.lower()]
    for fix, w in (("pelvis", "Hips"), ("hip", "Hips"), ("hips", "Hips"), ("spine01", "Spine"), ("spine02", "Spine1"), ("spine03", "Spine2"), ("neck01", "Neck"), ("neck", "Neck"), ("head", "Head"), ("chest", "Spine1"), ("upperchest", "Spine2")):
        if w not in out and fix in low:
            out[w] = low[fix]
    vrm = {"J_Bip_L_": "Left", "J_Bip_R_": "Right"}
    for n in names:
        if SKIP.search(n):
            continue
        c = clean[n]; l = c.lower(); s = next((k for k, r in SIDE.items() if re.search(r, l)), None)
        for p, k in vrm.items():
            s = k if n.startswith(p) else s
        if s is None:
            continue
        f = next((f for f in FING if f.lower() in l or (f == "Pinky" and "little" in l)), None)
        if f:
            m = re.findall(r"\d+", l); k = int(m[0]) if m else {"proximal": 1, "intermediate": 2, "distal": 3}.get(next((q for q in ("proximal", "intermediate", "distal") if q in l), ""), 0)
            if k in (1, 2, 3):
                out.setdefault(f"{s}Hand{f}{k}", n)
            continue
        for key in ("ForeArm", "UpLeg", "ToeBase", "Shoulder", "Hand", "Foot", "Eye", "Arm", "Leg"):
            if re.search(BODY[key], l):
                out.setdefault(s + key, n); break
    if "Spine" not in out:                                              # generic spine chain below the neck
        ch, b = [], arm.data.bones.get(out.get("Neck", out.get("Head", "")))
        while b and b.parent and b.parent.name != out.get("Hips"):
            b = b.parent; ch.append(b.name)
        ch = ch[::-1]
        if len(ch) == 1:
            out["Spine1"] = ch[0]
        elif ch:
            out["Spine"], out["Spine2"] = ch[0], ch[-1]
            if len(ch) > 2:
                out["Spine1"] = ch[len(ch) // 2]
    return out


def _rot(m):
    return m.to_3x3().normalized().to_4x4()


def _head(arm, n):
    return arm.matrix_world @ arm.data.bones[n].head_local


def retarget(src, dst, f0, f1, use_eyes=True):
    """Copies world-space rotation changes; rest poses may differ (T-pose, A-pose) because bones are aligned by direction."""
    sm, dm = guess(src), guess(dst); keys = [k for k in ALL if k in sm and k in dm and (use_eyes or "Eye" not in k)]
    need = [k for k in ("Hips", "LeftArm", "RightArm", "LeftUpLeg", "RightUpLeg") if k not in dm]
    if need:
        raise RuntimeError("Karakterde şu kemikler tanınamadı: " + ", ".join(need))
    SR = {k: _rot(src.matrix_world @ src.data.bones[sm[k]].matrix_local) for k in keys}; DR = {k: _rot(dst.matrix_world @ dst.data.bones[dm[k]].matrix_local) for k in keys}
    align = {}

    def axis(o, m, k):
        c = CHILD.get(k)
        while c and c not in m:
            c = CHILD.get(c)
        if not c:
            return None
        v = _head(o, m[c]) - _head(o, m[k]); return v.normalized() if v.length > 1e-6 else None
    front = lambda o, m: (_head(o, m["LeftUpLeg"]) - _head(o, m["RightUpLeg"])).cross(Vector((0, 0, 1))).normalized()
    turn = front(src, sm).rotation_difference(front(dst, dm)).to_matrix().to_4x4()      # characters may face different ways
    for k in keys:
        a, b = axis(src, sm, k), axis(dst, dm, k)
        if a is None or b is None or "Spine" in k or k in ("Hips", "Neck", "Head", "LeftFoot", "RightFoot") or "Shoulder" in k:
            par = PARENT.get(k); align[k] = align[par] if ("Hand" in k and par in align) or "Toe" in k and False else Matrix.Identity(4)
        else:
            align[k] = b.rotation_difference(turn.to_3x3() @ a).to_matrix().to_4x4()
    leg = lambda o, m: abs((_head(o, m["Hips"]) - (_head(o, m["LeftFoot"]) if "LeftFoot" in m else o.matrix_world.translation)).z)
    ratio = leg(dst, dm) / max(leg(src, sm), 1e-6)
    order = sorted(keys, key=lambda k: len(dst.data.bones[dm[k]].parent_recursive)); sc = bpy.context.scene; dep = bpy.context.evaluated_depsgraph_get()
    dst.animation_data_create(); act = bpy.data.actions.new(src.name + "_" + dst.name); dst.animation_data.action = act
    for k in keys:
        dst.pose.bones[dm[k]].rotation_mode = "QUATERNION"
    h0 = _head(src, sm["Hips"]); d0 = _head(dst, dm["Hips"]); prev = {}; back = sc.frame_current
    for f in range(f0, f1 + 1):
        sc.frame_set(f); W = {}
        for k in order:
            pb = dst.pose.bones[dm[k]]; now = _rot(src.matrix_world @ src.pose.bones[sm[k]].matrix)
            W[pb.name] = turn @ (now @ SR[k].inverted()) @ turn.inverted() @ align[k] @ DR[k]
        for k in order:
            pb = dst.pose.bones[dm[k]]; b = pb.bone; acc = Matrix.Identity(4); p = b.parent; rel = b.matrix_local
            chain = []
            while p and p.name not in W:                                  # untouched bones in between keep their rest pose
                chain.append(p); p = p.parent
            base = W[p.name] @ _rot(p.matrix_local).inverted() @ _rot(rel) if p else _rot(dst.matrix_world) @ _rot(rel)
            q = (base.inverted() @ W[pb.name]).to_quaternion()
            if k in prev and q.dot(prev[k]) < 0:
                q = -q
            prev[k] = q; pb.rotation_quaternion = q; pb.keyframe_insert("rotation_quaternion", frame=f, group=pb.name)
            if k == "Hips":
                t = d0 + turn.to_3x3() @ ((src.matrix_world @ src.pose.bones[sm[k]].head) - h0) * ratio
                pb.location = (dst.matrix_world @ b.matrix_local).inverted() @ t; pb.keyframe_insert("location", frame=f, group=pb.name)
    sc.frame_set(back)
    return len(keys)


def face_key(n):
    return re.sub(r"[ ._\-]", "", n.split(".")[-1]).lower().replace("left", "_l").replace("right", "_r")


def copy_face(src_objs, dst_objs, f0, f1):
    """Copies the 52 ARKit shape key curves to every mesh that has keys of the same name (any spelling: jawOpen, Jaw_Open, eyeBlink_L)."""
    s = next((o for o in src_objs if o.type == "MESH" and o.data.shape_keys and any(face_key(k.name) == "jawopen" for k in o.data.shape_keys.key_blocks)), None)
    if s is None:
        raise RuntimeError("Kaynakta yüz ifadeleri bulunamadı (FBX/GLB'yi 'Manken modelini ekle' açıkken dışa aktarın).")
    norm = lambda n: re.sub(r"_l$|l$(?<=[a-z]l)", "_l", re.sub(r"_r$", "_r", face_key(n)))
    kb = {face_key(k.name): k for k in s.data.shape_keys.key_blocks}; pairs = []
    for o in dst_objs:
        if o.type == "MESH" and o.data.shape_keys and o is not s:
            for k in o.data.shape_keys.key_blocks:
                n = face_key(k.name); n = n if n in kb else re.sub(r"([a-z])([lr])$", r"\1_\2", n)
                if n in kb:
                    pairs.append((kb[n], k))
    if not pairs:
        raise RuntimeError("Karakterde ARKit adlı yüz şekli (jawOpen, eyeBlinkLeft ...) bulunamadı.")
    sc = bpy.context.scene; back = sc.frame_current
    for f in range(f0, f1 + 1):
        sc.frame_set(f)
        for a, b in pairs:
            b.value = a.value; b.keyframe_insert("value", frame=f)
    sc.frame_set(back)
    return len(pairs)


class MOCAPSTUDIO_OT_apply(bpy.types.Operator):
    bl_idname = "mocapstudio.apply"; bl_label = "Hareketi aktar"; bl_options = {"REGISTER", "UNDO"}
    bl_description = "Kaynak iskeletin hareketini ve yüz ifadelerini hedef karaktere aktarır"

    def execute(self, c):
        p = c.scene.mocapstudio
        if not p.source or not p.target or p.source == p.target:
            self.report({"ERROR"}, "Kaynak ve hedef iskeleti seçin."); return {"CANCELLED"}
        act = p.source.animation_data and p.source.animation_data.action
        if not act:
            self.report({"ERROR"}, "Kaynak iskelette animasyon yok."); return {"CANCELLED"}
        f0, f1 = int(round(act.frame_range[0])), int(round(act.frame_range[1])); msg = []
        try:
            if p.body:
                msg.append(f"{retarget(p.source, p.target, f0, f1)} kemik")
            if p.face:
                kids = lambda a: [o for o in bpy.data.objects if o.parent == a or any(m.type == 'ARMATURE' and m.object == a for m in o.modifiers)]
                msg.append(f"{copy_face(kids(p.source), kids(p.target), f0, f1)} yüz şekli")
        except RuntimeError as e:
            self.report({"WARNING" if msg else "ERROR"}, (", ".join(msg) + " aktarıldı. " if msg else "") + str(e)); return {"FINISHED"} if msg else {"CANCELLED"}
        c.scene.frame_start, c.scene.frame_end = min(c.scene.frame_start, f0), max(f1, f0 + 1); self.report({"INFO"}, ", ".join(msg) + f" aktarıldı ({f1 - f0 + 1} kare).")
        return {"FINISHED"}


class MOCAPSTUDIO_props(bpy.types.PropertyGroup):
    source: bpy.props.PointerProperty(name="Kaynak", type=bpy.types.Object, poll=lambda s, o: o.type == "ARMATURE", description="MocapStudio'dan içe aktarılan iskelet")
    target: bpy.props.PointerProperty(name="Karakter", type=bpy.types.Object, poll=lambda s, o: o.type == "ARMATURE", description="Kendi karakterinizin iskeleti")
    body: bpy.props.BoolProperty(name="Gövde ve parmaklar", default=True)
    face: bpy.props.BoolProperty(name="Yüz ifadeleri (ARKit adları)", default=True)


class MOCAPSTUDIO_PT_panel(bpy.types.Panel):
    bl_label = "MocapStudio"; bl_idname = "MOCAPSTUDIO_PT_panel"; bl_space_type = "VIEW_3D"; bl_region_type = "UI"; bl_category = "MocapStudio"

    def draw(self, c):
        p = c.scene.mocapstudio; l = self.layout; l.prop(p, "source"); l.prop(p, "target"); l.prop(p, "body"); l.prop(p, "face"); l.operator("mocapstudio.apply", icon="ARMATURE_DATA")


CLS = (MOCAPSTUDIO_props, MOCAPSTUDIO_OT_apply, MOCAPSTUDIO_PT_panel)


def register():
    for k in CLS:
        bpy.utils.register_class(k)
    bpy.types.Scene.mocapstudio = bpy.props.PointerProperty(type=MOCAPSTUDIO_props)


def unregister():
    del bpy.types.Scene.mocapstudio
    for k in reversed(CLS):
        bpy.utils.unregister_class(k)


if __name__ == "__main__":
    register()
