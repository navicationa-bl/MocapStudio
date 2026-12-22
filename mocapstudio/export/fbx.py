"""Self-contained binary FBX 7.4 writer: skeleton, skinned mesh, 52 blendshape channels and baked animation (Y-up, cm)."""
import struct
import zlib
import numpy as np
from ..engine.rot import mat_to_euler

KT = 46186158000
HEAD = b'Kaydara FBX Binary  \x00\x1a\x00'
FILE_ID = b'\x28\xb3\x2a\xeb\xb6\x24\xcc\xc2\xbf\xc8\xb0\x2a\xa9\x2b\xfc\xf1'
TIME_ID = b'1970-01-01 10:00:00:000'
FOOT = b'\xfa\xbc\xab\x09\xd0\xc8\xd4\x66\xb1\x76\xfb\x83\x1c\xf7\x26\x7e'
FOOT2 = b'\xf8\x5a\x8c\x6a\xde\xf5\xd9\x7e\xec\xe9\x0c\xe3\x75\x8f\x29\x0b'


class N:
    """FBX node. Props: int -> L (or I via I32), float -> D, str/bytes -> S/R, bool -> C, ndarray -> typed array."""
    __slots__ = ('name', 'props', 'kids')

    def __init__(self, name, *props):
        self.name, self.props, self.kids = name.encode(), props, []

    def add(self, name, *props):
        c = N(name, *props); self.kids.append(c)
        return c

    def size(self):
        return 13 + len(self.name) + sum(len(x) for x in self._enc()) + (sum(k.size() for k in self.kids) + 13 if self.kids or not self.props else 0)

    def _enc(self):
        out = []
        for p in self.props:
            if isinstance(p, I32):
                out.append(b'I' + struct.pack('<i', p.v))
            elif isinstance(p, bool):
                out.append(b'C' + (b'\x01' if p else b'\x00'))
            elif isinstance(p, (int, np.integer)):
                out.append(b'L' + struct.pack('<q', int(p)))
            elif isinstance(p, (float, np.floating)):
                out.append(b'D' + struct.pack('<d', float(p)))
            elif isinstance(p, str):
                e = p.encode(); out.append(b'S' + struct.pack('<I', len(e)) + e)
            elif isinstance(p, bytes):
                out.append(b'R' + struct.pack('<I', len(p)) + p)
            else:
                a = np.ascontiguousarray(p).ravel()
                code = {'f8': b'd', 'f4': b'f', 'i4': b'i', 'i8': b'l'}[a.dtype.str[1:]]
                raw = a.astype(a.dtype.newbyteorder('<')).tobytes()
                z = zlib.compress(raw, 1) if len(raw) > 128 else None
                if z is not None and len(z) < len(raw):
                    out.append(code + struct.pack('<III', len(a), 1, len(z)) + z)
                else:
                    out.append(code + struct.pack('<III', len(a), 0, len(raw)) + raw)
        return out

    def write(self, f):
        start = f.tell()
        f.write(b'\0' * 13); f.write(self.name)
        enc = b''.join(self._enc()); f.write(enc)
        if self.kids or not self.props:
            for k in self.kids:
                k.write(f)
            f.write(b'\0' * 13)
        end = f.tell()
        f.seek(start); f.write(struct.pack('<IIIB', end, len(self.props), len(enc), len(self.name))); f.seek(end)


class I32:
    def __init__(self, v):
        self.v = int(v)


def _p(props, name, typ, sub, flags, *vals):
    props.add('P', name, typ, sub, flags, *vals)


def _nm(name, cls):
    return name + '\x00\x01' + cls


def _curve_nodes(t):
    return np.asarray(np.round(t * KT), np.int64)


TIME_MODE = {24: 11, 25: 10, 30: 6, 48: 12, 50: 5, 60: 3, 100: 2, 120: 1}


def write_fbx(path, s, take='Mocap', with_mesh=True, blendshapes=True):
    """s: export.scene.Scene"""
    n, J = len(s.anim_pos), len(s.names)
    rp, rR, ap, aR = s.local()
    uid = [1000000]

    def new():
        uid[0] += 1
        return uid[0]
    fps = s.fps
    times = _curve_nodes(np.arange(n) / fps)
    stop = int(times[-1]) if n else 0
    root = []
    h = N('FBXHeaderExtension'); root.append(h)
    h.add('FBXHeaderVersion', I32(1003)); h.add('FBXVersion', I32(7400)); h.add('EncryptionType', I32(0))
    ts = h.add('CreationTimeStamp')
    for k, v in (('Version', 1000), ('Year', 1970), ('Month', 1), ('Day', 1), ('Hour', 10), ('Minute', 0), ('Second', 0), ('Millisecond', 0)):
        ts.add(k, I32(v))
    h.add('Creator', 'MocapStudio FBX 7.4')
    root += [N('FileId', FILE_ID), N('CreationTime', TIME_ID.decode()), N('Creator', 'MocapStudio FBX 7.4')]
    g = N('GlobalSettings'); root.append(g)
    g.add('Version', I32(1000)); p = g.add('Properties70')
    for k, v in (('UpAxis', 1), ('UpAxisSign', 1), ('FrontAxis', 2), ('FrontAxisSign', 1), ('CoordAxis', 0), ('CoordAxisSign', 1), ('OriginalUpAxis', 1), ('OriginalUpAxisSign', 1)):
        _p(p, k, 'int', 'Integer', '', I32(v))
    _p(p, 'UnitScaleFactor', 'double', 'Number', '', 1.0); _p(p, 'OriginalUnitScaleFactor', 'double', 'Number', '', 1.0)
    _p(p, 'AmbientColor', 'ColorRGB', 'Color', '', 0.0, 0.0, 0.0); _p(p, 'DefaultCamera', 'KString', '', '', 'Producer Perspective')
    rf = int(round(fps))
    mode = TIME_MODE.get(rf, 14) if abs(fps - rf) < 1e-3 else 14
    _p(p, 'TimeMode', 'enum', '', '', I32(mode)); _p(p, 'TimeSpanStart', 'KTime', 'Time', '', 0); _p(p, 'TimeSpanStop', 'KTime', 'Time', '', stop)
    _p(p, 'CustomFrameRate', 'double', 'Number', '', float(fps) if mode == 14 else -1.0)
    d = N('Documents'); root.append(d); d.add('Count', I32(1))
    doc = d.add('Document', new(), '', 'Scene'); q = doc.add('Properties70')
    _p(q, 'SourceObject', 'object', '', ''); _p(q, 'ActiveAnimStackName', 'KString', '', '', take); doc.add('RootNode', 0)
    root.append(N('References'))

    objs, conn, count = N('Objects'), N('Connections'), {}

    def obj(kind, *props):
        count[kind] = count.get(kind, 0) + 1
        return objs.add(kind, *props)
    oo = lambda a, b: conn.add('C', 'OO', a, b)
    op = lambda a, b, c: conn.add('C', 'OP', a, b, c)

    mid, eul, pre = [], [], []
    for j in range(J):
        a = new(); m = new(); mid.append(m)
        na = obj('NodeAttribute', a, _nm(s.names[j], 'NodeAttribute'), 'LimbNode')
        q = na.add('Properties70'); _p(q, 'Size', 'double', 'Number', '', 3.0); na.add('TypeFlags', 'Skeleton')
        o = obj('Model', m, _nm(s.names[j], 'Model'), 'LimbNode'); o.add('Version', I32(232)); q = o.add('Properties70')
        pr = np.degrees(mat_to_euler('ZYX', rR[j]))[::-1]; pre.append(pr)
        _p(q, 'PreRotation', 'Vector3D', 'Vector', '', *map(float, pr)); _p(q, 'RotationActive', 'bool', '', '', I32(1))
        _p(q, 'InheritType', 'enum', '', '', I32(1)); _p(q, 'ScalingMax', 'Vector3D', 'Vector', '', 0.0, 0.0, 0.0)
        _p(q, 'DefaultAttributeIndex', 'int', 'Integer', '', I32(0))
        _p(q, 'Lcl Translation', 'Lcl Translation', '', 'A', *map(float, rp[j] * 100)); _p(q, 'Lcl Rotation', 'Lcl Rotation', '', 'A', 0.0, 0.0, 0.0)
        _p(q, 'Lcl Scaling', 'Lcl Scaling', '', 'A', 1.0, 1.0, 1.0)
        o.add('Shading', True); o.add('Culling', 'CullingOff')
        oo(a, m); oo(m, mid[s.parent[j]] if s.parent[j] >= 0 else 0)
        L = rR[j].T[None] @ aR[:, j]
        eul.append(np.degrees(np.unwrap(mat_to_euler('ZYX', L)[:, ::-1], axis=0)))

    channels = []
    if with_mesh and s.mesh is not None:
        ms = s.mesh
        v, t, nr = ms['v'] * 100, ms['t'], ms['normals']
        gid, mm = new(), new()
        ge = obj('Geometry', gid, _nm('Manken', 'Geometry'), 'Mesh')
        ge.add('Properties70'); ge.add('GeometryVersion', I32(124))
        ge.add('Vertices', v.astype(np.float64)); idx = t.astype(np.int32).copy(); idx[:, 2] = -idx[:, 2] - 1; ge.add('PolygonVertexIndex', idx)
        l = ge.add('LayerElementNormal', I32(0)); l.add('Version', I32(101)); l.add('Name', ''); l.add('MappingInformationType', 'ByPolygonVertex')
        l.add('ReferenceInformationType', 'Direct'); l.add('Normals', nr[t.ravel()].astype(np.float64))
        uv = np.stack([v[:, 0] / 200 + .5, v[:, 1] / 200], 1)
        l = ge.add('LayerElementUV', I32(0)); l.add('Version', I32(101)); l.add('Name', 'UVMap'); l.add('MappingInformationType', 'ByPolygonVertex')
        l.add('ReferenceInformationType', 'IndexToDirect'); l.add('UV', uv.astype(np.float64)); l.add('UVIndex', t.astype(np.int32))
        l = ge.add('LayerElementMaterial', I32(0)); l.add('Version', I32(101)); l.add('Name', ''); l.add('MappingInformationType', 'ByPolygon')
        l.add('ReferenceInformationType', 'IndexToDirect'); l.add('Materials', ms['mat'].astype(np.int32))
        l = ge.add('Layer', I32(0)); l.add('Version', I32(100))
        for tp in ('Normal', 'Material', 'UV'):
            e = l.add('LayerElement'); e.add('Type', 'LayerElement' + tp); e.add('TypedIndex', I32(0))
        o = obj('Model', mm, _nm('Manken', 'Model'), 'Mesh'); o.add('Version', I32(232)); q = o.add('Properties70')
        _p(q, 'InheritType', 'enum', '', '', I32(1)); _p(q, 'DefaultAttributeIndex', 'int', 'Integer', '', I32(0)); o.add('Shading', True); o.add('Culling', 'CullingOff')
        oo(mm, 0); oo(gid, mm)
        for name, col in ms['materials']:
            k = new(); o = obj('Material', k, _nm(name, 'Material'), ''); o.add('Version', I32(102)); o.add('ShadingModel', 'phong'); o.add('MultiLayer', I32(0))
            q = o.add('Properties70'); c = [float(x) for x in col]
            _p(q, 'DiffuseColor', 'Color', '', 'A', *c); _p(q, 'Diffuse', 'Vector3D', 'Vector', '', *c); _p(q, 'SpecularFactor', 'Number', '', 'A', 0.1)
            _p(q, 'Shininess', 'double', 'Number', '', 10.0); oo(k, mm)
        sk = new(); o = obj('Deformer', sk, _nm('Skin', 'Deformer'), 'Skin'); o.add('Version', I32(101)); o.add('Link_DeformAcuracy', 50.0); oo(sk, gid)
        flatK, flatW, vi = ms['joints'].ravel(), ms['weights'].ravel(), np.repeat(np.arange(len(v)), ms['joints'].shape[1])
        for j in range(J):
            sel = (flatK == j) & (flatW > 1e-5)
            if not sel.any() and s.is_end[j]:
                continue
            c = new(); o = obj('Deformer', c, _nm(s.names[j], 'SubDeformer'), 'Cluster'); o.add('Version', I32(100)); o.add('UserData', '', '')
            o.add('Indexes', vi[sel].astype(np.int32)); o.add('Weights', flatW[sel].astype(np.float64))
            M = np.eye(4); M[:3, :3] = s.rest_R[j]; M[:3, 3] = s.rest_pos[j] * 100
            o.add('Transform', np.linalg.inv(M).T.ravel().astype(np.float64)); o.add('TransformLink', M.T.ravel().astype(np.float64))
            oo(c, sk); oo(mid[j], c)
        bp = new(); o = obj('Pose', bp, _nm('BindPose', 'Pose'), 'BindPose'); o.add('Type', 'BindPose'); o.add('Version', I32(100)); o.add('NbPoseNodes', I32(J + 1))
        e = o.add('PoseNode'); e.add('Node', mm); e.add('Matrix', np.eye(4).ravel())
        for j in range(J):
            M = np.eye(4); M[:3, :3] = s.rest_R[j]; M[:3, 3] = s.rest_pos[j] * 100
            e = o.add('PoseNode'); e.add('Node', mid[j]); e.add('Matrix', M.T.ravel().astype(np.float64))
        if blendshapes:
            bd = new(); o = obj('Deformer', bd, _nm('Yuz', 'Deformer'), 'BlendShape'); o.add('Version', I32(101)); oo(bd, gid)
            for k, name in enumerate(s.face_names):
                dv = ms['morph'][k] * 100.0
                ids = np.nonzero(np.abs(dv).max(1) > 1e-5)[0]
                if len(ids) == 0:
                    ids = np.array([0])                      # keep a channel for every ARKit name
                sg, sc = new(), new()
                o = obj('Geometry', sg, _nm(name, 'Geometry'), 'Shape'); o.add('Version', I32(100)); o.add('Indexes', ids.astype(np.int32))
                o.add('Vertices', dv[ids].astype(np.float64)); o.add('Normals', np.zeros((len(ids), 3)))
                o = obj('Deformer', sc, _nm(name, 'SubDeformer'), 'BlendShapeChannel'); o.add('Version', I32(100)); o.add('DeformPercent', 0.0)
                o.add('FullWeights', np.array([100.0])); oo(sc, bd); oo(sg, sc); channels.append(sc)

    st, la = new(), new()
    o = obj('AnimationStack', st, _nm(take, 'AnimStack'), ''); q = o.add('Properties70')
    for k, val in (('LocalStart', 0), ('LocalStop', stop), ('ReferenceStart', 0), ('ReferenceStop', stop)):
        _p(q, k, 'KTime', 'Time', '', val)
    obj('AnimationLayer', la, _nm('BaseLayer', 'AnimLayer'), ''); oo(la, st)

    def curve(node, ch, val):
        c = new(); o = obj('AnimationCurve', c, _nm('', 'AnimCurve'), ''); val = np.asarray(val, float)
        o.add('Default', float(val[0])); o.add('KeyVer', I32(4008)); o.add('KeyTime', times); o.add('KeyValueFloat', val.astype(np.float32))
        o.add('KeyAttrFlags', np.array([0x4], np.int32)); o.add('KeyAttrDataFloat', np.zeros(4, np.float32)); o.add('KeyAttrRefCount', np.array([n], np.int32))
        op(c, node, ch)

    def cnode(name, target, prop, chans):
        a = new(); o = obj('AnimationCurveNode', a, _nm(name, 'AnimCurveNode'), ''); q = o.add('Properties70')
        for ch, val in chans:
            _p(q, ch, 'Number', '', 'A', float(val[0]))
        oo(a, la); op(a, target, prop)
        for ch, val in chans:
            curve(a, ch, val)
    for j in range(J):
        if s.is_end[j]:
            continue
        moving = np.ptp(ap[:, j], axis=0).max() > 1e-5
        if s.parent[j] < 0 or moving:
            cnode('T', mid[j], 'Lcl Translation', [('d|X', ap[:, j, 0] * 100), ('d|Y', ap[:, j, 1] * 100), ('d|Z', ap[:, j, 2] * 100)])
        cnode('R', mid[j], 'Lcl Rotation', [('d|' + c, eul[j][:, k]) for k, c in enumerate('XYZ')])
    for k, sc in enumerate(channels):
        cnode('DeformPercent', sc, 'DeformPercent', [('d|DeformPercent', s.face[:, k] * 100)])

    df = N('Definitions'); root.append(df); df.add('Version', I32(100)); df.add('Count', I32(sum(count.values()) + 1))
    o = df.add('ObjectType', 'GlobalSettings'); o.add('Count', I32(1))
    for k, c in count.items():
        o = df.add('ObjectType', k); o.add('Count', I32(c))
    root += [objs, conn]
    tk = N('Takes'); root.append(tk); tk.add('Current', take); o = tk.add('Take', take); o.add('FileName', take + '.tak'); o.add('LocalTime', 0, stop); o.add('ReferenceTime', 0, stop)

    with open(path, 'wb') as f:
        f.write(HEAD + struct.pack('<I', 7400))
        for r in root:
            r.write(f)
        f.write(b'\0' * 13); f.write(FOOT); f.write(b'\0' * 4)
        pad = ((f.tell() + 15) & ~15) - f.tell()
        f.write(b'\0' * (pad or 16)); f.write(struct.pack('<I', 7400)); f.write(b'\0' * 120); f.write(FOOT2)
