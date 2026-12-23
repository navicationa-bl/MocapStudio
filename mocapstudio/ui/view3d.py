"""3D preview: the skinned dummy with face morphs on a floor grid (OpenGL 3.3, CPU skinning)."""
import ctypes
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QSurfaceFormat, QPainter, QColor, QFont
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from OpenGL import GL as gl
from ..engine.skeleton import I, NAMES

VS = """#version 330 core
layout(location=0) in vec3 p; layout(location=1) in vec3 n; layout(location=2) in vec3 c;
uniform mat4 V; uniform mat4 P; uniform float flat_; out vec3 vn; out vec3 vc; out vec3 vp; out vec3 wp;
void main(){ vec4 q = V*vec4(p,1); vn = mat3(V)*n; vc = c; vp = q.xyz; wp = p; gl_Position = P*q; }"""
FS = """#version 330 core
in vec3 vn; in vec3 vc; in vec3 vp; in vec3 wp; uniform float flat_; out vec4 o;
void main(){
  if(flat_ > .5){ float d = length(wp.xz); o = vec4(vc, clamp(1.15 - d/7.0, 0., 1.)); return; }
  vec3 n = normalize(vn); if(dot(n, vp) > 0.) n = -n;
  vec3 l1 = normalize(vec3(.45,.75,.6)), l2 = normalize(vec3(-.7,.2,.5)); vec3 h = normalize(l1 - normalize(vp));
  float d = max(dot(n,l1),0.)*.72 + max(dot(n,l2),0.)*.25 + .30; float s = pow(max(dot(n,h),0.),40.)*.18; float r = pow(1.-max(dot(n,-normalize(vp)),0.),3.)*.18;
  o = vec4(pow(vc*d + s + r*vec3(.6,.75,1.), vec3(1/1.25)), 1); }"""


def look_at(eye, tgt, up=(0, 1, 0)):
    f = tgt - eye; f = f / np.linalg.norm(f); s = np.cross(f, up); s /= max(np.linalg.norm(s), 1e-6); u = np.cross(s, f)
    M = np.eye(4); M[0, :3], M[1, :3], M[2, :3] = s, u, -f; M[:3, 3] = -M[:3, :3] @ eye
    return M


def perspective(fov, asp, a, b):
    t = 1 / np.tan(fov / 2); M = np.zeros((4, 4)); M[0, 0], M[1, 1] = t / asp, t; M[2, 2], M[2, 3], M[3, 2] = (a + b) / (a - b), 2 * a * b / (a - b), -1
    return M


class Skinner:
    """Fast per-frame evaluation of the dummy mesh for one Motion."""

    def __init__(self, motion):
        from ..export.scene import Scene
        self.s = s = Scene(motion, 'unity', True); m = s.mesh
        self.v, self.t, self.n = m['v'], m['t'], m['normals']
        self.J, self.W = m['joints'], m['weights']
        self.single = np.nonzero(self.W[:, 0] > .999)[0]; self.multi = np.nonzero(self.W[:, 0] <= .999)[0]
        self.order = [(j, self.single[self.J[self.single, 0] == j]) for j in np.unique(self.J[self.single, 0])]
        self.mo = [np.nonzero(np.abs(m['morph'][k]).max(1) > 1e-6)[0] for k in range(52)]
        self.md = [m['morph'][k][i] for k, i in enumerate(self.mo)]
        f = self.t[np.argsort(m['mat'], kind='stable')]
        col = np.array([c for _, c in m['materials']], float); self.tri = self.t.ravel(); self.col = np.zeros((len(self.v), 3), np.float32) + .7
        self.rRt = np.swapaxes(s.rest_R, -1, -2)
        # flat colours need split vertices at material borders: build an unshared copy only where materials meet
        vm = np.full(len(self.v), -1); extra_v, tri = [], self.t.copy()
        remap = {}
        for i, (tr, mm) in enumerate(zip(self.t, m['mat'])):
            for k in range(3):
                a = tr[k]
                if vm[a] < 0:
                    vm[a] = mm
                elif vm[a] != mm:
                    q = remap.get((a, mm))
                    if q is None:
                        q = len(self.v) + len(extra_v); remap[(a, mm)] = q; extra_v.append((a, mm))
                    tri[i, k] = q
        self.dup = np.array([a for a, _ in extra_v], int); self.tri = tri.ravel().astype(np.uint32)
        self.col = col[np.concatenate([np.maximum(vm, 0), np.array([mm for _, mm in extra_v], int)])].astype(np.float32)
        self.face_v = np.unique(np.concatenate([i for i in self.mo if len(i)])) if any(len(i) for i in self.mo) else np.zeros(0, int)
        isf = np.isin(self.t, self.face_v).any(1); self.face_t = self.t[isf]; self.head = I['Head']

    def __call__(self, i):
        s = self.s; v = self.v.copy(); f = s.face[i]
        for k in np.nonzero(f > 1e-3)[0]:
            v[self.mo[k]] += self.md[k] * f[k]
        n = self.n
        if len(self.face_t):
            n = self.n.copy(); t = self.face_t; fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]); acc = np.zeros((len(v), 3))
            for c in range(3):
                for d in range(3):
                    acc[:, d] += np.bincount(t[:, c], fn[:, d], len(v))
            q = self.face_v; n[q] = acc[q] / np.maximum(np.linalg.norm(acc[q], axis=1, keepdims=True), 1e-12)
        R = s.anim_R[i] @ self.rRt; T = s.anim_pos[i] - np.einsum('jab,jb->ja', R, s.rest_pos)
        out, no = np.empty_like(v), np.empty_like(v)
        for j, q in self.order:
            out[q] = v[q] @ R[j].T + T[j]; no[q] = n[q] @ R[j].T
        q = self.multi
        if len(q):
            a = 0; b = 0
            for k in range(self.J.shape[1]):
                w = self.W[q, k]
                if w.max() < 1e-4:
                    continue
                Rk = R[self.J[q, k]]; a = a + w[:, None] * (np.einsum('nab,nb->na', Rk, v[q]) + T[self.J[q, k]]); b = b + w[:, None] * np.einsum('nab,nb->na', Rk, n[q])
            out[q], no[q] = a, b
        if len(self.dup):
            out, no = np.concatenate([out, out[self.dup]]), np.concatenate([no, no[self.dup]])
        return out.astype(np.float32), no.astype(np.float32)


class View3D(QOpenGLWidget):
    picked = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        f = QSurfaceFormat(); f.setVersion(3, 3); f.setProfile(QSurfaceFormat.CoreProfile); f.setSamples(4); f.setDepthBufferSize(24); self.setFormat(f)
        self.setMinimumSize(220, 180); self.sk = None; self.motion = None; self.i = 0; self.dirty = True; self.ready = False
        self.yaw, self.pitch, self.dist, self.tgt = .5, .12, 4.2, np.array([0, .95, 0.]); self.fov = np.radians(34); self.mode = 'serbest'; self.last = None; self.trail = True
        self.setFocusPolicy(Qt.StrongFocus)

    def set_motion(self, m, skinner=None):
        self.motion = m; self.sk = skinner or (Skinner(m) if m is not None else None); self.i = min(self.i, len(m) - 1) if m is not None else 0; self.fresh = True; self.dirty = True; self.update()

    def set_frame(self, i):
        self.i = i; self.dirty = True; self.update()

    def set_view(self, mode):
        self.mode = mode
        p = dict(serbest=(.5, .12, 4.2), on=(0, .05, 4.2), yan=(np.pi / 2, .05, 4.2), arka=(np.pi, .05, 4.2), yuz=(0, 0, .85), sol_el=(.3, .1, .6), sag_el=(-.3, .1, .6))[mode]
        self.yaw, self.pitch, self.dist = p; self.off = np.zeros(3); self.update()

    # -- GL -----------------------------------------------------------------------------------------------------
    def initializeGL(self):
        def sh(k, s):
            x = gl.glCreateShader(k); gl.glShaderSource(x, s); gl.glCompileShader(x)
            if not gl.glGetShaderiv(x, gl.GL_COMPILE_STATUS):
                raise RuntimeError(gl.glGetShaderInfoLog(x))
            return x
        self.pr = gl.glCreateProgram()
        for k, s in ((gl.GL_VERTEX_SHADER, VS), (gl.GL_FRAGMENT_SHADER, FS)):
            gl.glAttachShader(self.pr, sh(k, s))
        gl.glLinkProgram(self.pr); self.u = {k: gl.glGetUniformLocation(self.pr, k) for k in ('V', 'P', 'flat_')}
        self.vao = [gl.glGenVertexArrays(1) for _ in range(2)]; self.vbo = [gl.glGenBuffers(3) for _ in range(2)]; self.ebo = gl.glGenBuffers(1)
        L = []; C = []
        for k in range(-14, 15):
            c = (.42, .45, .52) if k % 2 == 0 else (.27, .29, .34)
            for a, b in (((k * .5, 0, -7), (k * .5, 0, 7)), ((-7, 0, k * .5), (7, 0, k * .5))):
                L += [a, b]; C += [c, c]
        L += [(0, .002, 0), (.6, .002, 0), (0, .002, 0), (0, .002, .6)]; C += [(.8, .3, .3)] * 2 + [(.3, .5, .95)] * 2
        self.ng = len(L); self._upload(1, np.array(L, np.float32), np.zeros((len(L), 3), np.float32), np.array(C, np.float32)); self.ready = True; self.fresh = True

    def _upload(self, k, p, n, c=None, tri=None):
        gl.glBindVertexArray(self.vao[k])
        for i, a in enumerate((p, n, c)):
            if a is None:
                continue
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.vbo[k][i]); gl.glBufferData(gl.GL_ARRAY_BUFFER, a.nbytes, a, gl.GL_DYNAMIC_DRAW)
            gl.glEnableVertexAttribArray(i); gl.glVertexAttribPointer(i, 3, gl.GL_FLOAT, False, 0, ctypes.c_void_p(0))
        if tri is not None:
            gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, self.ebo); gl.glBufferData(gl.GL_ELEMENT_ARRAY_BUFFER, tri.nbytes, tri, gl.GL_STATIC_DRAW); self.nt = len(tri)
        gl.glBindVertexArray(0)

    def _target(self):
        if self.motion is None:
            return self.tgt
        s = self.sk.s; i = min(self.i, len(s.anim_pos) - 1); P = s.anim_pos[i]; q = lambda n: P[s.names.index(n)]
        if self.mode == 'yuz':
            G = self.motion.G[i, I['Head']]; self.head_yaw = np.arctan2(G[0, 2], G[2, 2]); return q('Head') + G @ np.array([0, .075, .05])
        if self.mode == 'sol_el':
            return q('LeftHandMiddle1')
        if self.mode == 'sag_el':
            return q('RightHandMiddle1')
        r = self.motion.root; k = slice(max(i - 15, 0), i + 16); m = r[k].mean(0); return np.array([m[0], .95 * max(self.motion.meta.get('hip_height', .95), .5) / .93, m[2]])

    def paintGL(self):
        gl.glClearColor(.105, .115, .14, 1); gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT); gl.glEnable(gl.GL_DEPTH_TEST); gl.glEnable(gl.GL_MULTISAMPLE)
        t = self._target() + getattr(self, 'off', np.zeros(3)); y = self.yaw + (getattr(self, 'head_yaw', 0) if self.mode == 'yuz' else 0)
        e = t + self.dist * np.array([np.sin(y) * np.cos(self.pitch), np.sin(self.pitch), np.cos(y) * np.cos(self.pitch)])
        V = look_at(e, t); P = perspective(self.fov, max(self.width(), 1) / max(self.height(), 1), .03, 60); self.VP = (V, P)
        gl.glUseProgram(self.pr)
        for k, M in (('V', V), ('P', P)):
            gl.glUniformMatrix4fv(self.u[k], 1, True, M.astype(np.float32))
        gl.glEnable(gl.GL_BLEND); gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        gl.glUniform1f(self.u['flat_'], 1.); gl.glBindVertexArray(self.vao[1]); gl.glDrawArrays(gl.GL_LINES, 0, self.ng); gl.glUniform1f(self.u['flat_'], 0.)
        if self.sk is not None:
            if self.dirty or self.fresh:
                p, n = self.sk(min(self.i, len(self.motion) - 1)); self._upload(0, p, n, self.sk.col if self.fresh else None, self.sk.tri if self.fresh else None); self.dirty = self.fresh = False
            gl.glBindVertexArray(self.vao[0]); gl.glDrawElements(gl.GL_TRIANGLES, self.nt, gl.GL_UNSIGNED_INT, None)
        gl.glBindVertexArray(0); gl.glUseProgram(0)

    # -- mouse --------------------------------------------------------------------------------------------------
    def mousePressEvent(self, e):
        self.last = e.position()

    def mouseMoveEvent(self, e):
        d = e.position() - self.last; self.last = e.position(); b = e.buttons()
        if b & Qt.LeftButton and not e.modifiers() & Qt.ShiftModifier:
            self.yaw -= d.x() * .008; self.pitch = float(np.clip(self.pitch + d.y() * .008, -1.5, 1.5))
        elif b & (Qt.MiddleButton | Qt.RightButton) or b & Qt.LeftButton:
            V = self.VP[0]; k = self.dist * np.tan(self.fov / 2) * 2 / max(self.height(), 1); self.off = getattr(self, 'off', np.zeros(3)) - V[0, :3] * d.x() * k + V[1, :3] * d.y() * k
        self.update()

    def wheelEvent(self, e):
        self.dist = float(np.clip(self.dist * .88 ** (e.angleDelta().y() / 120), .15, 30)); self.update()
