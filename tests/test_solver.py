import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mocapstudio.engine import rot
from mocapstudio.engine.solver import Problem

PAR = [-1, 0, 1, 2, 3, 2, 5, 6, 0, 8, 9, 0, 11, 12]
OFF = np.array([[0, 0, 0], [0, .12, 0], [0, .3, 0], [.18, 0, 0], [.28, 0, 0], [-.18, 0, 0], [-.28, 0, 0], [-.25, 0, 0],
                [.09, 0, 0], [0, -.42, 0], [0, -.42, 0], [-.09, 0, 0], [0, -.42, 0], [0, -.42, 0]], float)


def clip(n=90, seed=0):
    r = np.random.default_rng(seed)
    t = np.arange(n) / 30
    v = np.zeros((n, len(PAR), 3))
    for j in range(len(PAR)):
        for a in range(3):
            v[:, j, a] = sum(r.normal(0, .25) * np.sin(2 * np.pi * f * t + r.uniform(0, 6)) for f in (.4, .9, 1.6))
    L = rot.rotvec_to_mat(v)
    G = L.copy()
    for j in range(1, len(PAR)):
        G[:, j] = G[:, PAR[j]] @ L[:, j]
    root = np.stack([.3 * np.sin(t), 1 + .05 * np.sin(5 * t), .2 * np.cos(1.3 * t)], -1)
    return G, root, r


def test_rotation_helpers():
    r = np.random.default_rng(1)
    v = r.normal(0, 1, (500, 3))
    R = rot.rotvec_to_mat(v)
    assert np.allclose(R @ np.swapaxes(R, -1, -2), np.eye(3), atol=1e-9)
    assert np.allclose(rot.rotvec_to_mat(rot.mat_to_rotvec(R)), R, atol=1e-7)
    assert np.allclose(rot.quat_to_mat(rot.mat_to_quat(R)), R, atol=1e-9)
    for o in ('XYZ', 'XZY', 'YXZ', 'YZX', 'ZXY', 'ZYX'):
        assert np.allclose(rot.euler_to_mat(o, rot.mat_to_euler(o, R)), R, atol=1e-7), o


def test_jacobian_matches_finite_difference():
    G, root, r = clip(3)
    p = Problem(PAR, OFF, G, root)
    b, m = [4, 7, 10], np.array([[.1, 0, 0], [-.1, .02, 0], [0, 0, .1]])
    J = p._jac(b, m, False)
    x0 = p.marks(b, m)
    d = r.normal(0, 1e-5, (3, p.D))
    p.G = rot.rotvec_to_mat(d[:, :-3].reshape(3, -1, 3)) @ G; p.root = root + d[:, -3:]
    assert np.allclose(p.marks(b, m) - x0, np.einsum('nmij,nj->nmi', J, d), atol=1e-8)


def test_fusion_beats_noisy_input():
    G, root, r = clip()
    n = len(G)
    noise = rot.rotvec_to_mat(r.normal(0, np.radians(9), (n, len(PAR), 3)))
    ref = Problem(PAR, OFF, G, root)
    bones = list(range(3, 14)); marks = np.zeros((len(bones), 3))
    P = ref.fk()
    K = np.array([[1100, 0, 640], [0, 1100, 360], [0, 0, 1.]])
    Rc = np.diag([1., -1, -1]); tc = np.array([0, 1.0, 3.5])
    c = P[:, bones] @ Rc.T + tc
    uv = c[..., :2] / c[..., 2:] * 1100 + K[:2, 2] + r.normal(0, 2.5, (n, len(bones), 2))
    w = np.ones(uv.shape[:2])
    out = r.random(w.shape) < .03
    uv[out] += r.normal(0, 150, (out.sum(), 2))                       # gross detector failures
    w[30:42, 0:2] = 0                                                # occluded arm for 0.4 s
    p = Problem(PAR, OFF, noise @ G, root + r.normal(0, .05, root.shape))
    p.add_rotation(noise @ G, np.ones((n, len(PAR))), np.radians(9))
    p.add_projection(bones, marks, uv, w, K, Rc[None], tc[None], .012)
    p.set_smooth(np.radians(3), .02)
    p.solve()
    err0 = np.linalg.norm(Problem(PAR, OFF, noise @ G, root).fk() - P, axis=-1).mean()
    err1 = np.linalg.norm((p.fk() - p.root[:, None]) - (P - root[:, None]), axis=-1).mean()
    jit = lambda q: np.linalg.norm(np.diff(q, 2, axis=0), axis=-1).mean()
    print('MPJPE', err0 * 1000, '->', err1 * 1000, 'mm; jitter', jit(P) * 1000, jit(p.fk()) * 1000)
    assert err1 < .45 * err0 and err1 < .025
    assert jit(p.fk()) < 1.6 * jit(P)


class LegRig:
    """Only what the foot lock needs: forward kinematics of the demo skeleton and three sole marks per foot."""

    def __init__(self, offsets):
        self.offsets = offsets
        self.mark = {(b, m): np.array(v, float) for b, m, v in (('LeftFoot', 17, (0, -.07, -.05)), ('LeftToeBase', 15, (-.02, -.02, .05)), ('LeftToeBase', 16, (.04, -.02, .03)),
                                                               ('RightFoot', 20, (0, -.07, -.05)), ('RightToeBase', 18, (.02, -.02, .05)), ('RightToeBase', 19, (-.04, -.02, .03)))}

    def fk(self, G, root):
        from mocapstudio.engine.skeleton import PARENTS
        P = np.zeros((*G.shape[:2], 3)); P[:, 0] = root
        for j in range(1, G.shape[1]):
            P[:, j] = P[:, PARENTS[j]] + G[:, PARENTS[j]] @ self.offsets[j]
        return P


def test_foot_lock_holds_and_keeps_bones():
    from demo_motion import make
    from mocapstudio.engine.solve import lock_feet, soles
    mo = make(); r = np.random.default_rng(3); n = len(mo.G); rig = LegRig(np.asarray(mo.offsets)); t = np.arange(n) / mo.fps
    sway = np.radians(4) * np.sin(2 * np.pi * (.5 + r.random((1, mo.G.shape[1], 3))) * t[:, None, None] + 6 * r.random((1, mo.G.shape[1], 3)))      # a standing person who sways
    G = rot.rotvec_to_mat(sway) @ np.repeat(np.eye(3)[None, None], mo.G.shape[1], 1)
    from mocapstudio.engine.skeleton import I
    for q in ('Left', 'Right'):                                                   # soft knees, otherwise no pose can hold both the hip and the foot
        G[:, I[q + 'UpLeg']] = rot.axis_mat(0, np.full(n, -.3)) @ G[:, I[q + 'UpLeg']]; G[:, I[q + 'Leg']] = rot.axis_mat(0, np.full(n, .3)) @ G[:, I[q + 'Leg']]
    root = np.stack([.03 * np.sin(2 * t), 1 + .01 * np.sin(3 * t), .02 * np.cos(2 * t)], -1); root[:, 1] -= .03
    S = soles(rig, G, root).reshape(n, 2, 3, 3); floor = float(np.percentile(S[..., 1], 20)); con = np.zeros((n, 2, 3), bool); con[10:30, 0] = True; con[32:58, 1] = True
    H = lock_feet(rig, G, root, con, floor, mo.fps, np.ones((n, 2), bool)); T = soles(rig, H, root).reshape(n, 2, 3, 3); P, Q = rig.fk(G, root), rig.fk(H, root)
    slide = lambda X, s, a, b: np.linalg.norm(np.diff(X[a:b, s], axis=0), axis=-1).max() * 1000
    print('kayma mm/kare', slide(S, 0, 14, 26), '->', slide(T, 0, 14, 26)); assert slide(T, 0, 14, 26) < 1.5 and slide(T, 1, 40, 50) < 1.5      # the toe joint keeps its own small motion
    assert T[..., 1].min() > floor - .004, 'taban zeminin altında'
    for a, b in (('LeftUpLeg', 'LeftLeg'), ('LeftLeg', 'LeftFoot'), ('RightLeg', 'RightFoot')):
        assert np.allclose(np.linalg.norm(P[:, I[a]] - P[:, I[b]], axis=-1), np.linalg.norm(Q[:, I[a]] - Q[:, I[b]], axis=-1), atol=1e-6)
    assert np.allclose(H @ np.swapaxes(H, -1, -2), np.eye(3), atol=1e-6)


def test_calm_removes_shiver_and_keeps_fast_moves():
    from demo_motion import make
    from mocapstudio.engine.solve import calm
    mo = make(); r = np.random.default_rng(5); n = len(mo.G); still = np.repeat(mo.G[:1], n, 0); v = r.normal(0, np.radians(.25), (n, still.shape[1], 3))
    G, root = calm(rot.rotvec_to_mat(v) @ still, np.repeat(mo.root[:1], n, 0) + r.normal(0, .001, (n, 3)), mo.fps)
    e = np.degrees(np.linalg.norm(rot.mat_to_rotvec((np.swapaxes(still, -1, -2) @ G).reshape(-1, 3, 3)), axis=-1)).mean(); e0 = np.degrees(np.linalg.norm(v, axis=-1)).mean()
    fast = still.copy(); a = np.radians(70) * np.exp(-((np.arange(n) - n // 2) / 1.6) ** 2)                 # a slap of the forearm within three frames
    from mocapstudio.engine.skeleton import I
    fast[:, I['LeftForeArm']] = rot.axis_mat(2, a) @ fast[:, I['LeftForeArm']]; F, _ = calm(fast, mo.root[:1].repeat(n, 0), mo.fps); L = lambda X: np.degrees(np.linalg.norm(rot.mat_to_rotvec(np.swapaxes(still[:, I['LeftForeArm']], -1, -2) @ X[:, I['LeftForeArm']]), axis=-1)).max()
    print('titreme °', e0, '->', e, '; hızlı hareketin tepesi °', L(fast), '->', L(F)); assert e < .6 * e0 and L(F) > .98 * L(fast)


def test_vertical_from_room_edges():
    from types import SimpleNamespace as NS
    from mocapstudio.engine.solve import up_from_lines
    r = np.random.default_rng(7); K = np.array([[1500., 0, 540], [0, 1500, 960], [0, 0, 1]]); W = rot.rotvec_to_mat(np.radians([[18., 0, 21]]))[0]; R = np.diag([1., -1, -1]) @ W      # camera tilted by ~27 degrees
    def seg(p, d, l): q = np.stack([p, p + d * l]) @ R.T; u = q[:, :2] / q[:, 2:] * 1500 + K[:2, 2]; return np.r_[0, u.ravel() + r.normal(0, .5, 4)]
    at = lambda: np.array([r.uniform(-1.5, 1.5), r.uniform(-1.5, .5), -r.uniform(3, 6)]) @ W
    L = np.array([seg(at(), np.array([0, 1., 0]), .8) for _ in range(12)] + [seg(at(), rot.normalize(r.normal(0, 1, 3)), .6) for _ in range(40)])
    cam = NS(raw=NS(lines=L, w=1080, h=1920), R=R[None], K=K, shift=0, i=np.array([0])); guess = rot.rotvec_to_mat(np.radians([[9., 0, -8]]))[0] @ np.array([0, 1., 0])
    v, trust = up_from_lines([cam], guess); e = np.degrees(np.arccos(np.clip(v[1], -1, 1))); print('ilk tahmin 12.0 ° -> çizgilerle', e, '° güven', trust); assert e < 2.0 and trust > .3      # the 12 degree body guess keeps a small say on purpose: it protects against long wrong edges
    cam.raw.lines = L[12:]; print('düşey çizgi yokken güven', up_from_lines([cam], guess)[1]); assert up_from_lines([cam], guess)[1] < .3


def test_people_are_matched_between_cameras_by_clothing():
    from mocapstudio.engine.detect import match_people
    T = lambda look, n=100: dict(look=np.array(look, float), box=np.zeros((n, 5)))
    man, woman, visitor = [54, 134, 137, 47, 125, 135], [60, 128, 131, 25, 125, 123], [20, 124, 141, 31, 121, 131]
    shift = np.array([8, 2, 3, 8, 2, 3])                                   # the second camera is brighter and warmer
    m, ok = match_people([T(woman), T(man)], [T(man + shift), T(woman + shift)]); assert m.tolist() == [1, 0] and ok.all(), (m, ok)
    m, ok = match_people([T(woman), T(man), T(visitor)], [T(man), T(woman)]); assert m.tolist() == [1, 0, -1] and not ok[2], (m, ok)
    m, ok = match_people([T(man), T(man)], [T(man), T(man)]); assert not ok.any()         # same clothes: say so instead of guessing silently


def test_time_shift_between_cameras_is_found_exactly():
    from mocapstudio.engine.multicam import find_shift
    r = np.random.default_rng(3); k = np.exp(-np.linspace(-2, 2, 15) ** 2); s = np.stack([np.convolve(r.normal(0, 1, 240), k, 'same') for _ in range(8)], 1)
    for d in (0, 7, -23, 40):
        a, b = s[60:180], s[60 - d:180 - d]; got = find_shift(a + r.normal(0, .2, a.shape), b + r.normal(0, .2, b.shape), 60)[0]; assert got == d, (got, d)


def test_one_person_behind_a_post_stays_one_track_and_two_people_stay_two():
    from mocapstudio.engine.detect import Tracker
    def picture(people):
        im = np.full((640, 480, 3), 150, np.uint8)
        for (x0, y0, x1, y1), top, legs in people:
            m = (y0 + y1) // 2; im[y0:m, max(x0, 0):x1] = top; im[m:y1, max(x0, 0):x1] = legs
        return im
    green, blue, red, black = (30, 150, 140), (40, 50, 90), (200, 40, 40), (20, 20, 20)
    tr = Tracker(45)
    for k in range(60):                                                 # the box shrinks towards one side, then the other half appears elsewhere
        w = 120 if k < 24 or k >= 38 else 30; x = 200 + (90 if 24 <= k < 31 else -10 if 31 <= k < 38 else 0); y1 = 460 if k < 31 else 480
        b = (x, 200 if k < 31 else 160, x + w, y1); tr.add(k, np.array([[*b, .9]], float), picture([(b, green, blue)]))
    assert [(t['start'], len(t['box'])) for t in tr.tracks(60, 480, 640)] == [(0, 60)], [(t['start'], len(t['box'])) for t in tr.tracks(60, 480, 640)]
    tr = Tracker(45)
    for k in range(60):                                                 # one person leaves, another one enters at the same place
        b = (200, 200, 320, 460); tr.add(k, np.array([[*b, .9]], float) if not 28 <= k < 34 else np.zeros((0, 5)), picture([(b, green, blue)] if k < 30 else [(b, red, black)]))
    assert len(tr.tracks(60, 480, 640)) == 2, len(tr.tracks(60, 480, 640))


def test_still_camera_is_not_fooled_by_something_passing():
    import cv2
    from mocapstudio.engine.video import CameraMotion, camera_rotations
    r = np.random.default_rng(1); wall = cv2.GaussianBlur(cv2.resize(r.integers(0, 255, (80, 60, 3), np.uint8), (480, 640), interpolation=cv2.INTER_NEAREST), (5, 5), 0); post = r.integers(0, 90, (640, 150, 3), np.uint8)
    faint = (125 + (wall.astype(float) - 128) * 0.12).astype(np.uint8)       # a nearly plain wall: the post offers the stronger features
    K = np.array([[600., 0, 240], [0, 600, 320], [0, 0, 1]]); cm = CameraMotion(480, 640)
    for k in range(40):
        im = faint.copy(); x = -150 + 16 * k; a, b = max(x, 0), min(x + 150, 480)
        if b > a:
            im[:, a:b] = post[:, a - x:b - x]
        cm.add(im, np.zeros((0, 5)))
    assert not camera_rotations(cm.result(), K, 480, 640)[1]
    cm = CameraMotion(480, 640); true = np.radians(6) * np.sin(np.arange(40) / 9)
    big = cv2.copyMakeBorder(wall, 200, 200, 200, 200, cv2.BORDER_WRAP); T = np.array([[1., 0, -200], [0, 1, -200], [0, 0, 1]])
    for a in true:
        cm.add(cv2.warpPerspective(big, K @ rot.axis_mat(1, np.array([a]))[0] @ np.linalg.inv(K) @ T, (480, 640)), np.zeros((0, 5)))
    R, moving = camera_rotations(cm.result(), K, 480, 640); e = np.degrees(np.abs(rot.mat_to_rotvec(R)[:, 1] - true)).max(); print('dönen kamera en kötü hata °', e); assert moving and e < 1.0



def test_long_clips_are_solved_in_windows():
    """Version 1.0 failed on every clip longer than one window (528 frames)."""
    from types import SimpleNamespace
    from mocapstudio.engine.solve import Cam, windows
    n = 1636; r = np.random.default_rng(2); raw = SimpleNamespace(n=n, K=np.array([[900., 0, 540], [0, 900, 960], [0, 0, 1]]), kp=np.zeros((n, 133, 3)), seen=np.ones(n, bool), box=np.zeros((n, 5)), w=1080, h=1920, hands=np.zeros((n, 2, 21, 2)), hands_s=np.zeros((n, 2)))
    cam = Cam(raw, rot.rotvec_to_mat(r.normal(0, .2, (n, 3))), r.normal(0, .1, (n, 3)) + [0, 0, 4], 0, n); X = r.normal(0, .5, (n, 5, 3)); uv, z = cam.project(X); seen = np.zeros(n, bool)
    for a, b in windows(n):
        p, q = cam.project(X[a:b], a, b); assert np.allclose(p, uv[a:b]) and np.allclose(q, z[a:b]); seen[a:b] = True
    assert seen.all() and len(windows(n)) > 1 if isinstance(windows(n), list) else seen.all()


def test_stopped_measurement_continues():
    import tempfile
    from types import SimpleNamespace
    from mocapstudio.engine import detect as D
    calls = []

    class Fake(D.Analyzer):
        def model(self, k):
            return SimpleNamespace()

        def _measure(self, k, rgb, video, people, box, K, r, sam, cand, hsize, lines, ex, key, look, views, fingers, face):
            calls.append(k); r['kp'][k] = k; hsize[:, k] = k + 1; ex(rgb, box[k])
            if k in key:
                sam['k'].append(k); [sam[c].append(np.full(3, k, np.float32)) for c in sam if c != 'k']
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, 'v.mp4'); open(f, 'w').close(); n = 90; pick = np.arange(n) // 2             # 30 pictures per second on a 60 fps time line

        class V(SimpleNamespace):
            def __len__(self): return n
            def metadata_focal(self): return None
            def frames(self, a, b): return ((k, np.full((64, 48, 3), 100, np.uint8)) for k in range(a, b))
        v = V(path=f, files=None, fps=60.0, w=48, h=64, pick=pick); people = dict(tracks=[dict(start=4, box=np.tile([4., 4, 40, 60, .9], (80, 1)))], H=np.zeros((n, 3, 3)), cam_err=np.zeros(n))

        def run(cache, stop=None):
            def pr(f_, e):
                if stop and f_ > stop:
                    raise D.Cancelled
            try:
                return Fake(d, 'cpu', cache=cache).analyze(v, people, 0, 'dengeli', progress=pr)
            except D.Cancelled:
                return None
        whole = run(False); once = len(calls); c = os.path.join(d, 'ara'); calls.clear(); assert run(c, .3) is None and run(c, .7) is None; a = Fake(d, 'cpu', cache=c)
        left = a.left(v, people, 0, 'dengeli', D.intrinsics(48, 64)); parts = run(c); assert len(calls) == once == 40, (len(calls), once); assert 0 < left[0] < 20, left
        again = run(c); assert len(calls) == once                                                          # finished: nothing is measured twice
        for q in (parts, again):
            for k, x in whole.__dict__.items():
                assert np.array_equal(np.asarray(x), np.asarray(q.__dict__[k]), equal_nan=np.asarray(x).dtype.kind == 'f'), k
        assert (whole.kp[5:84:2] == whole.kp[4:83:2]).all() and whole.stride == 3, whole.stride


def test_cameras_that_do_not_belong_together():
    from mocapstudio.engine.multicam import agreement
    assert [agreement([a], e) for a, e in ((1.55, .22), (1.6, .36), (1.1, .3), (.5, .2), (.85, .51), (.47, 2.2))] == ['iyi', 'iyi', 'zayif', 'zayif', 'yok', 'yok']


def test_update_versions():
    from mocapstudio import __version__, update
    assert update.number('1.10.0') > update.number('1.9.3') > update.number('1.9') and not update.installed() and update.at_start() is False and len(update.number(__version__)) == 3



def test_the_faster_of_card_and_processor_is_used():
    import tempfile, time
    from types import SimpleNamespace
    from mocapstudio.engine.runtime import session_factory, LIGHT, DEEP
    base = {'light': .002, 'deep': .036}

    def pick(light=1.0, deep=1.0, bad=(), nan=False, folder=None):
        """light, deep: how many times faster the pretend card is; bad: kinds it cannot open."""
        opened = []

        def open_(path, dev):
            kind = 'deep' if 'sam3d' in path else 'light'; opened.append((kind, dev))
            if dev == 'directml' and kind in bad:
                raise RuntimeError('not enough memory')
            def run(names, feed):
                time.sleep(base[kind] / ({'light': light, 'deep': deep}[kind] if dev == 'directml' else 1)); return [np.full(3, np.nan if nan and dev == 'directml' else 1.0)]
            return SimpleNamespace(run=run, get_inputs=lambda: [SimpleNamespace(name='x', type='tensor(float)', shape=['n', 3, 4])], get_outputs=lambda: [], get_providers=lambda: ['Dml' if dev == 'directml' else 'CPUExecutionProvider'])
        with tempfile.TemporaryDirectory() as d:
            memo = os.path.join(folder or d, 'ara', 'aygit.json'); m = session_factory('auto', 0, memo, open_, ['directml', 'cpu']); m(os.path.join(d, LIGHT)); m(os.path.join(d, *DEEP.split('/'))); n = len(opened)
        return m.light, m.deep, m.why, opened, n
    r = pick(.3, .1); assert r[:3] == ('cpu', 'cpu', 'ekran kartı işlemciden yavaş') and ('deep', 'directml') not in r[3], r      # GT 710: the big network never touches it
    assert pick(8, 8)[:3] == ('directml', 'directml', '')
    r = pick(3, .2); assert r[:2] == ('directml', 'cpu') and r[2], r
    r = pick(8, 8, ('deep',)); assert r[:2] == ('directml', 'cpu') and 'belle' in r[2], r
    assert pick(8, 8, ('light', 'deep'))[:2] == ('cpu', 'cpu') and pick(8, 8, nan=True)[:2] == ('cpu', 'cpu')
    with tempfile.TemporaryDirectory() as d:
        a, b = pick(.3, .1, folder=d), pick(.3, .1, folder=d); assert a[:3] == b[:3] and b[4] == 2 < a[4], (a[4], b[4])              # timed once per computer
    m = session_factory('auto', 0, None, lambda p, dev: SimpleNamespace(dev=dev), ['cpu']); assert m('x/' + LIGHT).dev == 'cpu' and m.why == 'ekran kartı bulunamadı'


if __name__ == '__main__':
    import time
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            t = time.time(); f(); print(k, 'ok', round(time.time() - t, 2), 's')
