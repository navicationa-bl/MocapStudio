"""Synthetic motion with body, finger, face and gaze activity; used by exporter and UI tests."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mocapstudio.engine.skeleton import NAMES, I, global_from_local, FINGERS
from mocapstudio.engine.rot import axis_mat
from mocapstudio.engine.motion import Motion


def make(n=60, fps=30):
    z = np.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mocapstudio', 'data', 'default_rig.npz'))
    t = np.arange(n) / fps
    L = np.repeat(np.eye(3)[None, None], n, 0).repeat(len(NAMES), 1)
    s = lambda a, f, p=0: a * np.sin(2 * np.pi * f * t + p)
    L[:, 0] = axis_mat(1, s(.5, .4)) @ axis_mat(0, s(.1, .8))
    L[:, I['Spine1']] = axis_mat(2, s(.15, .6)); L[:, I['Head']] = axis_mat(1, s(.5, .5)) @ axis_mat(0, s(.2, .9))
    for S, g in (('Left', 1), ('Right', -1)):
        L[:, I[S + 'Arm']] = axis_mat(2, g * (-1.0 + s(.4, .7))) ; L[:, I[S + 'ForeArm']] = axis_mat(1, -g * (1.0 + s(.8, .8))) @ axis_mat(0, s(.7, .5))
        L[:, I[S + 'UpLeg']] = axis_mat(0, s(.5, .9, 0 if g > 0 else np.pi)); L[:, I[S + 'Leg']] = axis_mat(0, .5 + s(.45, .9, 1 + (0 if g > 0 else np.pi)))
        for k, f in enumerate(FINGERS[1:]):
            for q in (1, 2, 3):
                L[:, I[f'{S}Hand{f}{q}']] = axis_mat(2, -g * (.7 + s(.7, 1.0, k)))
    G = global_from_local(L)
    root = np.stack([s(.2, .3), .93 + s(.03, 1.8), s(.3, .4)], -1)
    face = np.clip(np.stack([s(1, .3 + .05 * k, k) for k in range(52)], 1), 0, 1)
    gaze = np.stack([np.stack([s(.4, .7), s(.25, .9)], -1)] * 2, 1)
    ex = {k: z[k] for k in z.files if k != 'offsets'}
    return Motion(fps, G, root, z['offsets'], face, gaze, extra=ex, meta=dict(hip_height=float(z['offsets'].shape[0] and .93)))
