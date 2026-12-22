"""Face curves as CSV in the column layout of Epic's Live Link Face app (ARKit 52 + head/eye angles)."""
import csv
import numpy as np
from ..engine.facehand import ARKIT
from ..engine.rot import mat_to_euler
from ..engine.skeleton import I

COLS = ['EyeBlinkLeft', 'EyeLookDownLeft', 'EyeLookInLeft', 'EyeLookOutLeft', 'EyeLookUpLeft', 'EyeSquintLeft', 'EyeWideLeft', 'EyeBlinkRight',
    'EyeLookDownRight', 'EyeLookInRight', 'EyeLookOutRight', 'EyeLookUpRight', 'EyeSquintRight', 'EyeWideRight', 'JawForward', 'JawRight',
    'JawLeft', 'JawOpen', 'MouthClose', 'MouthFunnel', 'MouthPucker', 'MouthRight', 'MouthLeft', 'MouthSmileLeft', 'MouthSmileRight',
    'MouthFrownLeft', 'MouthFrownRight', 'MouthDimpleLeft', 'MouthDimpleRight', 'MouthStretchLeft', 'MouthStretchRight', 'MouthRollLower',
    'MouthRollUpper', 'MouthShrugLower', 'MouthShrugUpper', 'MouthPressLeft', 'MouthPressRight', 'MouthLowerDownLeft', 'MouthLowerDownRight',
    'MouthUpperUpLeft', 'MouthUpperUpRight', 'BrowDownLeft', 'BrowDownRight', 'BrowInnerUp', 'BrowOuterUpLeft', 'BrowOuterUpRight',
    'CheekPuff', 'CheekSquintLeft', 'CheekSquintRight', 'NoseSneerLeft', 'NoseSneerRight', 'TongueOut']


def write_face_csv(path, motion):
    idx = [ARKIT.index(c[0].lower() + c[1:]) for c in COLS]
    head = np.swapaxes(motion.G[:, I['Spine2']], -1, -2) @ motion.G[:, I['Head']]
    e = mat_to_euler('YXZ', head)
    fps = motion.fps
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Timecode', 'BlendshapeCount'] + COLS + ['HeadYaw', 'HeadPitch', 'HeadRoll', 'LeftEyeYaw', 'LeftEyePitch', 'LeftEyeRoll',
                                                            'RightEyeYaw', 'RightEyePitch', 'RightEyeRoll'])
        for i in range(len(motion)):
            s = int(i / fps + 1e-9); fr = i - s * fps
            tc = '%02d:%02d:%02d:%06.3f' % (s // 3600, s // 60 % 60, s % 60, fr)
            g = motion.gaze[i]
            w.writerow([tc, 61] + ['%.5f' % motion.face[i, k] for k in idx] + ['%.5f' % v for v in
                       (e[i, 0], e[i, 1], e[i, 2], g[0, 0], -g[0, 1], 0, g[1, 0], -g[1, 1], 0)])
