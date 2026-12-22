"""One take from video files to a Motion, shared by the desktop application and the command line."""
import io
import json
import os
import tempfile
import zipfile
import numpy as np
from .detect import Analyzer, Raw, QUALITY, Cancelled
from .video import Video, intrinsics
from .motion import Motion

SETTINGS = dict(quality='dengeli', lens='otomatik', eq35=None, person=0, fps=None, max_sync=10.0, persons=None)


class Take:
    def __init__(self, models, videos, settings=None, options=None):
        self.models, self.paths = models, list(videos)
        self.settings = {**SETTINGS, **(settings or {})}; self.options = dict(options or {})
        self.videos, self.people, self.raws, self.motion = [], [], [], None
        self.shifts = self.ext = None; self._mhr = None; self.calib_err = None

    def open(self):
        self.videos = [Video(p, self.settings['fps']) for p in self.paths]
        f = self.videos[0].fps
        for i, v in enumerate(self.videos[1:], 1):                       # all cameras on the reference camera's clock
            if abs(v.fps - f) > 1e-3:
                self.videos[i] = Video(self.paths[i], f)
        return self

    def camera_matrix(self, i):
        v = self.videos[i]; s = self.settings
        return intrinsics(v.w, v.h, s['lens'], s['eq35'], v.metadata_focal())

    def find_people(self, an, progress=None):
        self.people = []
        for i, v in enumerate(self.videos):
            q = QUALITY[self.settings['quality']]['det']
            self.people.append(an.find_people(v, q, (lambda a, b, i=i: progress((i + a / b) / len(self.videos), None)) if progress else None))
            if not self.people[-1]['tracks']:
                raise ValueError(f'{os.path.basename(self.paths[i])}: videoda insan bulunamadı.')
        return self.people

    def persons(self):
        """Chosen person per camera and whether each choice is certain: by hand where the user picked one, else by clothing colour."""
        p = self.settings['person']; hand = self.settings.get('persons') or []; out, sure = [p], [True]
        if not 0 <= p < len(self.people[0]['tracks']):
            raise ValueError(f'Kişi {p + 1} yok: videoda {len(self.people[0]["tracks"])} kişi bulundu.')
        for i, q in enumerate(self.people[1:], 1):
            h = hand[i] if i < len(hand) else None
            if h is not None and h < len(q['tracks']):
                out.append(h); sure.append(True); continue
            from .detect import match_people
            m, ok = match_people(self.people[0]['tracks'], q['tracks']); one = len(q['tracks']) == 1
            if one and len(self.people[0]['tracks']) == 1:
                out.append(0); sure.append(True)
            else:
                out.append(int(m[p])); sure.append(bool(m[p] >= 0 and ok[p]))          # -1: not seen by this camera
        return out, sure

    def detect(self, an, persons=None, progress=None):
        self.raws = []; persons = persons or self.persons()[0]
        if min(persons) < 0:
            raise ValueError(f'Seçilen kişi {persons.index(min(persons)) + 1}. kamerada bulunamadı. O videoyu çıkarın ya da listeden o kamerayı açıp kişiyi elle seçin.')
        for i, v in enumerate(self.videos):
            p = persons[i]
            self.raws.append(an.analyze(v, self.people[i], p, self.settings['quality'], self.camera_matrix(i),
                                        (lambda f, e, i=i: progress((i + f) / len(self.videos), e + (len(self.videos) - 1 - i) * e / max(1 - f, .05) * 1.0)) if progress else None))
        self.shifts = self.ext = None
        return self.raws

    def mhr(self):
        if self._mhr is None:
            from .solve import load_mhr
            self._mhr = load_mhr(self.models)
        return self._mhr

    def solve(self, progress=None):
        from .solve import solve, subject
        rig = subject(self.mhr(), self.raws, self.options.get('height'))
        if len(self.raws) > 1 and self.ext is None:
            from .multicam import calibrate
            if progress:
                progress(0.01, 'Kameralar eşleniyor')
            self.shifts, self.ext, self.calib_err = calibrate(self.raws, rig, self.settings.get('shifts'), int(self.settings['max_sync'] * self.raws[0].fps))
        self.motion = solve(self.raws, self.mhr(), self.options, rig, self.ext, self.shifts, progress)
        return self.motion

    # -- project file ------------------------------------------------------------------------------------------
    def save(self, path):
        tmp = path + '.tmp'
        with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_STORED) as z:
            z.writestr('project.json', json.dumps(dict(version=1, videos=self.paths, settings=self.settings, options=self.options, shifts=self.shifts,
                                                       ext=None if self.ext is None else [[R.tolist(), t.tolist()] for R, t in self.ext]), indent=1))
            for i, r in enumerate(self.raws):
                b = io.BytesIO(); r.save(b); z.writestr(f'raw{i}.npz', b.getvalue())
            if self.motion is not None:
                b = io.BytesIO(); self.motion.save(b); z.writestr('motion.npz', b.getvalue())
        os.replace(tmp, path)

    @staticmethod
    def load(path, models):
        with zipfile.ZipFile(path) as z:
            d = json.loads(z.read('project.json')); vids = [p if os.path.exists(p) else os.path.join(os.path.dirname(path), os.path.basename(p)) for p in d['videos']]
            t = Take(models, vids, d['settings'], d['options']); t.shifts = d['shifts']
            t.ext = None if d['ext'] is None else [(np.array(R), np.array(x)) for R, x in d['ext']]
            names = z.namelist()
            t.raws = [Raw.load(io.BytesIO(z.read(f'raw{i}.npz'))) for i in range(len(vids)) if f'raw{i}.npz' in names]
            if 'motion.npz' in names:
                t.motion = Motion.load(io.BytesIO(z.read('motion.npz')))
        return t


def export(motion, folder, name, preset='unity', formats=('fbx',), fps=None, start=None, end=None, in_place=False, with_mesh=True, log=None):
    """Writes the requested files, returns their paths."""
    from ..export.scene import Scene
    from ..export.fbx import write_fbx
    from ..export.gltf import write_glb
    from ..export.bvh import write_bvh
    from ..export.facecsv import write_face_csv
    os.makedirs(folder, exist_ok=True)
    m = motion
    if fps or start is not None or end is not None:
        m = motion.resampled(fps or motion.fps, start, end)
    s = Scene(m, preset, with_mesh, in_place); out = []
    for f in formats:
        p = os.path.join(folder, f'{name}_yuz.csv' if f == 'csv' else f'{name}.{f}')
        if f == 'fbx':
            write_fbx(p, s, name, with_mesh)
        elif f == 'glb':
            write_glb(p, s, name)
        elif f == 'bvh':
            write_bvh(p, s)
        elif f == 'csv':
            write_face_csv(p, m)
        out.append(p)
    return out
