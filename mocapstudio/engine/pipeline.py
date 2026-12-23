"""One take from video files to a Motion, shared by the desktop application and the command line."""
import io
import json
import os
import tempfile
import zipfile
import numpy as np
from .errors import UserError
from .detect import Analyzer, Raw, QUALITY, Cancelled
from .video import Video, intrinsics
from .motion import Motion

SETTINGS = dict(quality='dengeli', lens='otomatik', eq35=None, person=0, fps=None, max_sync=None, persons=None)


class Take:
    def __init__(self, models, videos, settings=None, options=None):
        self.models, self.paths = models, list(videos)
        self.settings = {**SETTINGS, **(settings or {})}; self.options = dict(options or {})
        self.videos, self.people, self.raws, self.motion = [], [], [], None
        self.shifts = self.ext = None; self.ext_scale = 1.0; self.match = None; self._mhr = None; self.calib_err = None; self.measured = None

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
                raise UserError(f'{os.path.basename(self.paths[i])}: videoda insan bulunamadı.')
        return self.people

    def persons(self):
        """Chosen person per camera and whether each choice is certain: by hand where the user picked one, else by clothing colour."""
        p = self.settings['person']; hand = self.settings.get('persons') or []; out, sure = [p], [True]
        if not 0 <= p < len(self.people[0]['tracks']):
            raise UserError(f'Kişi {p + 1} yok: videoda {len(self.people[0]["tracks"])} kişi bulundu.')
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

    def wanted(self):
        """What the measurements depend on. Everything else is solved again within seconds."""
        s = self.settings; return [s['quality'], s['lens'], s['eq35'], s['person'], list(s.get('persons') or [])]

    def ready(self):
        """Measurements for the present settings exist: no need to run the networks again."""
        return len(self.raws) == len(self.paths) > 0 and self.measured == self.wanted()

    def estimate(self, an):
        """Seconds each quality would take on this computer, leaving out what an earlier run has already measured."""
        persons = self.persons()[0]; out = {}
        if min(persons) < 0:
            return out                                                  # detect() explains it
        deep, light = an.speed(self.videos[0], self.people[0], persons[0], self.camera_matrix(0))
        for q in QUALITY:
            s = 0.0
            for i, v in enumerate(self.videos):
                n, k = an.left(v, self.people[i], persons[i], q, self.camera_matrix(i)); s += n * light[q] + k * deep
            out[q] = s
        return out

    def detect(self, an, persons=None, progress=None):
        raws = []; persons = persons or self.persons()[0]          # an earlier result stays valid until this one is complete
        if min(persons) < 0:
            raise UserError(f'Seçilen kişi {persons.index(min(persons)) + 1}. kamerada bulunamadı. O videoyu çıkarın ya da listeden o kamerayı açıp kişiyi elle seçin.')
        for i, v in enumerate(self.videos):
            p = persons[i]
            raws.append(an.analyze(v, self.people[i], p, self.settings['quality'], self.camera_matrix(i),
                                        (lambda f, e, i=i: progress((i + f) / len(self.videos), e + (len(self.videos) - 1 - i) * e / max(1 - f, .05) * 1.0)) if progress else None))
        self.raws = raws; self.motion = None; self.shifts = self.ext = self.match = None; self.measured = self.wanted()
        return self.raws

    def mhr(self):
        if self._mhr is None:
            from .solve import load_mhr
            self._mhr = load_mhr(self.models)
        return self._mhr

    def solve(self, progress=None):
        from .solve import solve, subject
        if self.ext is None:
            for i, r in enumerate(self.raws):
                if getattr(r, 'K0', None) is None and self.videos:       # projects of version 1.0 may hold an already adjusted lens
                    r.K0 = self.camera_matrix(i)
                if getattr(r, 'K0', None) is not None:
                    r.K = np.array(r.K0, float)
        rig = subject(self.mhr(), self.raws, self.options.get('height'))
        if len(self.raws) > 1 and self.ext is None and self.match != 'yok':
            from .multicam import calibrate
            if progress:
                progress(0.01, 'Kameralar eşleniyor')
            ms = self.settings['max_sync']
            try:
                self.shifts, self.ext, self.calib_err, self.match = calibrate(self.raws, rig, self.settings.get('shifts'), int(ms * self.raws[0].fps) if ms else None)
                self.ext_scale = rig.scale_applied
            except UserError:                                            # no common frames at all
                self.match = 'yok'
            if self.match == 'yok':                                      # joining different moments would ruin the motion: the first camera alone is better
                self.shifts = self.ext = None
                for r in self.raws:
                    r.K = np.array(getattr(r, 'K0', r.K), float)
        raws, ext = self.raws, self.ext
        if self.match == 'yok':
            raws = raws[:1]; rig = subject(self.mhr(), raws, self.options.get('height'))
        elif ext is not None and rig.scale_applied != self.ext_scale:    # a new body height scales the distances between the cameras too
            k = rig.scale_applied / self.ext_scale; self.ext = ext = [(R, t * k) for R, t in ext]; self.ext_scale = rig.scale_applied
        self.motion = solve(raws, self.mhr(), self.options, rig, ext, self.shifts, progress)
        return self.motion

    # -- project file ------------------------------------------------------------------------------------------
    def save(self, path):
        tmp = path + '.tmp'
        with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_STORED) as z:
            z.writestr('project.json', json.dumps(dict(version=2, match=self.match, ext_scale=self.ext_scale, measured=self.measured, videos=self.paths, settings=self.settings, options=self.options, shifts=self.shifts,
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
            t.match, t.ext_scale, t.measured = d.get('match'), d.get('ext_scale', 1.0), d.get('measured')
            if d['version'] < 2:
                t.ext = None; t.settings['max_sync'] = None; t.measured = t.wanted()
                if t.raws and 'motion.npz' not in names:
                    t.shifts = None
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
