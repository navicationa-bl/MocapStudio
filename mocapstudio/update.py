"""Automatic updates from the project's own GitHub repository. Standard library only: it runs before anything else is imported.

surum.json on the main branch names the newest version. If only program files changed, a small archive is fetched, verified (SHA-256), started once as a
test in a separate process and swapped in at the next start. If the bundled Python changed (RUNTIME), the full installer is fetched instead. A version
that does not reach its main window is rolled back at the following start and never offered again. Models, projects and settings are not touched.
"""
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

SOURCE = 'https://raw.githubusercontent.com/navicationa-bl/MocapStudio/main/'
RUNTIME = 1                                                             # raise when kurulum/gereksinimler.txt, the Python version or the launcher changes
ITEMS = ('mocapstudio', 'eklentiler', 'LISANSLAR', 'KILAVUZ.html', 'yakala.cmd')
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(BASE, 'guncelleme')
_lock = None


def source():
    return os.environ.get('MOCAP_GUNCELLEME', SOURCE)


def installed():
    """Only an installed Windows copy updates itself, never a source checkout."""
    return os.path.exists(os.path.join(BASE, 'MocapStudio.exe')) and os.path.isdir(os.path.join(BASE, 'python')) and os.access(BASE, os.W_OK)


def number(v):
    return tuple(int(x) for x in str(v).split('.'))


def state():
    try:
        with open(os.path.join(WORK, 'durum.json'), encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _write(**k):
    os.makedirs(WORK, exist_ok=True); p = os.path.join(WORK, 'durum.json')
    with open(p + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(k, f)
    os.replace(p + '.tmp', p)


def _open(name, timeout=30):
    from .engine.models import _context
    q = urllib.request.Request(source() + name, headers={'User-Agent': 'MocapStudio', 'Cache-Control': 'no-cache'})
    return urllib.request.urlopen(q, timeout=timeout, context=_context() if source().startswith('https') else None)


def check(current):
    """The manifest of a newer version, or None."""
    with _open('surum.json') as r:
        m = json.loads(r.read(1 << 20))
    return m if number(m['version']) > number(current) and m['version'] not in state().get('bad', []) else None


def _fetch(names, dst, size, sha, progress, cancelled):
    h = hashlib.sha256(); have = 0
    with open(dst, 'wb') as f:
        for n in names:
            with _open(n, 60) as r:
                for b in iter(lambda: r.read(1 << 18), b''):
                    if cancelled():
                        raise InterruptedError
                    f.write(b); h.update(b); have += len(b)
                    if have > size:
                        raise OSError('beklenenden büyük dosya')
                    progress(have / size)
    if have != size or h.hexdigest() != sha:
        os.remove(dst); raise OSError('güncelleme dosyası doğrulanamadı')


def prepare(m, progress=lambda f: None, cancelled=lambda: False):
    """Downloads and verifies. Returns ('program', version), applied at the next start, or ('kurulum', path of the installer)."""
    if m['runtime'] != RUNTIME:
        s = m['setup']; p = os.path.join(tempfile.gettempdir(), f'MocapStudio-Kurulum-{m["version"]}.exe'); _fetch(s['parts'], p, s['bytes'], s['sha256'], progress, cancelled); return 'kurulum', p
    old = state(); new = os.path.join(WORK, 'hazir')
    if old.get('state') == 'hazir' and old.get('version') == m['version']:
        return 'program', m['version']
    shutil.rmtree(new, ignore_errors=True); os.makedirs(WORK, exist_ok=True); z = os.path.join(WORK, 'indirilen.zip'); a = m['app']; _fetch([a['file']], z, a['bytes'], a['sha256'], progress, cancelled)
    with zipfile.ZipFile(z) as f:
        for n in f.namelist():
            if n.split('/')[0] not in ITEMS or '..' in n or ':' in n or '\\' in n or n.startswith('/'):
                raise OSError('güncelleme arşivinde beklenmeyen dosya: ' + n)
        f.extractall(new)
    os.remove(z); env = {**os.environ, 'PYTHONPATH': new, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONIOENCODING': 'utf-8'}
    r = subprocess.run([sys.executable, '-X', 'utf8', '-c', f'from mocapstudio import update; update.selfcheck({m["version"]!r})'], cwd=new, env=env, timeout=300, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if r.returncode:
        shutil.rmtree(new, ignore_errors=True); _write(bad=sorted({*old.get('bad', []), m['version']})); raise OSError('yeni sürüm denemede açılamadı:\n' + r.stdout.decode('utf-8', 'replace')[-800:])
    _write(state='hazir', version=m['version'], bad=old.get('bad', [])); return 'program', m['version']


def selfcheck(version):
    """Run by the old version inside the new files before they replace anything."""
    import mocapstudio
    assert mocapstudio.__version__ == version, mocapstudio.__version__
    assert os.path.dirname(os.path.abspath(mocapstudio.__file__)) == os.path.join(os.getcwd(), 'mocapstudio'), mocapstudio.__file__
    for k in ('ui.main', 'ui.view3d', 'cli', 'engine.sam3d', 'engine.facehand', 'engine.face', 'engine.pose2d', 'engine.multicam', 'export.fbx', 'export.gltf', 'export.bvh', 'export.facecsv'):
        importlib.import_module('mocapstudio.' + k)
    from .engine.models import manifest
    assert manifest()


def _alone():
    """True if no other window of this program is open. The lock is held until the process ends."""
    global _lock
    try:
        os.makedirs(WORK, exist_ok=True); _lock = open(os.path.join(WORK, 'kilit'), 'a+b')
        if os.name == 'nt':
            import msvcrt
            _lock.seek(0); msvcrt.locking(_lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _swap(src, keep):
    """Moves src/* over the program folder and the present files into keep. All or nothing."""
    shutil.rmtree(keep, ignore_errors=True); os.makedirs(keep); done = []
    try:
        for n in ITEMS:
            a, b, c = os.path.join(src, n), os.path.join(BASE, n), os.path.join(keep, n)
            if os.path.exists(a):
                if os.path.exists(b):
                    os.rename(b, c); done.append((c, b))
                os.rename(a, b); done.append((b, a))
    except OSError:
        for x, y in reversed(done):
            os.rename(x, y)
        raise


def at_start():
    """Applies a waiting update or takes back a broken one. True if the program files changed, so the caller has to load them again."""
    if not installed():
        return False
    s = state(); alone = _alone()
    if getattr(sys, 'mocap_updated', False):                             # second pass, now running the exchanged files
        return False
    try:
        if s.get('state') not in ('hazir', 'deneme') or not alone:
            return False
        from . import __version__
        if s['state'] == 'hazir':
            if number(s['version']) <= number(__version__):              # a newer installer came first
                shutil.rmtree(os.path.join(WORK, 'hazir'), ignore_errors=True); _write(bad=s.get('bad', [])); return False
            _write(state='deneme', version=s['version'], bad=s.get('bad', [])); _swap(os.path.join(WORK, 'hazir'), os.path.join(WORK, 'eski')); print('güncellendi:', __version__, '->', s['version']); sys.mocap_updated = True; return True
        old = os.path.join(WORK, 'eski'); _write(bad=sorted({*s.get('bad', []), s['version']}))
        if s['version'] == __version__ and os.path.isdir(os.path.join(old, 'mocapstudio')):
            _swap(old, os.path.join(WORK, 'bozuk')); shutil.rmtree(os.path.join(WORK, 'bozuk'), ignore_errors=True); print('geri alındı:', s['version']); sys.mocap_updated = True; return True
    except OSError as e:
        print('güncelleme uygulanamadı:', e)
        if s.get('state') == 'hazir':
            _write(**s)
    return False


def confirm():
    """The new version reached its main window: the old one is no longer needed."""
    s = state()
    if s.get('state') == 'deneme':
        _write(bad=s.get('bad', [])); [shutil.rmtree(os.path.join(WORK, x), ignore_errors=True) for x in ('eski', 'hazir')]


def restart(setup=None):
    """Starts the program again (or the installer, which knows the folder, waits for the end and starts it again) after this process has ended."""
    global _lock
    if _lock is not None:
        _lock.close(); _lock = None
    subprocess.Popen([setup, '/S', '/YENIDEN'] if setup else [os.path.join(BASE, 'MocapStudio.exe')], cwd=BASE, close_fds=True)
