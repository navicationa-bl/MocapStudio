"""First-run download of the neural networks with resume and SHA-256 verification."""
import hashlib
import json
import os
import shutil
import ssl
import time
import urllib.error
import urllib.request
import zipfile
from .facehand import DATA


def default_dir():
    e = os.environ.get('MOCAP_MODELS')
    if e:
        return e
    if os.name == 'nt':
        return os.path.join(os.environ.get('LOCALAPPDATA', os.path.expanduser('~')), 'MocapStudio', 'modeller')
    return os.path.join(os.path.expanduser('~'), '.local', 'share', 'MocapStudio', 'modeller')


def manifest():
    with open(os.path.join(DATA, 'models.json'), encoding='utf-8') as f:
        return json.load(f)


def missing(folder):
    out = []
    for m in manifest():
        p = os.path.join(folder, *m['path'].split('/')); size = m.get('member_bytes', m['bytes'])
        if not os.path.exists(p) or os.path.getsize(p) != size:
            out.append(m)
    return out


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _context():
    c = ssl.create_default_context()
    try:
        import certifi
        c.load_verify_locations(certifi.where())
    except Exception:
        pass
    return c


def download(folder, progress=None, cancelled=lambda: False, items=None):
    """progress(done_bytes, total_bytes, name). Raises on checksum mismatch; partially downloaded files are resumed."""
    items = missing(folder) if items is None else items; total = sum(m['bytes'] for m in items); done = 0; ctx = _context()
    os.makedirs(folder, exist_ok=True)
    if shutil.disk_usage(folder).free < total * 2 + (1 << 28):
        raise OSError('Diskte yeterli boş yer yok (yaklaşık %.1f GB gerekli).' % (total * 2 / 1e9 + .3))
    for m in items:
        dst = os.path.join(folder, *m['path'].split('/')); os.makedirs(os.path.dirname(dst), exist_ok=True); part = dst + '.indiriliyor'
        for attempt in range(12):
            have = os.path.getsize(part) if os.path.exists(part) else 0
            if have > m['bytes']:
                os.remove(part); have = 0
            try:
                if have < m['bytes']:
                    q = urllib.request.Request(m['url'], headers={'User-Agent': 'MocapStudio', **({'Range': f'bytes={have}-'} if have else {})})
                    with urllib.request.urlopen(q, timeout=60, context=ctx) as r, open(part, 'ab' if have and r.status == 206 else 'wb') as f:
                        have = have if r.status == 206 else 0
                        while True:
                            if cancelled():
                                raise InterruptedError
                            b = r.read(1 << 18)
                            if not b:
                                break
                            f.write(b); have += len(b)
                            if progress:
                                progress(done + have, total, m['path'])
                if os.path.getsize(part) < m['bytes']:
                    raise OSError('bağlantı kesildi')
                if sha256(part) != m['sha256']:
                    os.remove(part)
                    raise OSError('dosya doğrulanamadı: ' + m['path'])
                break
            except InterruptedError:
                raise
            except (OSError, urllib.error.URLError) as e:
                busy = getattr(e, 'code', 0) in (429, 503)                # the server limits requests for a few minutes: be patient
                if attempt == 11 or (attempt >= 5 and not busy):
                    raise OSError(f"{m['path']} indirilemedi: {e}") from e
                hint = str(e.headers.get('Retry-After') or '') if busy and e.headers else ''
                until = time.time() + (min(max(int(hint) if hint.isdigit() else 0, 20 + 10 * attempt), 300) if busy else 2 * 2 ** attempt)
                while time.time() < until:
                    if cancelled():
                        raise InterruptedError
                    if progress and busy:
                        progress(done + have, total, f'sunucu yoğun, {until - time.time():.0f} sn sonra sürecek')
                    time.sleep(.25)
        if 'member' in m:
            with zipfile.ZipFile(part) as z, z.open(m['member']) as a, open(dst + '.ac', 'wb') as b:
                shutil.copyfileobj(a, b, 1 << 20)
            if sha256(dst + '.ac') != m['member_sha256']:
                raise OSError('arşiv içeriği doğrulanamadı: ' + m['path'])
            os.replace(dst + '.ac', dst); os.remove(part)
        else:
            os.replace(part, dst)
        done += m['bytes']
