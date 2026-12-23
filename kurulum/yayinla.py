"""Prepares a release for the main branch: python kurulum/yayinla.py "what is new" [MocapStudio-Kurulum.exe]

Always writes guncelleme/MocapStudio-<version>.zip and surum.json, which installed copies look for. With an installer also renews kurulum-parcalari and the
size and checksum in KUR.cmd; that is needed when RUNTIME in mocapstudio/update.py was raised, otherwise installed copies only need the small archive.
"""
import glob
import hashlib
import json
import os
import re
import sys
import zipfile

A = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); PART = 38_000_000; REPO = 'kurulum-parcalari/MocapStudio-Kurulum.exe'


def const(path, name):
    with open(os.path.join(A, path), encoding='utf-8') as f:
        return re.search(rf"^{name} = '?([^'\s]+)", f.read(), re.M)[1]


def main(notes, setup=None):
    v, runtime = const('mocapstudio/__init__.py', '__version__'), int(const('mocapstudio/update.py', 'RUNTIME')); old = {}
    if os.path.exists(os.path.join(A, 'surum.json')):
        with open(os.path.join(A, 'surum.json'), encoding='utf-8') as f:
            old = json.load(f)
        if old['runtime'] != runtime and not setup:
            sys.exit('RUNTIME değişti: kurulum dosyası da gerekli')
    d = os.path.join(A, 'guncelleme'); os.makedirs(d, exist_ok=True); [os.remove(p) for p in glob.glob(os.path.join(d, 'MocapStudio-*.zip'))]
    z = f'guncelleme/MocapStudio-{v}.zip'
    with zipfile.ZipFile(os.path.join(A, z), 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as f:
        for top in ('mocapstudio', 'eklentiler', 'LISANSLAR', 'KILAVUZ.html', 'yakala.cmd'):
            p = os.path.join(A, 'kurulum' if top == 'yakala.cmd' else '', top)
            files = [p] if os.path.isfile(p) else sorted(os.path.join(r, x) for r, _, fs in os.walk(p) if '__pycache__' not in r for x in fs if not x.endswith('.pyc'))
            for x in files:
                i = zipfile.ZipInfo(top + x[len(p):].replace(os.sep, '/'), (2026, 1, 1, 0, 0, 0)); i.compress_type = zipfile.ZIP_DEFLATED
                with open(x, 'rb') as h:
                    b = h.read()
                if top == 'yakala.cmd':
                    b = b.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
                f.writestr(i, b)
    with open(os.path.join(A, z), 'rb') as f:
        b = f.read()
    m = dict(version=v, runtime=runtime, notes=notes, app=dict(file=z, bytes=len(b), sha256=hashlib.sha256(b).hexdigest()), setup=old.get('setup'))
    if setup:
        with open(setup, 'rb') as f:
            b = f.read()
        [os.remove(p) for p in glob.glob(os.path.join(A, REPO + '.*'))]; n = [f'{REPO}.{i // PART + 1:03d}' for i in range(0, len(b), PART)]
        for i, p in enumerate(n):
            with open(os.path.join(A, p), 'wb') as f:
                f.write(b[i * PART:(i + 1) * PART])
        m['setup'] = dict(parts=n, bytes=len(b), sha256=hashlib.sha256(b).hexdigest()); k = os.path.join(A, 'KUR.cmd')
        with open(k, 'rb') as f:
            s = f.read().decode('ascii')
        s = re.sub(r'(set "SIZE=)\d+', rf'\g<1>{len(b)}', s); s = re.sub(r'(set "SHA=)[0-9a-f]+', rf'\g<1>{m["setup"]["sha256"]}', s); s = re.sub(r'for %%N in \([\d ]+\)', 'for %%N in (' + ' '.join(p[-3:] for p in n) + ')', s)
        s = re.sub(r'copy /b .* "%OUT%"', 'copy /b ' + '+'.join(f'"%P%.{p[-3:]}"' for p in n).replace('\\', '\\\\') + ' "%OUT%"', s)
        with open(k, 'wb') as f:
            f.write(s.encode('ascii'))
    with open(os.path.join(A, 'surum.json'), 'w', encoding='utf-8') as f:
        json.dump(m, f, ensure_ascii=False, indent=1); f.write('\n')
    print('hazır:', v, m['app'], m['setup'])


if __name__ == '__main__':
    main(*sys.argv[1:])
