import os
import sys


def _log_file():
    """Started without a console (pythonw) there is no stdout at all; libraries that print would crash. Everything goes to one small log."""
    base = os.path.join(os.environ.get('LOCALAPPDATA') or os.path.expanduser('~'), 'MocapStudio')
    try:
        os.makedirs(base, exist_ok=True); p = os.path.join(base, 'gunluk.txt')
        return open(p, 'w' if os.path.exists(p) and os.path.getsize(p) > 2_000_000 else 'a', encoding='utf-8', errors='replace', buffering=1)
    except OSError:
        return open(os.devnull, 'w')


if sys.stdout is None or sys.stderr is None:
    _f = _log_file(); sys.stdout = sys.stdout or _f; sys.stderr = sys.stderr or _f

if len(sys.argv) > 1 and sys.argv[1] in ('yakala', 'indir', '-h', '--help'):
    from .cli import main as cli
    sys.exit(cli())
from . import update  # noqa: E402
if update.at_start():                                                   # other program files are in place now: forget the loaded ones and begin again
    import importlib
    import runpy
    for _k in [k for k in sys.modules if k == 'mocapstudio' or k.startswith('mocapstudio.')]:
        del sys.modules[_k]
    importlib.invalidate_caches(); runpy.run_module('mocapstudio', run_name='__main__', alter_sys=True); sys.exit()
from .ui.main import main  # noqa: E402
sys.exit(main())
