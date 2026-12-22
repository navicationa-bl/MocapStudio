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

from .cli import main as cli  # noqa: E402

if len(sys.argv) > 1 and sys.argv[1] in ('yakala', 'indir', '-h', '--help'):
    sys.exit(cli())
from .ui.main import main  # noqa: E402
sys.exit(main())
