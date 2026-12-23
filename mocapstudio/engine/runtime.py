"""Model files and ONNX Runtime sessions."""
import gc
import json
import os
import time
import numpy as np
import onnxruntime as ort

ort.set_default_logger_severity(3)
LIGHT, DEEP = 'rtmwx.onnx', 'sam3d_vith/vith_backbone_fp16.onnx'                       # stand for the networks of their kind


def available_devices():
    p = ort.get_available_providers()
    out = []
    if 'CUDAExecutionProvider' in p:
        out.append('cuda')
    if 'DmlExecutionProvider' in p:
        out.append('directml')
    if 'CoreMLExecutionProvider' in p:
        out.append('coreml')
    return out + ['cpu']


class Guarded:
    """A session on the graphics card that moves to the CPU for good if the driver fails or returns invalid numbers."""

    def __init__(self, gpu, cpu):
        self.s, self.cpu, self.good, self.moved = gpu, cpu, 0, False
        self.get_inputs, self.get_outputs = gpu.get_inputs, gpu.get_outputs

    def get_providers(self):
        return self.s.get_providers()

    def run(self, names, feed, *a):
        if self.moved:
            return self.s.run(names, feed, *a)
        try:
            out = self.s.run(names, feed, *a); self.good += 1
            if self.good > 20 and self.good % 50 or all(np.isfinite(o).all() for o in out if isinstance(o, np.ndarray) and o.dtype.kind == 'f'):
                return out
        except Exception as e:
            print('ekran kartı hatası:', str(e)[:300])
            if self.good > 3 and 'memory' in str(e).lower():              # a full card is reported to the user, not hidden behind a crawl
                raise
        c = self.cpu(); out = c.run(names, feed, *a)                      # invalid input would fail here as well
        self.s, self.moved = c, True
        return out


def computer():
    """Names of the graphics cards and the memory in GB (total, free), for the log and to notice changed hardware."""
    cards, mem = [], (0.0, 0.0)
    if os.name == 'nt':
        try:
            import ctypes
            from ctypes import wintypes as t

            class Card(ctypes.Structure):
                _fields_ = [('cb', t.DWORD), ('name', t.WCHAR * 32), ('text', t.WCHAR * 128), ('flags', t.DWORD), ('id', t.WCHAR * 128), ('key', t.WCHAR * 128)]

            class Mem(ctypes.Structure):
                _fields_ = [('n', t.DWORD), ('load', t.DWORD)] + [(k, ctypes.c_ulonglong) for k in ('total', 'free', 'c', 'd', 'e', 'f', 'g')]
            for i in range(16):
                c = Card(); c.cb = ctypes.sizeof(c)
                if not ctypes.windll.user32.EnumDisplayDevicesW(None, i, ctypes.byref(c), 0):
                    break
                if c.text and c.text not in cards:
                    cards.append(c.text)
            m = Mem(); m.n = ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); mem = m.total / 2 ** 30, m.free / 2 ** 30
        except Exception as e:
            print('donanım okunamadı:', e)
    return cards, mem


def seconds(make, path, dev, runs=2):
    """Time of one run of a model on a device, the first run left out. None if the device cannot run it."""
    s = None
    try:
        s = make(path, dev); feed = {}; r = np.random.default_rng(0)
        for i in s.get_inputs():
            shape = [d if isinstance(d, int) and d > 0 else 1 for d in i.shape]; feed[i.name] = r.normal(0, 1, shape).astype(np.float16 if 'float16' in i.type else np.float32)
        best = None
        for k in range(runs + 1):
            t = time.perf_counter(); out = s.run(None, feed); t = time.perf_counter() - t
            if not all(np.isfinite(o).all() for o in out):
                return None
            best = t if k == 1 or best is None else min(best, t)
            if t > 20:                                                  # hopeless, no need to look again
                break
        return best
    except Exception as e:
        print('hız denemesi:', os.path.basename(path), dev, str(e)[:200]); return None
    finally:
        del s; gc.collect()


def race(open_, light, deep, gpu):
    """Which device runs the light networks and the large 3D network faster? A weak card loses against a good processor, and a card with little memory
    may win with the light networks only. Returns dict(light, deep, times, why)."""
    out = dict(light='cpu', deep='cpu', times={}, why='ekran kartı bu modelleri çalıştıramadı'); t = out['times']
    t['light_cpu'] = seconds(open_, light, 'cpu'); t['light_gpu'] = seconds(open_, light, gpu)
    if t['light_gpu'] is None:
        return out
    out['why'] = 'ekran kartı işlemciden yavaş'
    if t['light_cpu'] and t['light_gpu'] > 0.9 * t['light_cpu']:
        return out
    out['light'] = gpu; t['deep_gpu'] = seconds(open_, deep, gpu, 1)
    if t['deep_gpu'] is None:
        out['why'] = 'ekran kartının belleği 3B ağa yetmedi'; return out
    if not t['light_cpu'] or t['deep_gpu'] < 6 * t['light_cpu']:        # the large network needs about 18 times the work: clearly faster, no need to load it twice
        out['deep'], out['why'] = gpu, ''; return out
    t['deep_cpu'] = seconds(open_, deep, 'cpu', 1)
    if t['deep_cpu'] is None or t['deep_gpu'] < t['deep_cpu']:
        out['deep'], out['why'] = gpu, ''
    return out


def session_factory(device='auto', threads=0, memo=None, open_=None, found=None):
    """Returns make(path) -> InferenceSession. With 'auto' the graphics card and the processor are timed once per computer and the faster one is used.

    memo: file that keeps the result. open_ and found replace the real sessions and devices in tests."""
    found = found or available_devices(); gpu = found[0] if device == 'auto' else device

    def cpu_options():
        so = ort.SessionOptions(); so.log_severity_level = 3
        if threads:
            so.intra_op_num_threads = threads
        return so

    def plain(path, dev):
        so = cpu_options(); prov = ['CPUExecutionProvider']
        if dev == 'cuda':
            prov = [('CUDAExecutionProvider', {'cudnn_conv_algo_search': 'HEURISTIC'})] + prov
        elif dev == 'directml':
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            prov = ['DmlExecutionProvider'] + prov
        elif dev == 'coreml':
            prov = ['CoreMLExecutionProvider'] + prov
        s = ort.InferenceSession(path, so, providers=prov)
        if len(prov) > 1 and s.get_providers()[0] == 'CPUExecutionProvider':
            raise RuntimeError('ekran kartı açılamadı')
        return s
    open_ = open_ or plain

    def choose(folder):
        """Decides once, before the first model is opened."""
        if make.light is not None:
            return
        make.light = make.deep = make.device = gpu; make.why = '' if gpu != 'cpu' else 'ekran kartı bulunamadı'
        if device != 'auto' or gpu == 'cpu':
            return
        cards, mem = computer(); key = [cards, os.cpu_count(), ort.__version__, 1]; r = None
        try:
            with open(memo, encoding='utf-8') as f:
                r = json.load(f)
            r = r if r['key'] == key else None
        except (OSError, ValueError, KeyError, TypeError):
            pass
        if r is None:
            t = time.time(); r = race(open_, os.path.join(folder, LIGHT), os.path.join(folder, DEEP), gpu); r['key'] = key
            print('donanım:', cards, 'bellek GB: %.1f, boş %.1f' % mem, '| işlemci çekirdeği:', os.cpu_count(), '| süreler:', r['times'], '| seçim: hafif ağlar', r['light'], ', 3B ağ', r['deep'], f'({time.time() - t:.0f} sn)')
            if memo and r['times']['light_cpu']:
                try:
                    os.makedirs(os.path.dirname(memo), exist_ok=True)
                    with open(memo, 'w', encoding='utf-8') as f:
                        json.dump(r, f)
                except OSError:
                    pass
        make.light, make.deep, make.device, make.why = r['light'], r['deep'], r['deep'], r['why']

    def make(path):
        deep = os.path.basename(os.path.dirname(path)) == os.path.dirname(DEEP); choose(os.path.dirname(os.path.dirname(path)) if deep else os.path.dirname(path)); dev = make.deep if deep else make.light
        if dev == 'cpu':
            return open_(path, 'cpu')
        try:
            return Guarded(open_(path, dev), lambda: open_(path, 'cpu'))
        except Exception as e:
            print('ekran kartında açılamadı, işlemciye geçildi:', os.path.basename(path), str(e)[:300]); return open_(path, 'cpu')
    make.light = make.deep = None; make.device = gpu; make.why = ''
    return make


def check_file(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f'Model dosyası eksik: {path}')
    return path
