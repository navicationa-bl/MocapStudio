"""Model files and ONNX Runtime sessions."""
import os
import numpy as np
import onnxruntime as ort

ort.set_default_logger_severity(3)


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


def session_factory(device='auto', threads=0):
    """Returns make(path) -> InferenceSession on the best available device, falling back to CPU per model."""
    dev = available_devices()[0] if device == 'auto' else device

    def cpu_options():
        so = ort.SessionOptions(); so.log_severity_level = 3
        if threads:
            so.intra_op_num_threads = threads
        return so

    def make(path, force_cpu=False):
        so = cpu_options()
        prov = ['CPUExecutionProvider']
        if not force_cpu:
            if dev == 'cuda':
                prov = [('CUDAExecutionProvider', {'cudnn_conv_algo_search': 'HEURISTIC'})] + prov
            elif dev == 'directml':
                so.enable_mem_pattern = False
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                prov = ['DmlExecutionProvider'] + prov
            elif dev == 'coreml':
                prov = ['CoreMLExecutionProvider'] + prov
        try:
            r = ort.InferenceSession(path, so, providers=prov)
            return r if len(prov) == 1 else Guarded(r, lambda: ort.InferenceSession(path, cpu_options(), providers=['CPUExecutionProvider']))
        except Exception as e:
            if len(prov) == 1:
                raise
            print('ekran kartında açılamadı, işlemciye geçildi:', os.path.basename(path), str(e)[:300])
            return ort.InferenceSession(path, cpu_options(), providers=['CPUExecutionProvider'])
    make.device = dev
    return make


def check_file(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f'Model dosyası eksik: {path}')
    return path
