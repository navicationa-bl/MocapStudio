import os
# many small matrix products: threaded BLAS is ~80x slower here than a single thread
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
__version__ = '1.1.0'
