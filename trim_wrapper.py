"""Run another script with glibc's free heap memory returned to the OS every N batches.

Without it, the array backend on tgbl-comment (GPU) grows by ~3 GB every 200
training batches: glibc keeps freed memory instead of returning it, and the
run is killed at 60 GiB. The memory in use stays at ~6 GB; malloc_trim(0)
gives the freed part back.

DGDataLoader.__iter__ is wrapped for this run only: after every N-th batch it
calls malloc_trim(0). Nothing else changes; the script given is run as if
started directly, with its own arguments.

Usage:
    python bench/gpu_sensitivity/python/trim_wrapper.py --every N SCRIPT.py [args ...]

If the script's arguments contain `--out DIR`, DIR/trim.json records how many
trims ran and how long they took in total.
"""

import ctypes
import json
import os
import runpy
import sys
import time

from tgm.data import DGDataLoader

if len(sys.argv) < 4 or sys.argv[1] != '--every':
    sys.exit(__doc__)
EVERY = int(sys.argv[2])
script, script_args = sys.argv[3], sys.argv[4:]

_libc = ctypes.CDLL('libc.so.6')
_libc.malloc_trim.argtypes = [ctypes.c_size_t]
stats = {'every': EVERY, 'trims': 0, 'trim_s': 0.0, 'batches': 0}

_orig_iter = DGDataLoader.__iter__


def _trimmed_iter(self):
    for b in _orig_iter(self):
        stats['batches'] += 1
        if stats['batches'] % EVERY == 0:
            t0 = time.perf_counter()
            _libc.malloc_trim(0)
            stats['trim_s'] += time.perf_counter() - t0
            stats['trims'] += 1
        yield b


DGDataLoader.__iter__ = _trimmed_iter

out = None
if '--out' in script_args:
    i = script_args.index('--out')
    if i + 1 < len(script_args):
        out = script_args[i + 1]

# Run the script as if it were started directly
sys.argv = [script] + script_args
try:
    runpy.run_path(script, run_name='__main__')
finally:
    if out is not None:
        os.makedirs(out, exist_ok=True)
        stats['trim_s'] = round(stats['trim_s'], 2)
        with open(os.path.join(out, 'trim.json'), 'w') as f:
            json.dump(stats, f, indent=2)
