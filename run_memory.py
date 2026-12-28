import argparse
import csv
import datetime
import json
import os
import platform
import runpy
import socket
import sys
import time
from contextlib import contextmanager

from memory import MALLOC_TRIM_AVAILABLE, Sampler, clean, read_mem, reset_peak

from tgm.hooks.hook_manager import HookManager

parser = argparse.ArgumentParser()
parser.add_argument('--out', required=True, help='Folder for the output files')
parser.add_argument('--interval', type=float, default=0.5, help='Sampling interval (s)')
parser.add_argument('script', help='Example script to run')
args, script_args = parser.parse_known_args()
os.makedirs(args.out, exist_ok=True)

phases = []
sampler = Sampler(interval=args.interval)
started_at = datetime.datetime.now().isoformat(timespec='seconds')
t_start = time.perf_counter()


def total_ram_mb():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemTotal:'):
                return int(line.split()[1]) / 1024
    return None


def run_info():
    # Where and how the run happened, so results can be reproduced
    import numpy
    import torch

    return {
        'hostname': socket.gethostname(),
        'total_ram_mb': total_ram_mb(),
        'kernel': platform.release(),
        'python': platform.python_version(),
        'torch': torch.__version__,
        'numpy': numpy.__version__,
        'omp_num_threads': os.environ.get('OMP_NUM_THREADS'),
        'torch_threads': torch.get_num_threads(),
        'command': [args.script] + script_args,
        'started_at': started_at,
        'finished_at': datetime.datetime.now().isoformat(timespec='seconds'),
        'elapsed_s': round(time.perf_counter() - t_start, 1),
    }


def start_phase(name):
    # Same steps before every phase: clean, reset peak, read baseline, label samples
    clean()
    reset_peak()
    before = read_mem()
    sampler.phase = name
    return before


def end_phase(name, before):
    # Peak and end-state memory of the phase, plus how much it added over its baseline
    after = read_mem()
    phases.append(
        {
            'phase': name,
            'rss_start_mb': before['rss_mb'],
            'peak_mb': after['peak_mb'],
            'peak_minus_start_mb': after['peak_mb'] - before['rss_mb'],
            'anon_start_mb': before['anon_mb'],
            'anon_end_mb': after['anon_mb'],
            'file_start_mb': before['file_mb'],
            'file_end_mb': after['file_mb'],
        }
    )
    sampler.phase = 'other'


load_before = start_phase('load')
sampler.start()

original_activate = HookManager.activate


@contextmanager
def measured_activate(self, key):
    # The first activate ends the 'load' phase
    if not phases:
        end_phase('load', load_before)
    before = start_phase(key)
    with original_activate(self, key):
        yield
    end_phase(key, before)


HookManager.activate = measured_activate

# Run the script as if it were started directly
sys.argv = [args.script] + script_args
try:
    runpy.run_path(args.script, run_name='__main__')
finally:
    sampler.stop()
    with open(os.path.join(args.out, 'trace.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['time_s', 'phase', 'anon_mb', 'file_mb'])
        w.writerows(sampler.rows)
    with open(os.path.join(args.out, 'phases.json'), 'w') as f:
        json.dump(phases, f, indent=2)
    meta = {
        'malloc_trim_available': MALLOC_TRIM_AVAILABLE,
        'children_seen': sampler.children_seen,
        'interval_s': args.interval,
        **run_info(),
    }
    with open(os.path.join(args.out, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
