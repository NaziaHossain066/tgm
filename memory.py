"""Process memory readings from /proc, in MB."""

import ctypes
import gc
import os
import threading
import time

KEYS = ('VmRSS', 'RssAnon', 'RssFile', 'VmHWM')

# glibc is opened once; without it (e.g. macOS) clean() only runs gc.collect()
try:
    _libc = ctypes.CDLL('libc.so.6')
except OSError:
    _libc = None

MALLOC_TRIM_AVAILABLE = _libc is not None


def read_mem():
    # Fields read from /proc/self/status (converted to MB)
    s = {}
    with open('/proc/self/status') as f:
        for line in f:
            key, _, value = line.partition(':')
            if key in KEYS:
                s[key] = int(value.split()[0]) / 1024
    return {
        'rss_mb': s['VmRSS'],
        'anon_mb': s['RssAnon'],
        'file_mb': s['RssFile'],
        'peak_mb': s['VmHWM'],
    }


def reset_peak():
    # Make VmHWM start again from the current memory
    with open('/proc/self/clear_refs', 'w') as f:
        f.write('5')


def clean():
    # Free unused Python objects, then return free heap memory to the OS
    gc.collect()
    if _libc is not None:
        return bool(_libc.malloc_trim(0))
    return False


def has_children():
    # True if this process has started child processes (e.g. DataLoader workers)
    pid = os.getpid()
    try:
        with open(f'/proc/{pid}/task/{pid}/children') as f:
            return bool(f.read().strip())
    except OSError:
        return False


class Sampler(threading.Thread):
    """Reads memory every `interval` seconds and keeps time, phase, anon memory, file memory."""

    def __init__(self, interval=0.5):
        super().__init__(daemon=True)
        self.interval = interval
        self.phase = 'load'
        self.rows = []
        self.children_seen = False
        self._stop_event = threading.Event()
        self._t0 = time.perf_counter()

    def run(self):
        while not self._stop_event.is_set():
            m = read_mem()
            t = time.perf_counter() - self._t0
            self.rows.append((round(t, 3), self.phase, m['anon_mb'], m['file_mb']))
            if not self.children_seen and has_children():
                self.children_seen = True
            self._stop_event.wait(self.interval)

    def stop(self):
        self._stop_event.set()
        self.join()
