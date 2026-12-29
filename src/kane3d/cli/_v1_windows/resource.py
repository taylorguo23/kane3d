"""Windows peak RSS adapter for the isolated v1 interpreter and its workers."""
from types import SimpleNamespace

import psutil

RUSAGE_SELF = 0


def getrusage(who):
    """Return the process peak working set in KiB, as on Linux."""
    if who != RUSAGE_SELF:
        raise ValueError("Only current-process memory is available")
    return SimpleNamespace(ru_maxrss=psutil.Process().memory_info().peak_wset / 1024)
