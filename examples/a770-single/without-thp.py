"""Disable transparent huge pages for the Strata server and its engine."""
import ctypes
import os
import sys

PR_SET_THP_DISABLE = 41
libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0):
    raise OSError(ctypes.get_errno(), "prctl(PR_SET_THP_DISABLE)")
os.execv(sys.argv[1], sys.argv[1:])
