"""Minimal Windows shim: PyKeOps imports fcntl unconditionally on all platforms.

Only used to satisfy the import in pykeops.common.utils; no locking is performed
by this local training setup.
"""
LOCK_EX = 2
LOCK_NB = 4
LOCK_UN = 8


def flock(fd, operation):
    return None


def lockf(fd, operation, length=0, start=0, whence=0):
    return None
