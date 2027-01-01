# SPDX-License-Identifier: GPL-3.0-or-later

import ctypes
import os
import signal
import sys


def end_with_parent(parent_pid: int) -> None:
    """
    Lets the kernel end this process some seconds after its parent has died, however the parent died and whatever this
    process does then. A healthy child Serena ends earlier by itself, as its input ends; one whose GIL is held never
    notices. No-op on systems other than Linux, which do not tell a process of its parent's death.

    To be called by a process that its parent's main thread started, since Linux takes the end of the starting thread
    for the parent's death.

    :param parent_pid: the process ID of the parent
    """
    if sys.platform != "linux":
        return
    libc = ctypes.CDLL(None, use_errno=True)

    # No Python code can run while the GIL is held, a signal handler included. So the handler is the C function alarm()
    # itself: called with the signal's number (10 for SIGUSR1), it makes the kernel send SIGALRM after as many seconds,
    # which ends the process, as nothing handles it.
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    libc.signal.argtypes = [ctypes.c_int, ctypes.c_void_p]
    libc.signal.restype = ctypes.c_void_p
    libc.signal(signal.SIGUSR1, ctypes.cast(libc.alarm, ctypes.c_void_p))

    pr_set_pdeathsig = 1
    if libc.prctl(pr_set_pdeathsig, ctypes.c_ulong(signal.SIGUSR1)) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG) failed")

    # the parent may have died before the request
    if os.getppid() != parent_pid:
        sys.exit("The parent process is gone")
