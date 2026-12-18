"""Linux service supervisor, executed by file path with only the standard library.

Watch the owning *process*, not the thread that called Popen. No preexec_fn or
signal handlers are installed in the multithreaded Isaac/debugger process.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time


def main() -> int:
    owner_pid, command = int(sys.argv[1]), sys.argv[2:]
    if os.getpgrp() != os.getpid():
        raise RuntimeError("Managed services must have a dedicated process group")
    # If the owner exited before this launcher started, never start the worker.
    if os.getppid() != owner_pid:
        return 1

    def watch_owner():
        # getppid tracks process ownership even after the launching thread exits.
        # This also works with Conda builds that do not expose os.pidfd_open.
        while os.getppid() == owner_pid:
            time.sleep(.1)
        # SIGKILL also interrupts a worker stuck in native/CUDA initialization.
        os.killpg(os.getpgrp(), signal.SIGKILL)

    # ServiceManager sends TERM to the whole group. Stay alive to reap the
    # worker; the manager escalates to KILL if the worker ignores TERM.
    signal.signal(signal.SIGTERM, lambda *_: None)
    threading.Thread(target=watch_owner, name="service-owner", daemon=True).start()
    worker = subprocess.Popen(command, close_fds=True)
    code = worker.wait()
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    sys.exit(main())
