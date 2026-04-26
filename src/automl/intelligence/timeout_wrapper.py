"""Reliable subprocess timeout using signal.alarm (kernel-level).

This script wraps any command with a hard wall-clock timeout.
Unlike Python's subprocess.communicate(timeout=), this uses SIGALRM
which is delivered by the OS kernel and WILL fire regardless of
what the child process or Python threads are doing.

Usage:
    python timeout_wrapper.py <seconds> <command> [args...]

Exit codes:
    124 — timeout (same as GNU coreutils `timeout`)
    Otherwise — child's exit code
"""

import os
import signal
import subprocess
import sys


child = None


def _alarm_handler(signum, frame):
    """Kill the child process group on timeout."""
    global child
    if child is not None:
        try:
            os.killpg(os.getpgid(child.pid), signal.SIGKILL)
        except (ProcessLookupError, OSError):
            pass
        try:
            child.kill()
        except OSError:
            pass
    sys.exit(124)


def main():
    global child
    timeout_seconds = int(sys.argv[1])
    cmd = sys.argv[2:]

    # Set up the alarm — kernel will deliver SIGALRM after timeout_seconds
    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(timeout_seconds)

    # Run the child in its own process group for clean kill
    child = subprocess.Popen(
        cmd,
        stdin=sys.stdin,
        stdout=sys.stdout,
        stderr=sys.stderr,
        start_new_session=True,
    )
    child.wait()

    # Cancel the alarm — child finished in time
    signal.alarm(0)
    sys.exit(child.returncode)


if __name__ == "__main__":
    main()
