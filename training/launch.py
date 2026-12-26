"""Container entry point: run train.py as a child process, forward SIGTERM, return its exit code.

As PID 1 a process is shielded from some signals, so training runs one level down.
"""
import signal
import subprocess
import sys
from pathlib import Path


def main() -> int:
    child = subprocess.Popen([sys.executable, str(Path(__file__).with_name("train.py"))])
    signal.signal(signal.SIGTERM, lambda *_: child.send_signal(signal.SIGTERM))
    code = child.wait()
    return code if code >= 0 else 128 - code  # shell convention: 137 after SIGKILL


if __name__ == "__main__":
    sys.exit(main())
