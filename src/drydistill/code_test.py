"""Judge generated programs using a separate, locked-down process per task."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile


def check(source, tests):
    child = Path(__file__).with_name("_isolated_python.py").resolve()
    with tempfile.TemporaryDirectory(prefix="dry-empty-") as root:
        try:
            done = subprocess.run(
                [sys.executable, "-I", "-S", str(child), root],
                timeout=8,
                env={"LANG": "C.UTF-8"},
                cwd=root,
                close_fds=True,
                input=json.dumps([source, tests]).encode(),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except subprocess.TimeoutExpired:
            return "timeout"
        if done.returncode in (1, 112):
            raise RuntimeError(
                "Runner could not enforce isolation: " + done.stderr.decode(errors="replace")[:300]
            )
        return {37: "pass", 21: "syntax", 22: "wrong", 23: "exception", -9: "timeout", -14: "timeout"}.get(
            done.returncode, "terminated"
        )
