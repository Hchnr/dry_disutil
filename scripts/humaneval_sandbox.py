"""Run a Python benchmark candidate in a no-network, empty-root sandbox."""

import ast
import builtins
import contextlib
import ctypes
import errno
import importlib
import io
import json
import os
from pathlib import Path
import resource
import subprocess
import sys


MODULES = frozenset({
    "bisect", "collections", "copy", "decimal", "fractions", "functools", "heapq", "itertools",
    "math", "operator", "random", "re", "statistics", "string", "typing",
})
NAMES = (
    "__build_class__", "abs", "all", "any", "ascii", "bin", "bool", "bytes", "callable", "chr",
    "complex", "dict", "divmod", "enumerate", "filter", "float", "format", "frozenset", "hex",
    "int", "isinstance", "issubclass", "iter", "len", "list", "map", "max", "min", "next", "object",
    "oct", "ord", "pow", "print", "range", "repr", "reversed", "round", "set", "slice", "sorted",
    "str", "sum", "tuple", "zip", "ArithmeticError", "AssertionError", "Exception", "IndexError",
    "KeyError", "OverflowError", "RuntimeError", "StopIteration", "TypeError", "ValueError",
    "ZeroDivisionError",
)
ALLOWED_SYSCALLS = (
    "write", "close", "fstat", "brk", "mmap", "mremap", "mprotect", "munmap", "madvise",
    "rt_sigaction", "rt_sigprocmask", "rt_sigreturn", "sigaltstack", "clock_gettime",
    "getpid", "gettid", "futex", "exit", "exit_group",
)


def _check_tree(code):
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise PermissionError("private attributes are blocked")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise PermissionError("dunder names are blocked")
        if isinstance(node, ast.Import):
            if any(alias.name not in MODULES for alias in node.names):
                raise PermissionError("module is outside the import allowlist")
        if isinstance(node, ast.ImportFrom):
            if node.level or node.module not in MODULES or any(alias.name.startswith("_") for alias in node.names):
                raise PermissionError("import is outside the allowlist")
    return tree


def _lock_syscalls(seccomp):
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    force_errno = 0x00050000 | errno.EPERM
    allow = 0x7FFF0000
    context = seccomp.seccomp_init(force_errno)
    if not context:
        raise RuntimeError("Could not create seccomp context")
    try:
        for name in ALLOWED_SYSCALLS:
            number = seccomp.seccomp_syscall_resolve_name(name.encode())
            if number < 0 or seccomp.seccomp_rule_add(context, allow, number, 0):
                raise RuntimeError(f"Could not install seccomp rule {name}")
        if seccomp.seccomp_load(context):
            raise RuntimeError("Could not load seccomp filter")
    finally:
        seccomp.seccomp_release(context)


def _run(root):
    payload = json.load(sys.stdin)
    seccomp = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    tested = getattr(builtins, "__import__")
    for name in sorted(MODULES):
        importlib.import_module(name)

    def allow_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name not in MODULES or level or any(part.startswith("_") for part in fromlist or ()):
            raise ImportError(name)
        return tested(name, globals, locals, fromlist, level)

    small_builtins = {name: getattr(builtins, name) for name in NAMES}
    small_builtins["__import__"] = allow_import
    cpu = (2, 2)
    memory = (256 * 1024 * 1024, 256 * 1024 * 1024)
    resource.setrlimit(resource.RLIMIT_CPU, cpu)
    resource.setrlimit(resource.RLIMIT_AS, memory)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    empty = Path(root)
    if not empty.is_dir() or any(empty.iterdir()):
        raise ValueError("The execution root must be an empty directory")
    os.chroot(empty)
    os.chdir("/")
    _lock_syscalls(seccomp)
    try:
        code = compile(_check_tree(payload["code"]), "<candidate>", "exec")
        prelude = compile(payload["prompt"] + "\n    pass\n", "<official_prompt>", "exec")
        check = compile(payload["test"], "<official_test>", "exec")
        candidate = {"__builtins__": small_builtins, "__name__": "candidate"}
        testing = {"__builtins__": small_builtins, "__name__": "tests"}
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            exec(prelude, candidate)
            exec(prelude, testing)
            exec(code, candidate)
            exec(check, testing)
            testing["check"](candidate[payload["entry_point"]])
        state = "pass"
    except PermissionError:
        state = "blocked"
    except (SyntaxError, IndentationError):
        state = "syntax"
    except AssertionError:
        state = "failed"
    except BaseException:
        state = "error"
    print(state, flush=True)


def check_candidate(code, problem, empty_root):
    if not code:
        return "no_code"
    cmd = ["unshare", "--user", "--map-root-user", "--net", "--pid", "--fork", "--kill-child",
           "python3", "-I", "-B", str(Path(__file__).resolve()), str(empty_root.resolve())]
    data = {"code": code, "prompt": problem["prompt"], "test": problem["test"], "entry_point": problem["entry_point"]}
    try:
        run = subprocess.run(cmd, input=json.dumps(data), text=True, capture_output=True, timeout=6, env={"PATH": "/usr/bin:/bin"})
    except subprocess.TimeoutExpired:
        return "timeout"
    outcome = run.stdout.strip()
    if run.returncode == 0 and outcome in {"pass", "blocked", "syntax", "failed", "error"}:
        return outcome
    if "unshare:" in run.stderr or "seccomp" in run.stderr:
        raise RuntimeError(f"Sandbox initialization failed: {run.stderr.strip()}")
    return "error"


if __name__ == "__main__":
    _run(sys.argv[1])
