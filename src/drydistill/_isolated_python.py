"""Minimal Linux runner for generated HumanEval and MBPP functions.

Run as a new interpreter only. After preloading pure computation modules,
discard all file descriptors, drop privileges inside an empty chroot, then
allow only a small set of process-local syscalls. Failure to isolate aborts
before the supplied source can be compiled.
"""

import ctypes
import json
import os
import resource
import signal
import sys

# Load standard modules before dropping filesystem access.
for dependency in (
    "array ast bisect calendar cmath collections.abc copy datetime decimal fractions "
    "functools hashlib heapq itertools math operator random re statistics string "
    "time typing unicodedata encodings.unicode_escape"
).split():
    __import__(dependency)


def isolate(empty_dir):
    sec = ctypes.CDLL("libseccomp.so.2")
    sec.seccomp_init.restype = ctypes.c_void_p
    sec.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    sec.seccomp_load.argtypes = [ctypes.c_void_p]
    sec.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    allow = 0x7FFF0000
    ctx = sec.seccomp_init(0x00050001)  # EPERM for everything else
    if not ctx:
        raise RuntimeError("no seccomp context")
    for name in (
        "exit exit_group brk mmap munmap mremap mprotect madvise futex "
        "rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack "
        "clock_gettime clock_getres gettimeofday getrandom getpid gettid getuid getgid geteuid getegid sched_yield"
    ).split():
        num = sec.seccomp_syscall_resolve_name(name.encode())
        if num >= 0 and sec.seccomp_rule_add(ctx, allow, num, 0) != 0:
            raise RuntimeError("seccomp rule failed")
    if os.geteuid() != 0 or os.listdir(empty_dir):
        raise RuntimeError("need an empty jail and authority to drop privileges")
    os.chdir(empty_dir)
    os.chroot(".")
    os.chdir("/")
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)
    if os.getuid() != 65534 or os.getgid() != 65534:
        raise RuntimeError("privilege drop failed")
    for key, cap in (
        (resource.RLIMIT_CPU, 3),
        (resource.RLIMIT_AS, 512 * 1024**2),
        (resource.RLIMIT_FSIZE, 0),
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_NPROC, 0),
    ):
        resource.setrlimit(key, (cap, cap))
    signal.alarm(5)
    os.closerange(0, 1 << 20)
    if sec.seccomp_load(ctx) != 0:
        os._exit(112)


def main():
    code, tests = json.load(sys.stdin)
    isolate(sys.argv[1])
    end = os._exit
    try:
        ns = {"__name__": "candidate"}
        exec(compile(code, "candidate", "exec"), ns)
        for test in tests:
            exec(compile(test, "check", "exec"), ns)
    except SyntaxError:
        end(21)
    except AssertionError:
        end(22)
    except BaseException:
        end(23)
    end(37)


if __name__ == "__main__":
    main()
