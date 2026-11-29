"""Python execution with the system's unshare/mount/chroot isolation.

Only the task workspace and Python runtime dependencies are mounted. Submitted
code runs after chroot, with capabilities dropped and host descriptors closed.
No added sandbox executable or unrestricted execution fallback is used.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

from .exec_bash import format_observation

EXEC_PYTHON_SCHEMA = {
    "type": "function",
    "function": {
        "name": "execute_python",
        "description": (
            "Execute Python to compare input, reference answer, and actual output workbooks in a read-only workspace. "
            "Each tasks/<trajectory_id>/ directory under /workspace contains input.xlsx (original input), "
            "answer.xlsx (reference answer), and output.xlsx (that run's actual output). "
            "output.xlsx is absent if that run produced no workbook. "
            "Use data_only=True for stored/cached values as read by the evaluator, "
            "and data_only=False for formula text; data_only=True does not calculate formulas. "
            "Each call is a fresh process; imports and variables do not persist. "
            "Print observations. Host project files and network access are unavailable."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "A complete Python script to inspect or compare the input, answer, and output workbooks.",
                },
            },
            "required": ["code"],
            "additionalProperties": False,
        },
    },
}

DEFAULT_TIMEOUT = 120


_NAMESPACE_BOOTSTRAP = r"""
import ctypes, errno, json, os, re, resource, sys, tempfile

config = json.load(sys.stdin)
libc = ctypes.CDLL(None, use_errno=True)
libc.mount.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
                       ctypes.c_ulong, ctypes.c_char_p]
libc.mount.restype = ctypes.c_int
libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
if libc.prctl(1, 9, 0, 0, 0):  # PID 1 dies if the unshare launcher dies
    raise OSError(ctypes.get_errno(), "cannot set parent-death signal")
MS_RDONLY, MS_NOSUID, MS_NODEV, MS_REMOUNT = 1, 2, 4, 32
MS_BIND, MS_REC, MS_PRIVATE = 4096, 16384, 1 << 18

def mount(source, target, fstype=None, flags=0, data=None):
    encode = lambda value: os.fsencode(value) if value is not None else None
    if libc.mount(encode(source), encode(target), encode(fstype), flags, encode(data)):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), target)

def inside(path):
    if not path.startswith("/") or ".." in path.split("/"):
        raise ValueError("invalid sandbox mount destination")
    return root + path

def bind(source, destination, readonly, device=False):
    target = inside(destination)
    if os.path.isdir(source):
        os.makedirs(target, exist_ok=True)
    else:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        open(target, "a").close()
    mount(source, target, flags=MS_BIND | MS_REC)
    # Recursive binds are required for locked inherited submounts. Apply the
    # same read-only policy to every submount, not just the directory's root.
    with open("/proc/self/mountinfo") as stream:
        mounted = [re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), line.split()[4])
                   for line in stream]
    targets = {p for p in mounted if p == target or p.startswith(target + "/")}
    for path in sorted(targets, key=len, reverse=True):
        flags = MS_BIND | MS_REMOUNT | MS_NOSUID
        if not device:
            flags |= MS_NODEV
        if readonly:
            flags |= MS_RDONLY
        current = os.statvfs(path).f_flag
        for attr, flag in (("ST_RDONLY", 1), ("ST_NOSUID", 2), ("ST_NODEV", 4),
                           ("ST_NOEXEC", 8), ("ST_SYNCHRONOUS", 16), ("ST_MANDLOCK", 64),
                           ("ST_NOATIME", 1024), ("ST_NODIRATIME", 2048),
                           ("ST_RELATIME", 1 << 21)):
            if current & getattr(os, attr, 0):
                flags |= flag
        mount(None, path, flags=flags)

# All mount operations occur in the new private mount namespace.
root = config["root"]
mount(None, "/", flags=MS_REC | MS_PRIVATE)
mount("tmpfs", root, "tmpfs", MS_NOSUID | MS_NODEV, "mode=755")
for source in config["runtime_dirs"]:
    bind(source, source, True)
for path, link in config["aliases"]:
    if link is None:
        bind(path, path, True)
    else:
        os.symlink(link, inside(path))
bind(config["workspace"], "/workspace", config["readonly"])
for source, destination in config["mounts"].items():
    bind(source, destination, True)
os.makedirs(inside("/tmp"))
mount("tmpfs", inside("/tmp"), "tmpfs", MS_NOSUID | MS_NODEV, "mode=1777")
os.mkdir(inside("/tmp/home"))
for name in ("null", "zero", "random", "urandom"):
    bind("/dev/" + name, "/dev/" + name, False, device=True)
mount(None, root, flags=MS_REMOUNT | MS_RDONLY | MS_NOSUID | MS_NODEV)
os.chroot(root)
os.chdir("/workspace")

# Drop the user-namespace capabilities before any submitted code is run.
if libc.prctl(38, 1, 0, 0, 0):  # PR_SET_NO_NEW_PRIVS
    raise OSError(ctypes.get_errno(), "cannot set no_new_privs")
for cap in range(64):
    if libc.prctl(24, cap, 0, 0, 0) and ctypes.get_errno() != errno.EINVAL:
        raise OSError(ctypes.get_errno(), "cannot drop capability bounding set")

class CapHeader(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]

class CapData(ctypes.Structure):
    _fields_ = [("effective", ctypes.c_uint32), ("permitted", ctypes.c_uint32),
                ("inheritable", ctypes.c_uint32)]

header = CapHeader(0x20080522, 0)
data = (CapData * 2)()
if libc.capset(ctypes.byref(header), ctypes.byref(data)):
    raise OSError(ctypes.get_errno(), "cannot drop capabilities")

if not config["shell"]:
    with tempfile.TemporaryFile(dir="/tmp") as stream:
        stream.write(config["code"].encode("utf-8"))
        stream.flush()
        stream.seek(0)
        os.dup2(stream.fileno(), 0)
# Do not carry any host file descriptor into the submitted program.
limit = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
os.closerange(3, limit if limit != resource.RLIM_INFINITY else 1048576)
child = os.fork()
if child:
    _, status = os.waitpid(child, 0)
    code = os.waitstatus_to_exitcode(status)
    sys.exit(code if code >= 0 else 128 - code)
if config["shell"]:
    argv = ["/bin/bash", "-c", config["code"]]
else:
    argv = [config["python"], "-I", "-B", "-u", "-"]
os.execve(argv[0], argv, config["env"])
"""


class PythonExecutor:
    """Read-only task files plus runtime dependencies, enforced by namespaces."""

    def __init__(self, work_dir: str = ".", timeout: int = DEFAULT_TIMEOUT,
                 env_vars: dict | None = None, *, unshare_path: str | None = None):
        self.work_dir = str(Path(work_dir).resolve(strict=True))
        if not Path(self.work_dir).is_dir():
            raise ValueError("work_dir must be a directory")
        self.timeout = timeout
        candidate = unshare_path or os.environ.get("CODE2SKILL_UNSHARE") or "unshare"
        self._unshare = shutil.which(candidate)
        if not self._unshare:
            raise RuntimeError("Python isolation requires system unshare; unrestricted execution is disabled.")
        self._prefix = Path(sys.prefix).resolve()
        self._python_bin = str(self._prefix / "bin" / "python")
        self._env = {
            "PATH": str(self._prefix / "bin"), "HOME": "/tmp/home", "TMPDIR": "/tmp",
            "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1",
            "OPENBLAS_NUM_THREADS": "1", "MPLCONFIGDIR": "/tmp/matplotlib",
        }
        self._env.update(env_vars or {})
        self._shell = False
        self._workspace_read_only = True
        self._read_only_mounts = {}

    def _payload(self, code, root):
        runtime_dirs = [
            Path("/usr/lib"), Path("/usr/lib64"), Path("/usr/share/zoneinfo"),
            self._prefix / "lib", self._prefix / "lib64", self._prefix / "bin",
        ]
        aliases = [Path("/lib"), Path("/lib64")]
        if self._shell:
            runtime_dirs.extend([Path("/usr/bin"), Path("/usr/sbin")])
            aliases.extend([Path("/bin"), Path("/sbin")])
        return {
            "root": root, "workspace": self.work_dir, "readonly": self._workspace_read_only,
            "runtime_dirs": list(dict.fromkeys(str(p) for p in runtime_dirs if p.is_dir())),
            "aliases": [(str(p), os.readlink(p) if p.is_symlink() else None)
                        for p in aliases if p.is_symlink() or p.is_dir()],
            "mounts": self._read_only_mounts, "env": self._env, "shell": self._shell,
            "python": self._python_bin, "code": code,
        }

    def execute(self, code: str) -> str:
        if not isinstance(code, str) or not code.strip():
            return format_observation("code must be a non-empty script", -1)
        command = [
            self._unshare, "--user", "--map-root-user", "--mount", "--net",
            "--ipc", "--uts", "--pid", "--fork",
            self._python_bin, "-I", "-B", "-u", "-c", _NAMESPACE_BOOTSTRAP,
        ]
        try:
            with tempfile.TemporaryDirectory(prefix="python-sandbox-") as root:
                payload = json.dumps(self._payload(code, root))
                with subprocess.Popen(
                    command, env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace", start_new_session=True,
                ) as process:
                    try:
                        output, _ = process.communicate(input=payload, timeout=self.timeout)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        output, _ = process.communicate()
                        return format_observation(
                            f"{output}\nTimeoutError: python exceeded {self.timeout}s limit.", -1)
                    return format_observation(output, process.returncode)
        except Exception as exc:
            return format_observation(f"Python sandbox error: {exc}", -1)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
