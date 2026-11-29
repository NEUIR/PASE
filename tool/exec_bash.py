"""
execute_bash_command tool — Docker container-isolated bash executor.

每个 task 一个独立 Docker 容器；该任务下每次 bash 命令都是一次独立的
`docker exec` 子进程，命令之间物理隔离 —— 一条命令引号/语法错误只会让那一次
exec 报错退出，不会污染后续命令。

设计参照 mini_swe_agent 的 DockerEnvironment：
- 容器跑 `sleep <container_timeout>`（默认 2h）作为兜底自杀：即使 cleanup
  没被调用，容器到点也会自己退出 + `--rm` 自动清理，不留僵尸容器。
- 每条命令 `docker exec -w <cwd> <容器> bash -lc <command>`，command 作为
  单个 argv 元素传给 bash，只解析一次；坏引号只让这次 exec 报错，不影响下条。
- 不跨命令保 cwd / env（agent 用绝对路径或在一条命令内 `cd X && ...`）。
- cleanup 非阻塞：后台 `&` 执行 `docker stop || rm -f`，`__del__` 不卡解释器。

隔离特性：
- 完整容器隔离（PID, Mount, Network namespace）
- 独立文件系统（镜像自带环境，workspace bind mount）
- 每条命令独立子进程，单条坏命令不会拖垮整个 task
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import uuid
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DOCKERFILE_DIR = _PROJECT_ROOT / "dockerfiles"

EXEC_BASH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "execute_bash_command",
        "description": (
            "Execute bash command. Each command runs in an independent process "
            "— directory changes and environment variables are NOT persistent between calls."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "A bash command with its arguments to be executed. It can modify the environment and files.",
                },
                "reason": {
                    "type": "string",
                    "description": "A reason why you are calling the tool. For example, 'to install openpyxl' or 'to read the spreadsheet'.",
                },
            },
            "required": ["command", "reason"],
        },
    },
}

DEFAULT_IMAGE = "codeskill-spreadsheet"
DEFAULT_TIMEOUT = 120
DEFAULT_CONTAINER_TIMEOUT = "2h"
"""容器最长存活时间（兜底自杀）。格式同 sleep 命令。即使 cleanup 没被调用，
容器到点也会自行退出 + --rm 清理，避免僵尸容器堆积。"""

_CONTAINER_CWD = "/data/workspace"


def _docker_cmd() -> list[str]:
    """返回 docker 命令。"""
    return ["docker"]


def _check_docker_available() -> bool:
    """检测 Docker daemon 是否可用。"""
    try:
        r = subprocess.run(
            _docker_cmd() + ["info"],
            capture_output=True, timeout=10
        )
        return r.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


def _ensure_image(image: str, pull: bool = False, platform: str | None = None):
    """如果镜像不存在：pull=True 时从 registry 拉取，否则从 dockerfiles/ 构建。"""
    docker = _docker_cmd()
    r = subprocess.run(
        docker + ["image", "inspect", image],
        capture_output=True, timeout=10
    )
    if r.returncode == 0:
        return

    if pull:
        print(f"[INFO] Docker 镜像 '{image}' 不存在，正在拉取...")
        cmd = docker + ["pull"]
        if platform:
            cmd += ["--platform", platform]
        cmd.append(image)
        r = subprocess.run(cmd, capture_output=False, timeout=1800)
        if r.returncode != 0:
            raise RuntimeError(f"docker pull '{image}' failed (rc={r.returncode})")
        print(f"[INFO] Docker 镜像 '{image}' 拉取完成")
        return

    dockerfile = _DOCKERFILE_DIR / "spreadsheet.Dockerfile"
    if not dockerfile.exists():
        raise RuntimeError(f"Docker image '{image}' not found, no Dockerfile at {dockerfile}")

    print(f"[INFO] Docker 镜像 '{image}' 不存在，正在自动构建...")
    r = subprocess.run(
        docker + ["build", "-t", image, "-f", str(dockerfile), str(_DOCKERFILE_DIR.parent)],
        capture_output=True, text=True, timeout=300
    )
    if r.returncode != 0:
        raise RuntimeError(f"Docker image build failed: {r.stderr[:500]}")
    print(f"[INFO] Docker 镜像 '{image}' 构建完成")


class DockerBashExecutor:
    """Manages a Docker container for executing bash commands.

    该任务下每次 `execute()` 都是一次独立的 `docker exec -w <cwd> <容器>
    bash -lc <command>` 子进程。命令之间物理隔离，单条坏命令（引号/语法错）
    只会让那一次 exec 报错退出，不会污染下一条。
    """

    def __init__(self, image: str = DEFAULT_IMAGE, work_dir: str = ".",
                 timeout: int = DEFAULT_TIMEOUT, env_vars: dict | None = None,
                 container_timeout: str = DEFAULT_CONTAINER_TIMEOUT,
                 cwd: str = _CONTAINER_CWD, bind_mount: bool = True,
                 pull: bool = False, platform: str | None = None):
        self.image = image
        self.work_dir = os.path.abspath(work_dir)
        self.timeout = timeout
        self.env_vars = env_vars or {}
        self.container_timeout = container_timeout
        self.cwd = cwd
        self.bind_mount = bind_mount
        self.pull = pull
        self.platform = platform
        self._container_id: str | None = None

        if self.bind_mount:
            os.makedirs(self.work_dir, exist_ok=True)

        if not _check_docker_available():
            raise RuntimeError("Docker is not available. Please ensure Docker daemon is running.")

        _ensure_image(self.image, pull=self.pull, platform=self.platform)
        self._start_container()

    def _start_container(self):
        """Start a detached Docker container with workspace bind mount.

        容器跑 `sleep <container_timeout>` 作为兜底自杀机制：即使 cleanup
        未被调用，容器到点也会自行退出，配合 `--rm` 自动清理。
        """
        name = f"codeskill-{uuid.uuid4().hex[:12]}"
        docker = _docker_cmd()
        cmd = docker + [
            "run", "-d", "--rm",
            "--name", name,
            "-w", self.cwd,
        ]
        if self.platform:
            cmd += ["--platform", self.platform]
        if self.bind_mount:
            cmd += ["-v", f"{self.work_dir}:{self.cwd}"]
        for k, v in self.env_vars.items():
            cmd.extend(["-e", f"{k}={v}"])
        cmd.extend([self.image, "sleep", self.container_timeout])

        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            raise RuntimeError(f"Failed to start container: {r.stderr.strip()}")
        self._container_id = r.stdout.strip()[:12]
        logger.info(f"Container started: {self._container_id}")

    def execute(self, command: str) -> dict:
        """Execute a bash command in the container (independent subprocess).

        每次都是一条独立的 `docker exec ... bash -lc <command>`，命令作为
        单个 argv 元素交给 bash 解析一次；坏引号只让本次 exec 报错退出。

        返回 {"output": str, "returncode": int}：
        - returncode: 命令退出码，0=成功，非0=失败，-1=超时/异常/容器未运行。
        - output: stdout+stderr 合并文本，无输出时为 "(no output)"。
        """
        if self._container_id is None:
            return {"output": "ERROR: Container is not running.", "returncode": -1}

        docker = _docker_cmd()
        cmd = docker + [
            "exec", "-w", self.cwd, self._container_id,
            "bash", "-lc", command,
        ]
        try:
            r = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired:
            return {"output": f"TimeoutError: command exceeded {self.timeout}s limit.", "returncode": -1}
        except Exception as e:
            return {"output": f"Error executing command: {e}", "returncode": -1}

        out = r.stdout or ""
        if r.stderr:
            out = (out + "\n" + r.stderr) if out else r.stderr
        out = out.rstrip()
        if not out:
            out = "(no output)"
        return {"output": out, "returncode": r.returncode}

    def close(self):
        """Remove the container (non-blocking).

        后台 `&` 执行 `docker stop || docker rm -f`，使 `__del__` / 任务结束时
        不阻塞解释器。容器起时就带 `--rm` + `sleep <timeout>`，即使这里没执行
        成功，容器到点也会自行退出清理。
        """
        cid = self._container_id
        self._container_id = None
        if cid is None:
            return
        docker = _docker_cmd()
        cmd = f"(timeout 60 {docker[0]} stop {cid} || {docker[0]} rm -f {cid}) >/dev/null 2>&1 &"
        try:
            subprocess.Popen(cmd, shell=True)
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        if getattr(self, '_container_id', None):
            self.close()


# ─── Subprocess 版本（无 Docker）─────────────────────────────────────────

def format_observation(output: str, returncode: int) -> str:
    return f"<returncode>{returncode}</returncode>\n<output>{output}</output>"


class BashExecutor:
    """Subprocess-based bash executor (no Docker).

    每次 execute(command) 都是一次独立的 `bash -c <command>` 子进程。
    命令在指定工作目录下运行，跨调用文件系统持久，但每次是全新进程。
    """

    def __init__(self, work_dir: str = ".", timeout: int = DEFAULT_TIMEOUT,
                 env_vars: dict | None = None, strict_workspace: bool = False):
        self.work_dir = os.path.abspath(work_dir)
        self.timeout = timeout
        self.env_vars = env_vars or {}
        self.strict_workspace = strict_workspace
        os.makedirs(self.work_dir, exist_ok=True)

        self._env = os.environ.copy()
        self._env.update(self.env_vars)

    # 非严格模式允许系统只读路径；严格 workspace 模式只放行 work_dir。
    _SYS_ALLOW = re.compile(r"^(/usr|/bin|/sbin|/lib6?|/etc|/opt|/proc|/sys|/dev|/tmp|/var/tmp)(/|$)")

    def _sandbox_guard(self, command: str) -> dict | None:
        """拒绝逃逸出任务工作目录的绝对路径 / 向上相对路径。

        背景: exec_bash 下模型会从 pip 输出学到宿主绝对路径并 `cd` 出去
        读写共享目录，造成并发任务互相污染。越界命令不执行，返回教导性
        observation 引导模型改用相对路径。

        strict_workspace=True 时不允许任何 workspace 外的绝对路径，也不允许
        `..` 路径段；普通模式保留原有的系统只读路径白名单。
        """
        parent_path = False
        try:
            tokens = shlex.split(command, posix=True)
        except ValueError:
            tokens = []
        for token in tokens:
            if ".." in Path(token).parts:
                parent_path = True
                break
        # Catch parent segments embedded inside quoted Python/shell snippets too.
        if re.search(r"(^|[\s'\"=:(,])\.\.(?:[/\\\s'\"=:)\],]|$)", command):
            parent_path = True

        if parent_path or re.search(r"(^|[;&|]\s*)cd\s+(\.\.?|/\S*)", command):
            reason = "cd to an absolute/parent path"
        else:
            bad = []
            for m in re.finditer(r"(?<![:\w/.])/(?:[A-Za-z0-9._~+-]+/?)+", command):
                p = m.group(0)
                if self.strict_workspace:
                    try:
                        inside = os.path.commonpath([self.work_dir, os.path.abspath(p)]) == self.work_dir
                    except ValueError:
                        inside = False
                    if inside:
                        continue
                elif p.startswith(self.work_dir) or self._SYS_ALLOW.match(p):
                    continue
                bad.append(p)
            if not bad:
                return None
            reason = f"absolute path(s) outside the working directory: {', '.join(bad[:3])}"
        return {"output":
            "SANDBOX_RESTRICTION: " + reason + " is not allowed. "
            "You are ALREADY inside your private working directory for this task. "
            "Use ONLY relative paths under the workspace and never use '..', absolute paths, or 'cd'.",
            "returncode": 126}

    # 用 bash -c 而非 -lc: login shell 会重读 profile，可能覆盖传入的 PATH
    def execute(self, command: str) -> dict:
        """Execute a bash command via subprocess. 返回 {"output","returncode"}。"""
        blocked = self._sandbox_guard(command)
        if blocked is not None:
            logger.warning(f"sandbox blocked: {command[:120]}")
            return blocked
        try:
            r = subprocess.run(
                ["bash", "-c", command],
                capture_output=True,
                text=True,
                timeout=self.timeout,
                cwd=self.work_dir,
                env=self._env,
            )
        except subprocess.TimeoutExpired:
            return {"output": f"TimeoutError: command exceeded {self.timeout}s limit.", "returncode": -1}
        except Exception as e:
            return {"output": f"Error executing command: {e}", "returncode": -1}

        out = r.stdout or ""
        if r.stderr:
            out = (out + "\n" + r.stderr) if out else r.stderr
        out = out.rstrip()
        if not out:
            out = "(no output)"
        return {"output": out, "returncode": r.returncode}

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass
