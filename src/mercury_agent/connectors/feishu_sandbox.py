"""飞书 CLI 每次调用独享工作目录和临时目录。这里不限制绝对路径访问或网络。"""

import os
import shutil
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from tempfile import TemporaryDirectory


@dataclass(frozen=True, slots=True, repr=False)
class CLILaunch:
    """仅供 create_subprocess_exec 使用。参数和环境可能包含个人信息，不打印。"""

    argv: tuple[str, ...]
    cwd: str
    env: dict[str, str]


@contextmanager
def cli_workspace(command: str, args: Sequence[str]) -> Iterator[CLILaunch]:
    """覆盖子进程完整生命周期。调用方须在退出前等待子进程结束或取消并回收。"""
    # 先定位管理员配置的可执行文件。空路径、. 和相对目录均可能使 CLI
    # 或 npm 包装器从临时工作区加载同名程序。保留绝对目录供包装器查找 node。
    path = (
        os.pathsep.join(entry for entry in os.get_exec_path() if os.path.isabs(entry)) or os.defpath
    )
    executable = shutil.which(command, path=path)
    if not executable:
        raise FileNotFoundError("找不到飞书 CLI")
    argv = (os.path.abspath(executable), *args)
    help_only = (
        len(argv) == 1
        or argv[1] in {"help", "schema", "skills", "version"}
        or any(arg in {"-h", "--help", "--version"} for arg in argv[1:])
    )
    # TemporaryDirectory 创建 0700 目录。无需改变服务进程的 cwd、环境变量或用户目录。
    with TemporaryDirectory(prefix="mercury-feishu-") as directory:
        env = {"PATH": path, "TMPDIR": directory}
        if "LANG" in os.environ:
            env["LANG"] = os.environ["LANG"]
        if help_only:
            env["HOME"] = directory
        else:
            # 工具查询、授权检查沿用当前账号的 CLI 配置，调用方负责校验身份与 scope。
            for key in ("HOME", "LOGNAME", "USER"):
                if key in os.environ:
                    env[key] = os.environ[key]
        yield CLILaunch(argv=argv, cwd=directory, env=env)
