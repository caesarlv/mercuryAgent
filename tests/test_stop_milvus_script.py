"""用隔离的 HOME 和模拟 CLI 验证停止流程，不操作本机容器。"""

import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "deploy/stop-milvus.sh"


@pytest.fixture
def stop(tmp_path: Path):
    commands = {
        "colima": """
case "$*" in
    "list --json")
        [[ $scenario != list_error ]] || exit 1
        echo '{"name":"default","status":"Running"}'
        if [[ -f $HOME/off || $scenario = stopped ]]; then
            echo '{"name":"mercury","status":"Stopped"}'
        else
            echo '{"name":"mercury","status":"Running"}'
        fi ;;
    "stop --profile mercury")
        [[ $scenario != vm_error ]] || exit 1
        touch "$HOME/off" ;;
    *) exit 2 ;;
esac
""",
        "docker": """
[[ "$1" = --host && "$2" = "unix://$HOME/.colima/mercury/docker.sock" ]] || exit 2
shift 2
case "$*" in
    "container inspect "*' mercury-milvus')
        image=milvusdb/milvus:v2.6.27
        if [[ $scenario = unrelated ]]; then image=another:tag; fi
        echo "abc123 $image mercury-milvus-data" ;;
    "container stop --timeout -1 abc123") [[ $scenario != stop_error ]] ;;
    "ps --format "*)
        case "$scenario" in
            busy) echo other ;;
            restarted) echo mercury-milvus ;;
            ps_error) exit 1 ;;
        esac ;;
    *) exit 2 ;;
esac
""",
    }
    for name, script in commands.items():
        path = tmp_path / name
        path.write_text('#!/bin/bash\necho "$0 $*" >> "$HOME/log"\n' + script)
        path.chmod(0o700)

    def invoke(scenario="normal"):
        env = {"HOME": str(tmp_path), "PATH": f"{tmp_path}:/usr/bin:/bin", "scenario": scenario}
        return subprocess.run(["/bin/bash", SCRIPT], env=env, capture_output=True, text=True)

    return invoke


def test_stop_and_repeat(stop, tmp_path):
    for _ in range(2):
        result = stop()
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "stopped"
    log = (tmp_path / "log").read_text()
    assert log.count("container stop --timeout -1 abc123") == 1
    assert log.count("stop --profile mercury") == 1


def test_keep_vm_for_other_containers(stop, tmp_path):
    result = stop("busy")
    assert result.returncode == 0
    assert result.stdout.strip() == "container_stopped"
    assert "stop --profile" not in (tmp_path / "log").read_text()


@pytest.mark.parametrize(
    "scenario", ["list_error", "unrelated", "stop_error", "ps_error", "restarted", "vm_error"]
)
def test_fail_closed(stop, tmp_path, scenario):
    result = stop(scenario)
    assert result.returncode != 0
    assert not result.stdout
    log = (tmp_path / "log").read_text()
    if scenario != "vm_error":
        assert "stop --profile" not in log
    if scenario in {"list_error", "unrelated"}:
        assert "container stop" not in log
