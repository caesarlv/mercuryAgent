#!/bin/bash
# 只关闭本机 mercury 专用环境，保留 Milvus 容器和数据卷。
set -euo pipefail
export PATH="${PATH:-/usr/bin:/bin}:/opt/homebrew/bin:/usr/local/bin"
unset COLIMA_HOME DOCKER_CONTEXT DOCKER_HOST

profile_status() {
    colima list --json | jq -er 'select(.name == "mercury") | .status'
}

status=$(profile_status)
case "$status" in
    Stopped) echo stopped; exit 0 ;;
    Running) ;;
    *) echo "无法确认 mercury 虚拟机状态。" >&2; exit 1 ;;
esac

# 固定本机套接字，避免用户切换 Docker context 后误停其他实例。
docker_cmd=(docker --host "unix://$HOME/.colima/mercury/docker.sock")
target=$("${docker_cmd[@]}" container inspect --format \
    '{{.Id}} {{.Config.Image}} {{range .Mounts}}{{if eq .Destination "/var/lib/milvus"}}{{.Name}}{{end}}{{end}}' \
    mercury-milvus)
read -r id image volume <<< "$target"
if [[ "$image" != milvusdb/milvus:* || "$volume" != mercury-milvus-data ]]; then
    echo "容器镜像或数据卷与 mercuryAgent 不匹配，已取消停止。" >&2
    exit 1
fi

# 按已核验的 ID 停止，等待正常退出，不在超时后强杀数据库。
"${docker_cmd[@]}" container stop --timeout -1 "$id" >/dev/null
running=$("${docker_cmd[@]}" ps --format '{{.Names}}')
if grep -Fxq mercury-milvus <<< "$running"; then
    echo "Milvus 仍在运行。" >&2
    exit 1
elif [[ -n "$running" ]]; then
    echo container_stopped
    exit 0
fi

colima stop --profile mercury >/dev/null
status=$(profile_status)
if [[ "$status" != Stopped ]]; then
    echo "Milvus 已停止，mercury 虚拟机尚未关闭。" >&2
    exit 1
fi
echo stopped
