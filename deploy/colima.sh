#!/usr/bin/env bash
# 仅启动项目专用虚拟机，保留用户默认 Docker 上下文。
set -euo pipefail
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin"
profile=mercury
if ! colima status --profile "$profile" >/dev/null 2>&1; then
    if [[ -f "$HOME/.colima/$profile/colima.yaml" ]]; then
        colima start --profile "$profile" --activate=false
    else
        colima start --profile "$profile" --activate=false --vm-type vz \
            --cpus 4 --memory 8 --disk 32 --runtime docker --mount none
    fi
fi
