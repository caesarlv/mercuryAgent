#!/usr/bin/env bash
# macOS: start a loopback-only, single-node Neo4j for mercuryAgent's knowledge graph.
set -euo pipefail
# IDE 启动时可能没有加载 Homebrew 的 shell 配置。
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin"
cd "$(dirname "$0")"
profile=mercury
name=mercury-neo4j
image=neo4j:5-community
docker_cmd=(docker --context "colima-$profile")
# 已有数据卷的密码需要通过 Neo4j 修改。避免将口令写入命令行。
export NEO4J_AUTH="neo4j/${NEO4J_PASSWORD:-mercury-kg}"
bash ./colima.sh
if ! "${docker_cmd[@]}" container inspect "$name" >/dev/null 2>&1; then
    "${docker_cmd[@]}" create --name "$name" --restart unless-stopped \
        -e NEO4J_AUTH \
        -e NEO4J_server_memory_heap_initial__size=256M -e NEO4J_server_memory_heap_max__size=512M \
        -e NEO4J_server_memory_pagecache_size=256M \
        -v mercury-neo4j-data:/data \
        -p 127.0.0.1:7474:7474 -p 127.0.0.1:7687:7687 \
        --memory 2g \
        --log-opt max-size=20m --log-opt max-file=3 \
        "$image"
fi
if [[ "$("${docker_cmd[@]}" inspect -f '{{.State.Running}}' "$name")" != true ]]; then
    "${docker_cmd[@]}" start "$name"
fi

# Neo4j 首次初始化要建系统库，7474 HTTP 先通，7687 Bolt 随后可连。
for ((n=0; n<60; n++)); do
    if curl --noproxy '*' -fs --max-time 2 http://127.0.0.1:7474 >/dev/null 2>&1 \
        && nc -z 127.0.0.1 7687 >/dev/null 2>&1; then
        echo "Neo4j ready: http://127.0.0.1:7474 (bolt://127.0.0.1:7687)"
        exit 0
    fi
    sleep 2
done
echo "Neo4j 未就绪，请检查 docker --context colima-mercury logs --tail 50 $name" >&2
exit 1
