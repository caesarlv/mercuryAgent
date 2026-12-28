#!/usr/bin/env bash
# 本地开发连接云端 ECS 中间件/数据库的 SSH 隧道。
# 云端 MySQL/Milvus/Neo4j 仅绑定 ECS 回环地址，本地 .env 统一指向 127.0.0.1，
# 由本脚本把本地端口转发到云端。本地 .env 无需再改地址。
#
# 用法：bash deploy/tunnel-cloud.sh   # 前台运行，Ctrl-C 断开
# 主机在 ~/.ssh/config 的 mercury-ecs 条目配置，可用 MERCURY_ECS_HOST 覆盖。
set -euo pipefail

ECS_HOST="${MERCURY_ECS_HOST:-mercury-ecs}"

exec ssh -NT \
  -o ExitOnForwardFailure=yes \
  "$ECS_HOST" \
  -L 127.0.0.1:18000:127.0.0.1:8000 \
  -L 127.0.0.1:13306:127.0.0.1:13306 \
  -L 127.0.0.1:19530:127.0.0.1:19530 \
  -L 127.0.0.1:9091:127.0.0.1:9091 \
  -L 127.0.0.1:7687:127.0.0.1:7687 \
  -L 127.0.0.1:7474:127.0.0.1:7474
