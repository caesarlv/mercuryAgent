#!/usr/bin/env bash
# Install from checked, preloaded images. Existing volumes and containers are retained.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
test "$(uname -s)" = Linux
test -f .env
test -x .venv/bin/python
.venv/bin/python deploy/mysql.py
common=(--restart unless-stopped --log-opt max-size=20m --log-opt max-file=3)
if ! docker inspect --type container mercury-milvus >/dev/null 2>&1; then
  docker create --name mercury-milvus "${common[@]}" \
    -e ETCD_USE_EMBED=true -e ETCD_DATA_DIR=/var/lib/milvus/etcd \
    -e ETCD_CONFIG_PATH=/milvus/configs/embedEtcd.yaml \
    -e COMMON_STORAGETYPE=local -e DEPLOY_MODE=STANDALONE \
    -e OMP_NUM_THREADS=1 -e GOMAXPROCS=2 \
    -v mercury-milvus-data:/var/lib/milvus \
    -v "$PWD/deploy/milvus/embedEtcd.yaml:/milvus/configs/embedEtcd.yaml:ro" \
    -p 127.0.0.1:19530:19530 -p 127.0.0.1:9091:9091 \
    --health-cmd='curl -fsS http://127.0.0.1:9091/healthz' \
    --health-interval=15s --health-start-period=90s --health-timeout=5s \
    milvusdb/milvus:v2.6.27 milvus run standalone
fi
docker start mercury-milvus
if ! docker inspect --type container mercury-neo4j >/dev/null 2>&1; then
  NEO4J_AUTH="$(.venv/bin/python -c 'from dotenv import dotenv_values; print("neo4j/"+dotenv_values(".env")["NEO4J_PASSWORD"])')"
  export NEO4J_AUTH
  docker create --name mercury-neo4j "${common[@]}" --memory 2g \
    -e NEO4J_AUTH -e NEO4J_server_memory_heap_initial__size=256M \
    -e NEO4J_server_memory_heap_max__size=512M -e NEO4J_server_memory_pagecache_size=256M \
    -v mercury-neo4j-data:/data -p 127.0.0.1:7474:7474 -p 127.0.0.1:7687:7687 \
    neo4j:5-community
  unset NEO4J_AUTH
fi
docker start mercury-neo4j
for n in {1..90}; do
  if curl -fs --max-time 3 http://127.0.0.1:9091/healthz | grep -qi '^OK' &&
     curl -fs --max-time 3 http://127.0.0.1:7474 >/dev/null &&
     (echo > /dev/tcp/127.0.0.1/7687) 2>/dev/null; then
    echo "MySQL, Milvus and Neo4j ready on loopback"
    exit 0
  fi
  sleep 2
done
echo 'Database startup timeout' >&2
exit 1
