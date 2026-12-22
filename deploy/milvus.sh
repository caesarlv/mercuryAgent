#!/usr/bin/env bash
# macOS: start a loopback-only, single-node Milvus for mercuryAgent.
set -euo pipefail
# IDE 启动时可能没有加载 Homebrew 的 shell 配置。
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin"
cd "$(dirname "$0")"
profile=mercury
name=mercury-milvus
image=milvusdb/milvus:v2.6.27
docker_cmd=(docker --context "colima-$profile")

if ! colima status --profile "$profile" >/dev/null 2>&1; then
    if [[ -f "$HOME/.colima/$profile/colima.yaml" ]]; then
        colima start --profile "$profile" --activate=false
    else
        colima start --profile "$profile" --activate=false --vm-type vz \
            --cpus 4 --memory 8 --disk 32 --runtime docker --mount none
    fi
fi
if ! "${docker_cmd[@]}" container inspect "$name" >/dev/null 2>&1; then
    "${docker_cmd[@]}" create --name "$name" --restart unless-stopped \
        -e ETCD_USE_EMBED=true -e ETCD_DATA_DIR=/var/lib/milvus/etcd \
        -e ETCD_CONFIG_PATH=/milvus/configs/embedEtcd.yaml \
        -e COMMON_STORAGETYPE=local -e DEPLOY_MODE=STANDALONE \
        -v mercury-milvus-data:/var/lib/milvus \
        -p 127.0.0.1:19530:19530 -p 127.0.0.1:9091:9091 \
        --log-opt max-size=20m --log-opt max-file=3 \
        --health-cmd='curl -fsS http://127.0.0.1:9091/healthz' \
        --health-interval=15s --health-start-period=90s --health-timeout=5s \
        "$image" milvus run standalone
fi
if [[ "$("${docker_cmd[@]}" inspect -f '{{.State.Running}}' "$name")" != true ]]; then
    "${docker_cmd[@]}" cp milvus/embedEtcd.yaml "$name:/milvus/configs/embedEtcd.yaml"
    "${docker_cmd[@]}" start "$name"
fi

milvus_api() {
    curl --noproxy '*' -fs --max-time 4 -H 'Content-Type: application/json' \
        --data "$2" "http://127.0.0.1:19530/v2/vectordb/$1"
}

milvus_ready() {
    local result
    curl --noproxy '*' -fs --max-time 2 http://127.0.0.1:9091/healthz | grep -qi '^OK' || return 1
    # 重启后 /healthz 可能比集合先就绪。首次安装时由 Mem0 建集合。
    result=$(milvus_api collections/has '{"collectionName":"mercury_agent_memories"}') || return 1
    case "$result" in
        *'"has":false'*) return 0 ;;
        *'"has":true'*)
            milvus_api entities/query \
                '{"collectionName":"mercury_agent_memories","filter":"","outputFields":["count(*)"]}' \
                | grep -Fq '"count(*)":' ;;
        *) return 1 ;;
    esac
}

for ((n=0; n<90; n++)); do
    if milvus_ready; then
        echo "Milvus ready: http://127.0.0.1:19530"
        exit 0
    fi
    sleep 2
done
echo "Milvus 未就绪，请检查 docker --context colima-mercury logs --tail 50 $name" >&2
exit 1
