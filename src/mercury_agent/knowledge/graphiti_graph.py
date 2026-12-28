"""Graphiti 适配器：知识库图谱的写入、检索与清理。

Graphiti 的 API 全部是异步的，而索引线程和工具调用都是同步上下文；
适配器持有专用事件循环线程，所有入口都是同步方法。embedding 复用知识库的
Ark 多模态链路（多模态接口与标准 OpenAI embeddings 不兼容，需自定义 embedder）。
"""

import asyncio
import threading
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from graphiti_core import Graphiti
from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
from graphiti_core.driver.neo4j_driver import Neo4jDriver
from graphiti_core.embedder.client import EmbedderClient
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.llm_client import LLMRuntime, LLMTransport
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.nodes import EpisodeType
from graphiti_core.search.search_config import SearchScope
from openai import AsyncOpenAI

from mercury_agent.core.config import Settings
from mercury_agent.core.thinking import extraction_body
from mercury_agent.infra.bailian import BailianReranker

from . import graph_facts, graph_log

_BROWSE_RELATIONS = """
MATCH (a:Entity)-[r:RELATES_TO]->(b:Entity)
WHERE a.group_id IN $groups AND r.group_id IN $groups AND b.group_id IN $groups
  AND ($term = '' OR toLower(a.name) CONTAINS toLower($term)
    OR toLower(b.name) CONTAINS toLower($term) OR toLower(r.name) CONTAINS toLower($term)
    OR toLower(r.fact) CONTAINS toLower($term))
RETURN a.name AS head, r.name AS relation, b.name AS tail, r.fact AS fact,
       CASE WHEN a.business_type IS NULL THEN labels(a) ELSE [a.business_type] END AS head_labels,
       CASE WHEN b.business_type IS NULL THEN labels(b) ELSE [b.business_type] END AS tail_labels,
       r.episodes AS episodes
ORDER BY head, relation, tail LIMIT $limit
"""

_RESOLVE_NAMES = """
MATCH (n:Entity) WHERE n.uuid IN $uuids
RETURN n.uuid AS uuid, n.name AS name
"""

# Neo4j 默认标准分析器对中文按字切词，BM25 噪声大；统一换成内置 CJK 二元组分析器。
_FULLTEXT_INDEXES = {
    "edge_name_and_fact": (
        "CREATE FULLTEXT INDEX edge_name_and_fact IF NOT EXISTS "
        "FOR ()-[e:RELATES_TO]-() ON EACH [e.name, e.fact, e.group_id] "
        "OPTIONS {indexConfig: {`fulltext.analyzer`: 'cjk'}}"
    ),
    "node_name_and_summary": (
        "CREATE FULLTEXT INDEX node_name_and_summary IF NOT EXISTS "
        "FOR (n:Entity) ON EACH [n.name, n.summary, n.group_id] "
        "OPTIONS {indexConfig: {`fulltext.analyzer`: 'cjk'}}"
    ),
    "episode_content": (
        "CREATE FULLTEXT INDEX episode_content IF NOT EXISTS "
        "FOR (e:Episodic) ON EACH [e.content, e.source, e.source_description, e.group_id] "
        "OPTIONS {indexConfig: {`fulltext.analyzer`: 'cjk'}}"
    ),
}


def _options_use_cjk(options: object) -> bool:
    """SHOW INDEXES 返回的 options 里全文分析器已是 cjk 时返回真。"""
    if isinstance(options, dict):
        for key, value in options.items():
            if "analyzer" in str(key).lower() and str(value).lower() == "cjk":
                return True
            if _options_use_cjk(value):
                return True
        return False
    if isinstance(options, (list, tuple)):
        return any(_options_use_cjk(item) for item in options)
    return False


def _cjk_rebuilds(rows: list[dict]) -> list[tuple[str, str]]:
    """返回需要重建为 CJK 分析器的全文索引 (名称, DDL)。"""
    existing = {row.get("name"): row.get("options") for row in rows}
    return [
        (name, ddl)
        for name, ddl in _FULLTEXT_INDEXES.items()
        if not _options_use_cjk(existing.get(name))
    ]


class GraphModelClient(AsyncOpenAI):
    """Graphiti 自己组装 create 参数。在专用客户端补入模型选项，保留原有 schema。"""

    async def post(self, path, *, body=None, **kwargs):
        if path == "/chat/completions" and isinstance(body, dict):
            body = {**body, **extraction_body(body.get("model"))}
        return await super().post(path, body=body, **kwargs)


class GraphExtractionClient(OpenAIGenericClient):
    """记录 Graphiti 的每次结构化抽取，包括 HTTP 成功后的空响应和解析失败。"""

    async def _generate_response(self, messages, response_model=None, *args, **kwargs):
        with graph_log.scope(
            extraction=uuid4().hex[:10], schema=getattr(response_model, "__name__", "unstructured")
        ):
            with graph_log.stage(
                "extract",
                model=kwargs.get("model") or self.model,
                messages=len(messages),
                chars=sum(len(m.content or "") for m in messages),
            ):
                return await super()._generate_response(messages, response_model, *args, **kwargs)


class KnowledgeGraphEmbedder(EmbedderClient):
    """Graphiti 向量复用知识库 Ark 链路；图谱建图不应依赖 Milvus 是否在线。"""

    def __init__(self, vectors) -> None:
        self._vectors = vectors

    async def create(self, input_data) -> list[float]:
        text = (
            input_data
            if isinstance(input_data, str)
            else " ".join(str(item) for item in input_data)
        )
        with graph_log.stage("embedding", chars=len(text)):
            return self._vectors.embed_graph(text)

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        with graph_log.stage("embedding.batch", count=len(input_data_list)):
            return [self._vectors.embed_graph(text) for text in input_data_list]


class BailianCrossEncoder(CrossEncoderClient):
    """Graphiti 检索重排接百炼：rank 的输入输出都是文本，映射回原文即可。"""

    def __init__(self, reranker: BailianReranker) -> None:
        self._reranker = reranker

    async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
        with graph_log.stage("rerank", passages=len(passages)):
            scores = await asyncio.to_thread(self._reranker.rerank, query, passages)
        ranked = sorted(zip(passages, scores, strict=True), key=lambda pair: -pair[1])
        return ranked


class GraphitiGraph:
    """单实例随服务生命周期：启动建索引，关闭先停循环再释放驱动。"""

    def __init__(
        self, settings: Settings, vectors, reranker: BailianReranker | None = None
    ) -> None:
        model = settings.graph_extraction_model or settings.openai_model
        # OpenAI 兼容网关没有 Responses API；Generic 客户端走 chat.completions，
        # json_object 模式把 schema 注入提示词，兼容性最好。
        self.extract_model = model
        self._episode_timeout = settings.graph_episode_timeout_seconds
        self._search_timeout = settings.graph_search_timeout_seconds
        self._sim_min_score = settings.graph_search_sim_min_score
        self._rerank_min_score = settings.graph_rerank_min_score
        self._merge_min_score = settings.graph_merge_rerank_min_score
        self._merge_ratio = settings.graph_merge_rerank_ratio
        self._model_client = GraphModelClient(
            # 5xx 和限流由 Graphiti 统一退避，防止两层重试相乘。
            max_retries=0,
            timeout=settings.graph_model_timeout_seconds,
            api_key=settings.openai_api_key.get_secret_value(),
            base_url=settings.openai_base_url,
            http_client=graph_log.GraphHTTPClient(),
        )
        client = GraphExtractionClient(
            client=self._model_client,
            config=LLMConfig(
                api_key=settings.openai_api_key.get_secret_value(),
                model=model,
                base_url=settings.openai_base_url,
                temperature=0,
            ),
            structured_output_mode="json_object",
        )
        transport = LLMTransport(client, models=[model])
        driver = Neo4jDriver(
            settings.neo4j_uri,
            settings.neo4j_user,
            settings.neo4j_password.get_secret_value(),
        )
        # Graphiti 默认构造 OpenAI reranker 客户端；百炼配置了 key 时检索重排走百炼，
        # 否则仅用网关凭据占位构造（rrf 融合不会真正调用它）。
        self._reranker = reranker
        if reranker and reranker.enabled:
            cross_encoder = BailianCrossEncoder(reranker)
        else:
            cross_encoder = OpenAIRerankerClient(
                config=LLMConfig(
                    api_key=settings.openai_api_key.get_secret_value(),
                    model=model,
                    base_url=settings.openai_base_url,
                )
            )
        self._graphiti = Graphiti(
            driver,
            embedder=KnowledgeGraphEmbedder(vectors),
            cross_encoder=cross_encoder,
            llm_runtime=LLMRuntime(model=transport.model(model)),
        )
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="mercury-graphiti", daemon=True
        )
        self._thread.start()

    def _run(self, coro, *, timeout: float = 600.0) -> Any:
        if not self._thread.is_alive():
            raise RuntimeError("graphiti loop 已停止")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout)
        except TimeoutError:
            if not future.done():
                future.cancel()
                graph_log.event("graphiti.timeout", timeout_s=timeout)
            raise

    def verify(self) -> None:
        """启动期健康检查并补建索引约束，失败由调用方转为业务异常。"""
        self._run(self._graphiti.build_indices_and_constraints())
        self._ensure_cjk_fulltext()
        graph_log.event("neo4j.ready")

    def _ensure_cjk_fulltext(self) -> None:
        """把 Graphiti 默认按字切中文的全文索引重建为 CJK 二元组分析器。"""
        rows = _records(
            self._run(
                self._graphiti.driver.execute_query("SHOW INDEXES YIELD name, options"),
                timeout=self._search_timeout,
            )
        )
        for name, ddl in _cjk_rebuilds(rows):
            with graph_log.stage("index.rebuild", index=name, analyzer="cjk"):
                self._run(
                    self._graphiti.driver.execute_query(f"DROP INDEX {name} IF EXISTS"),
                    timeout=self._episode_timeout,
                )
                self._run(
                    self._graphiti.driver.execute_query(ddl),
                    timeout=self._episode_timeout,
                )

    def extract_chunk(self, text, reference, policy):
        return self._run(
            graph_facts.extract(self, text, reference, policy), timeout=self._episode_timeout
        )

    def project_chunk(self, group, name, body, reference, facts, *, episode_id=None):
        return self._run(
            graph_facts.project(
                self, group, episode_id or str(uuid4()), name, body, reference, facts
            ),
            timeout=self._episode_timeout,
        )

    def add_episode(
        self, *, name: str, body: str, group_id: str, source_description: str
    ) -> tuple[str, int, int]:
        """写入一个切片对应的 episode，返回 (episode_uuid, 实体数, 关系数)。

        网关偶发返回空抽取（模型冷启动抖动），与真正的无实体文本无法区分；
        空结果时删掉重写一次，仍为空才接受，避免整段内容在图里凭空消失。
        """
        started = datetime.now(UTC)
        for attempt in (1, 2):
            with graph_log.scope(attempt=attempt), graph_log.stage("episode"):
                result = self._run(
                    self._graphiti.add_episode(
                        name,
                        body,
                        source_description,
                        started,
                        source=EpisodeType.text,
                        group_id=group_id,
                    ),
                    timeout=self._episode_timeout,
                )
                episode_uuid = str(result.episode.uuid)
                if result.nodes or result.edges or attempt == 2:
                    break
                graph_log.event("episode.empty_retry", episode=episode_uuid)
                self.remove_episode(episode_uuid, group_id)
        return episode_uuid, len(result.nodes), len(result.edges)

    def remove_episode(self, episode_uuid: str, group_id: str) -> None:
        with graph_log.stage("episode.remove", episode=episode_uuid, group_id=group_id):
            try:
                self._run(self._graphiti.remove_episode(episode_uuid, group_id))
            except NodeNotFoundError as exc:
                # 远端已删、本地提交前进程退出时，重放清理仍应成功。
                if episode_uuid not in str(exc):
                    raise
                graph_log.event("episode.already_removed", episode=episode_uuid)

    def search(self, query: str, group_ids: list[str], *, limit: int = 15) -> dict:
        """语义检索候选关系；节点名单独返回用于解析边的两端实体名。

        百炼启用时用 cross_encoder 对候选边按事实相关性重排，否则走 rrf 融合。
        只检索边，端点名称用一次 Cypher 批量补齐，省掉一路节点向量检索。
        """
        started = datetime.now(UTC)
        options = {}
        if self._reranker and self._reranker.enabled:
            options["reranker"] = "cross_encoder"
        graph_log.event(
            "search.start",
            query=query[:200],
            groups=len(group_ids),
            limit=limit,
            rerank=bool(options),
        )
        results = self._run(
            self._graphiti.search(
                query,
                group_ids=group_ids,
                scope=[SearchScope.edges],
                limit=limit,
                sim_min_score=self._sim_min_score,
                reranker_min_score=self._rerank_min_score,
                **options,
            ),
            timeout=self._search_timeout,
        )
        # cross_encoder 重排后结果节点可能不含边的全部端点，回查补齐实体名，
        # 否则线性化输出会把 UUID 当成名字展示给用户。
        endpoint_uuids = sorted(
            {
                node_uuid
                for edge in results.edges
                for node_uuid in (edge.source_node_uuid, edge.target_node_uuid)
            }
        )
        names = self._resolve_names(endpoint_uuids)
        edges = [
            {
                "fact": edge.fact,
                "relation": edge.name,
                "source": names.get(edge.source_node_uuid, edge.source_node_uuid),
                "target": names.get(edge.target_node_uuid, edge.target_node_uuid),
                "episodes": list(edge.episodes),
            }
            for edge in results.edges
        ]
        graph_log.event(
            "search.done",
            query=query[:200],
            groups=len(group_ids),
            edges=len(edges),
            nodes=len(names),
            elapsed_ms=round((datetime.now(UTC) - started).total_seconds() * 1000),
            top="; ".join(
                f"{edge['source']}-[{edge['relation']}]->{edge['target']}" for edge in edges[:3]
            ),
        )
        return {"edges": edges, "nodes": list(names.values())}

    def _resolve_names(self, uuids: list[str]) -> dict[str, str]:
        """批量回查实体名；分段避免单次参数过多。"""
        names: dict[str, str] = {}
        for start in range(0, len(uuids), 200):
            batch = uuids[start : start + 200]
            resolved = self._run(
                self._graphiti.driver.execute_query(_RESOLVE_NAMES, params=dict(uuids=batch)),
                timeout=self._search_timeout,
            )
            names.update({row["uuid"]: row["name"] for row in _records(resolved)})
        return names

    def rerank(self, query: str, edges: list[dict]) -> list[dict]:
        """对多轮检索合并后的候选边按问题统一重排，并按阈值丢弃低相关边。

        未配置百炼或调用失败时保持原顺序，避免把图谱检索变成硬故障。
        """
        if not edges or not (self._reranker and self._reranker.enabled):
            return edges
        passages = [
            edge.get("fact") or f"{edge['source']} {edge['relation']} {edge['target']}"
            for edge in edges
        ]
        started = datetime.now(UTC)
        try:
            scores = self._reranker.rerank(query, passages)
        except Exception as exc:
            graph_log.failure("rerank.merge.failed", exc, edges=len(edges))
            return edges
        top = max(scores, default=0.0)
        threshold = max(self._merge_min_score, top * self._merge_ratio)
        ranked = sorted(zip(edges, scores, strict=True), key=lambda pair: -pair[1])
        kept = [(edge, score) for edge, score in ranked if score >= threshold]
        graph_log.event(
            "rerank.merge.done",
            query=query[:200],
            total=len(edges),
            kept=len(kept),
            top_score=round(top, 4),
            threshold=round(threshold, 4),
            elapsed_ms=round((datetime.now(UTC) - started).total_seconds() * 1000),
            scored=" | ".join(
                f"{score:.3f}:{(edge.get('fact') or '')[:40]}" for edge, score in ranked[:12]
            ),
        )
        return [edge for edge, _ in kept]

    def browse(self, group_ids: list[str], term: str, *, limit: int = 200) -> dict:
        """管理页全量浏览：直接查组内实体与关系，不受语义召回限制。"""
        # 一次查询带回关系两端的标签，按关系名搜索时也能显示完整的起点和终点。
        params = dict(groups=group_ids, term=term.strip().lower(), limit=limit + 1)
        result = self._run(self._graphiti.driver.execute_query(_BROWSE_RELATIONS, params=params))
        rows = _records(result)
        visible = rows[:limit]
        entities = {}
        for row in visible:
            for side in ("head", "tail"):
                name = row[side]
                labels = row[f"{side}_labels"] or []
                entities[name] = {
                    "name": name,
                    "type": next((label for label in labels if label != "Entity"), "其他"),
                    "episodes": [],
                }
        return {
            "entities": list(entities.values()),
            "relations": [
                {
                    "head": row["head"],
                    "relation": row["relation"],
                    "tail": row["tail"],
                    "fact": row["fact"],
                    "episodes": list(row["episodes"] or []),
                }
                for row in visible
            ],
            "truncated": len(rows) > limit,
        }

    def close(self) -> None:
        try:
            with graph_log.stage("graph.close"):
                try:
                    self._run(self._graphiti.close(), timeout=15)
                finally:
                    self._run(self._model_client.close(), timeout=10)
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=10)
            if not self._thread.is_alive():
                self._loop.close()


def _records(result: Any) -> list[dict]:
    """execute_query 的返回随驱动版本变化（EagerResult 或裸列表），统一成 dict 列表。"""
    if result is None:
        return []
    records = getattr(result, "records", None)
    if records is None:
        records = result if isinstance(result, list) else []
    return [dict(record) for record in records]
