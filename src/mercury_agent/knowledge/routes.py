"""知识库 API。检索、评测和工作台问答都使用同一组当前版本。"""

import json
from datetime import date, datetime
from typing import Annotated, Literal
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from mercury_agent.agent_definitions.models import KNOWLEDGE_AGENT
from mercury_agent.api.dependencies import ApplicationServicesDep, while_connected
from mercury_agent.connectors.context import active_member

from . import (
    discovery,
    documents,
    extraction,
    field_schema,
    graph_facts,
    graph_insights,
    graph_view,
    metadata,
    sections,
)
from .agent import KnowledgeAgent
from .config import Identity, Problem
from .database import audit
from .scope import QueryScope, plan
from .service import KnowledgeService

router = APIRouter(prefix="/knowledge", tags=["知识库"])


async def problem_handler(request: Request, exc: Problem):
    return JSONResponse(
        {"detail": exc.message, "error": {"code": exc.code, "message": exc.message}},
        status_code=exc.status,
        headers={"Cache-Control": "no-store"},
    )


async def identify(
    request: Request,
    services: ApplicationServicesDep,
    user_id: Annotated[str, Query(min_length=1, max_length=128)] = "local-user",
) -> Identity:
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "请从本机工作台访问知识库。")
    if services.records is None:
        raise HTTPException(503, "无法验证本地用户。")
    await services.records.get_user(user_id)
    return Identity(user_id=user_id)


async def knowledge(services: ApplicationServicesDep) -> KnowledgeService:
    if services.knowledge is None:
        raise HTTPException(503, "知识库尚未就绪。")
    return services.knowledge


Actor = Annotated[Identity, Depends(identify)]
Service = Annotated[KnowledgeService, Depends(knowledge)]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NewBase(Strict):
    name: Name
    semantic: bool = True


class DeleteBase(Strict):
    confirm_name: str = Field(min_length=1, max_length=160)


class Options(Strict):
    mode: Literal["lexical", "dense", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)


class Search(Options):
    scope: QueryScope | None = None
    query: Question


class Case(Strict):
    query: Question
    expected_filenames: list[Name] = Field(max_length=50)


class Evaluation(Options):
    cases: list[Case] = Field(min_length=1, max_length=50)


class Ask(Strict):
    scope: QueryScope | None = None
    query: Question
    strategy: Literal["direct", "agentic"] = "direct"
    thread_id: str | None = Field(default=None, min_length=1, max_length=128)


@router.get("/bases")
def catalog(service: Service, actor: Actor):
    return service.catalog(actor)


@router.post("/bases", status_code=201)
def create(body: NewBase, service: Service, actor: Actor):
    return service.db.create_base(actor, body.name, semantic=body.semantic)


@router.post("/demo")
def demo(service: Service, actor: Actor):
    return service.demo(actor)


@router.delete("/bases/{kb}")
def delete_base(kb: str, body: DeleteBase, service: Service, actor: Actor):
    service.db.delete_base(actor, kb, body.confirm_name)
    service.indexer.wake()
    return {"deleted": True}


@router.post("/bases/{kb}/semantic", status_code=202)
def enable_semantic(kb: str, service: Service, actor: Actor):
    return service.enable_semantic(actor, kb)


@router.get("/bases/{kb}/graph")
def browse_graph(
    kb: str,
    service: Service,
    actor: Actor,
    response: Response,
    document_id: Annotated[str | None, Query(min_length=1, max_length=128)] = None,
    q: Annotated[str, Query(max_length=200)] = "",
) -> graph_view.GraphView:
    """浏览当前生效文档的建图状态、实体和关系，可按来源文档及关键词筛选。"""
    response.headers["Cache-Control"] = "no-store"
    return graph_view.read(service, actor, kb, document_id, q)


@router.post("/bases/{kb}/versions/{job}/graph", status_code=202)
def enqueue_graph(kb: str, job: str, service: Service, actor: Actor):
    """提交当前文档版本的建图任务。"""
    return service.enqueue_graph(actor, kb, job)


@router.get("/bases/{kb}/documents")
def documents_in_base(kb: str, service: Service, actor: Actor):
    return {
        "documents": documents.list_documents(
            service.db, actor, kb, fingerprint=service.vectors.fingerprint
        )
    }


@router.post("/bases/{kb}/documents", status_code=202)
def upload(
    kb: str,
    file: Annotated[UploadFile, File()],
    service: Service,
    actor: Actor,
    chunk_size: int = 650,
    overlap: int = 100,
):
    data = file.file.read(documents.MAX_UPLOAD + 1)
    return service.upload(actor, kb, file.filename or "", data, size=chunk_size, overlap=overlap)


@router.delete("/bases/{kb}/documents/{doc_id}")
def remove(kb: str, doc_id: str, service: Service, actor: Actor):
    service.remove(actor, kb, doc_id)
    return {"deleted": True}


@router.post("/bases/{kb}/versions/{job}/retry", status_code=202)
def retry(kb: str, job: str, service: Service, actor: Actor):
    return service.retry(actor, kb, job)


@router.post("/bases/{kb}/versions/{job}/activate")
def activate(kb: str, job: str, service: Service, actor: Actor):
    documents.activate(service.db, actor, kb, job, graph_enabled=service.graph is not None)
    return {"active_version_id": job}


@router.get("/bases/{kb}/versions/{job}/chunks")
def chunks(
    kb: str,
    job: str,
    service: Service,
    actor: Actor,
    offset: Annotated[int, Query(ge=0, le=10000)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
):
    with service.db.scope(actor, kb) as conn:
        row = documents.version(conn, kb, job)
        chunks = [
            dict(c)
            for c in conn.execute(
                """SELECT chunk_id,position-1 ordinal,section,page,text
            FROM chunks WHERE job_id=? ORDER BY position LIMIT ? OFFSET ?""",
                (job, limit, offset),
            )
        ]
        return {"total": row["chunk_count"], "chunks": chunks}


@router.get("/bases/{kb}/versions/{job}/download")
def download(kb: str, job: str, service: Service, actor: Actor):
    with service.db.scope(actor, kb, log=True) as conn:
        row = documents.version(conn, kb, job, original=True)
        audit(conn, actor, kb, "download", job)
        return Response(
            row["payload"],
            media_type="application/octet-stream",
            headers={
                "Content-Disposition": "attachment; filename*=UTF-8''" + quote(row["filename"]),
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )


@router.post("/bases/{kb}/search")
def search(kb: str, body: Search, service: Service, actor: Actor):
    if body.scope is None:
        return service.search(actor, kb, **body.model_dump(exclude={"scope"}))
    selected = plan(service.db, actor, kb, body.query, body.scope, agent=False)
    if selected.ambiguous:
        raise Problem(422, "ambiguous_scope", selected.ambiguous)
    result = service.search(
        actor,
        kb,
        selected.retrieval_text(body.query),
        allowed_docs=selected.allowed,
        excluded_chunks=selected.excluded_chunks,
        **body.model_dump(exclude={"scope", "query"}),
    )
    if result["generation"] != selected.generation:
        raise Problem(409, "index_changed", "资料已经变更，请重新检索。")
    selected.annotate(result["hits"])
    return {**result, "scope": selected.scope.model_dump(), **selected.details()}


@router.post("/bases/{kb}/evaluate")
def evaluate(kb: str, body: Evaluation, service: Service, actor: Actor):
    return service.evaluate(actor, kb, **body.model_dump())


@router.get("/bases/{kb}/evaluations")
def evaluations(kb: str, service: Service, actor: Actor):
    with service.db.scope(actor, kb, manage=True) as conn:
        rows = conn.execute(
            """SELECT id,created_at,settings,result FROM evaluations
            WHERE kb_id=? ORDER BY created_at DESC, rowid DESC LIMIT 20""",
            (kb,),
        )
        return {
            "evaluations": [
                dict(id=i, created_at=at, settings=json.loads(settings), result=json.loads(result))
                for i, at, settings, result in rows
            ]
        }


@router.get("/bases/{kb}/audit")
def audit_history(
    kb: str, service: Service, actor: Actor, before: Annotated[int | None, Query(ge=1)] = None
):
    with service.db.scope(actor, kb, manage=True) as conn:
        rows = conn.execute(
            """SELECT id,actor,action,target,created_at FROM audit
            WHERE tenant_id=? AND kb_id=? AND (? IS NULL OR id<?) ORDER BY id DESC LIMIT 100""",
            (service.db.tenant or actor.tenant_id, kb, before, before),
        )
        return {"events": [dict(row) for row in rows]}


@router.post("/bases/{kb}/ask")
async def ask(
    kb: str,
    body: Ask,
    service: Service,
    actor: Actor,
    services: ApplicationServicesDep,
    request: Request,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    runtime = KnowledgeAgent(service, services.records, services.run_policies)
    return await while_connected(
        request,
        runtime.ask(
            kb=kb,
            user_id=actor.user_id,
            message=body.query,
            thread_id=body.thread_id,
            strategy=body.strategy,
            scope=body.scope,
        ),
    )


class AgentAccess(Strict):
    enabled: bool = Field(strict=True)


@router.put("/bases/{kb}/agent-access")
def agent_access(kb: str, body: AgentAccess, service: Service, actor: Actor):
    return service.db.set_agent_access(actor, kb, KNOWLEDGE_AGENT, body.enabled)


@router.get("/bases/{kb}/documents/{doc_id}/metadata")
def get_metadata(kb: str, doc_id: str, service: Service, actor: Actor):
    return metadata.read(service.db, actor, kb, doc_id)


class MetadataEdit(metadata.Metadata):
    schema_revision: int | None = Field(default=None, ge=0, le=2**53 - 1)
    version_id: str | None = Field(default=None, min_length=1, max_length=128)


@router.put("/bases/{kb}/documents/{doc_id}/metadata")
def set_metadata(kb: str, doc_id: str, body: MetadataEdit, service: Service, actor: Actor):
    item = metadata.Metadata.model_validate(
        body.model_dump(exclude={"schema_revision", "version_id"})
    )
    return metadata.update(
        service.db,
        actor,
        kb,
        doc_id,
        item,
        schema_revision=body.schema_revision,
        version_id=body.version_id,
        graph_enabled=service.graph is not None,
    )


@router.get("/bases/{kb}/metadata-schema")
def get_schema(kb: str, service: Service, actor: Actor):
    return field_schema.read(service.db, actor, kb)


class SchemaEdit(field_schema.FieldSchema):
    expected_generation: int | None = Field(default=None, ge=0, le=2**53 - 1)


@router.put("/bases/{kb}/metadata-schema")
def set_schema(kb: str, body: SchemaEdit, service: Service, actor: Actor):
    schema = field_schema.FieldSchema(revision=body.revision, fields=body.fields)
    return field_schema.update(
        service.db, actor, kb, schema, expected_generation=body.expected_generation
    )


@router.post("/bases/{kb}/metadata-schema/discover")
async def discover_schema(
    kb: str, service: Service, actor: Actor, request: Request, response: Response
):
    response.headers["Cache-Control"] = "no-store"
    return await while_connected(request, discovery.discover(service, actor, kb))


@router.post("/bases/{kb}/documents/{doc_id}/metadata/suggest")
async def suggest_metadata(
    kb: str, doc_id: str, service: Service, actor: Actor, request: Request, response: Response
):
    response.headers["Cache-Control"] = "no-store"
    return await while_connected(request, extraction.suggest(service, actor, kb, doc_id))


@router.get("/bases/{kb}/versions/{job}/section-scopes")
def get_section_scopes(kb: str, job: str, service: Service, actor: Actor):
    return sections.read(service.db, actor, kb, job)


@router.put("/bases/{kb}/versions/{job}/section-scopes")
def set_section_scopes(
    kb: str, job: str, body: sections.SectionEdit, service: Service, actor: Actor
):
    return sections.update(service.db, actor, kb, job, body)


@router.post("/bases/{kb}/versions/{job}/section-scopes/suggest")
async def suggest_section_scopes(
    kb: str, job: str, service: Service, actor: Actor, request: Request, response: Response
):
    response.headers["Cache-Control"] = "no-store"
    return await while_connected(request, extraction.suggest_sections(service, actor, kb, job))


class SavePolicy(Strict):
    revision: int = Field(ge=0)
    policy: graph_facts.Policy


class Review(Strict):
    job: Name
    chunk: Name
    key: Name
    decision: graph_facts.Decision


class Access(Strict):
    member: Name
    permission: Literal["read", "write", "remove"]


@router.get("/bases/{kb}/graph/insights")
def insights(
    kb: str,
    service: Service,
    actor: Actor,
    as_of: date | None = None,
    known_at: datetime | None = None,
    history: bool = False,
    q: Annotated[str, Query(max_length=160)] = "",
    source: str = "",
    target: str = "",
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    hops: Annotated[int, Query(ge=1, le=10)] = 3,
):
    """查看证据、变更历史、冲突和路径分析。历史仅限资料管理员。"""
    return graph_insights.inspect(
        service.db,
        actor,
        kb,
        as_of=as_of,
        known_at=known_at,
        history=history,
        q=q,
        source=source,
        target=target,
        offset=offset,
        limit=limit,
        hops=hops,
    )


@router.put("/bases/{kb}/graph/policy")
def policy(kb: str, service: Service, actor: Actor, body: SavePolicy):
    return {"revision": graph_facts.save_policy(service, actor, kb, body.revision, body.policy)}


@router.put("/bases/{kb}/graph/reviews")
def review(kb: str, service: Service, actor: Actor, body: Review):
    changed = graph_facts.decide(service, actor, kb, body.job, body.chunk, body.key, body.decision)
    return {"status": "saved", "rebuild": changed}


@router.get("/bases/{kb}/members")
def members(kb: str, service: Service, actor: Actor, request: Request):
    with service.db.scope(actor, kb, manage=True) as conn:
        labels = {}
        if service.db.tenant:
            records = request.app.state.services.records
            keys = request.app.state.connector_settings.connector_access_keys
            labels = {
                u["id"]: u["username"]
                for u in records.accounts.members(keys)
                if u["enabled"] and u["id"] != actor.user_id
            }
        return {
            "tenant": service.db.tenant,
            "available": sorted(labels, key=labels.get),
            "labels": labels,
            "members": dict(
                conn.execute("SELECT user_id,access FROM members WHERE kb_id=?", (kb,))
            ),
        }


@router.put("/bases/{kb}/members")
def share(kb: str, service: Service, actor: Actor, body: Access, request: Request):
    with service.db.scope(actor, kb, manage=True) as conn:
        if not service.db.tenant or (
            body.permission != "remove"
            and not active_member(
                request.app.state.connector_settings,
                request.app.state.services.records,
                body.member,
            )
        ):
            raise Problem(422, "unknown_member", "请从当前租户选择有效成员。")
        if (
            body.member == actor.user_id
            or conn.execute("SELECT 1 FROM agent_libraries WHERE kb_id=?", (kb,)).fetchone()
        ):
            raise Problem(422, "invalid_grant", "不能更改自己的权限或共享专属库。")
        conn.execute("DELETE FROM members WHERE kb_id=? AND user_id=?", (kb, body.member))
        if body.permission != "remove":
            conn.execute("INSERT INTO members VALUES(?,?,?)", (kb, body.member, body.permission))
        graph_facts.rebuild(conn, kb, actor, "member_" + body.permission, body.member)
    service.indexer.wake()
    return {"status": "saved"}
