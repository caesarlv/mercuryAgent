"""建图日志独立轮转。用 job 串联任务，用 run 区分同一版本的多次重建。"""

import json
import logging
import traceback
from contextlib import contextmanager
from contextvars import ContextVar
from logging.handlers import RotatingFileHandler
from pathlib import Path
from time import monotonic
from uuid import uuid4

import httpx2 as httpx
from openai import DefaultAsyncHttpxClient

logger = logging.getLogger("mercury_agent.graph_jobs")
_context = ContextVar("graph_log_context", default="")


def start(directory: Path) -> RotatingFileHandler | None:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            directory / "graph-jobs.log", maxBytes=5_000_000, backupCount=4, encoding="utf-8"
        )
    except OSError:
        logger.exception("graph_log_unavailable")
        return None
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s pid=%(process)d %(message)s"))
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    return handler


def stop(handler: RotatingFileHandler | None) -> None:
    if handler:
        logger.removeHandler(handler)
        handler.close()


def _fields(values: dict) -> str:
    return " ".join(f"{key}={value}" for key, value in values.items() if value is not None)


@contextmanager
def scope(**values):
    # run_coroutine_threadsafe 将当前 Context 传给 Graphiti 线程，并行抽取各有自己的调用 ID。
    token = _context.set(f"{_context.get()} {_fields(values)}".strip())
    try:
        yield
    finally:
        _context.reset(token)


def event(name: str, *, level: int = logging.INFO, **values) -> None:
    logger.log(level, "%s %s %s", name, _context.get(), _fields(values))


def elapsed(started: float) -> int:
    return round((monotonic() - started) * 1000)


def failure(name: str, exc: BaseException, **values) -> None:
    """保留异常链和调用栈，包括 SDK 包装前的网络错误，不打印请求头或整份请求体。"""
    chain = []
    frames = []
    cause = exc
    details = {}
    while cause is not None and len(chain) < 8:
        chain.append(type(cause).__name__)
        for attr in ("status_code", "code", "request_id", "param", "errno"):
            value = getattr(cause, attr, None)
            if value is not None:
                details.setdefault(attr, value)
        if "attached to a different loop" in str(cause):
            details["reason"] = "attached to a different loop"
        if isinstance(cause, (httpx.TransportError, OSError)):
            details["transport"] = str(cause)[:240]
        for frame in traceback.extract_tb(cause.__traceback__)[-5:]:
            frames.append(f"{Path(frame.filename).name}:{frame.lineno}:{frame.name}")
        cause = cause.__cause__ or cause.__context__
    event(
        name,
        level=logging.ERROR,
        error="->".join(chain),
        stack=">".join(frames),
        **(details | values),
    )


@contextmanager
def stage(name: str, **values):
    started = monotonic()
    event(name + ".start", **values)
    try:
        yield
    except Exception as exc:
        failure(name + ".failed", exc, elapsed_ms=elapsed(started), **values)
        raise
    else:
        event(name + ".done", elapsed_ms=elapsed(started), **values)


class GraphHTTPClient(DefaultAsyncHttpxClient):
    """只挂在抽取模型上。每次 SDK 重试都会经过 send，包括未拿到响应的连接超时。"""

    async def send(self, request: httpx.Request, **kwargs) -> httpx.Response:
        started = monotonic()
        with scope(call=uuid4().hex[:10]):
            # 只记录最终发往网关的思考开关，便于核对 SDK 是否透传。
            thinking = "default"
            if request.method == "POST":
                try:
                    payload = json.loads(request.content)
                    thinking = payload.get("thinking", {}).get("type", "default")
                except (ValueError, AttributeError, httpx.RequestNotRead):
                    thinking = "unknown"
            event(
                "model.request",
                thinking=thinking,
                host=request.url.host,
                path=request.url.path,
                retry=request.headers.get("x-stainless-retry-count", "0"),
                timeout_s=request.extensions.get("timeout", {}).get("read"),
                bytes=request.headers.get("content-length"),
            )
            try:
                response = await super().send(request, **kwargs)
            except Exception as exc:
                failure("model.transport_failed", exc, elapsed_ms=elapsed(started))
                raise
            data = {}
            if response.is_stream_consumed:
                try:
                    body = response.json()
                    if isinstance(body, dict):
                        data = body
                except (ValueError, httpx.ResponseNotRead):
                    pass
            error = data.get("error") or {}
            if not isinstance(error, dict):
                error = {}
            reason = error.get("message") or (data.get("message") if response.is_error else None)
            if isinstance(reason, str):
                key = request.headers.get("authorization", "").removeprefix("Bearer ")
                if key:
                    reason = reason.replace(key, "[redacted]")
                reason = " ".join(reason.split())[:500]
            else:
                reason = None
            usage = data.get("usage") or {}
            details = usage.get("completion_tokens_details") if isinstance(usage, dict) else None
            choices = data.get("choices")
            choice = choices[0] if isinstance(choices, list) and choices else {}
            event(
                "model.response",
                level=logging.WARNING if response.is_error else logging.INFO,
                http=response.status_code,
                elapsed_ms=elapsed(started),
                request_id=response.headers.get("x-request-id")
                or response.headers.get("x-trace-id")
                or data.get("request_id"),
                code=error.get("code") or data.get("code"),
                error_type=error.get("type"),
                reason=reason,
                param=error.get("param"),
                finish=choice.get("finish_reason") if isinstance(choice, dict) else None,
                tokens=usage.get("total_tokens") if isinstance(usage, dict) else None,
                reasoning_tokens=details.get("reasoning_tokens")
                if isinstance(details, dict)
                else None,
                retry_after=response.headers.get("retry-after"),
            )
            return response
