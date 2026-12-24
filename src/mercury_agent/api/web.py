"""静态工作区。仅在配置了 API 密钥时加载页面登录框。"""

import re
from importlib.resources import files

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

router = APIRouter(include_in_schema=False)


def _page(request: Request, html: str, *, cache: str = "no-store") -> HTMLResponse:
    # 各页面共享同一份身份组件。对话页保留自己的健康检查和 Milvus 控制。
    web = files("mercury_agent").joinpath("web")
    header = web.joinpath("workspace.html").read_text("utf-8")
    style = web.joinpath("workspace.css").read_text("utf-8")
    script = web.joinpath("workspace.js").read_text("utf-8")
    if "/* MERCURY_FEISHU_AUTH */" in html:
        html = html.replace(
            "/* MERCURY_FEISHU_AUTH */", web.joinpath("feishu-auth.js").read_text("utf-8")
        )
    before, extras = html.split("<!-- MERCURY_HEADER -->", 1)
    actions, after = extras.split("<!-- /MERCURY_HEADER -->", 1)
    header = header.replace("<!-- MERCURY_WORKSPACE_EXTRAS -->", actions)
    html = before + f"<style>{style}</style>{header}<script>{script}</script>" + after
    if getattr(request.app.state, "require_api_key", False):
        # 模板均随包分发。把现有内联脚本按顺序放进登录回调，凭据不写入页面。
        scripts = re.compile(r"<script>(.*?)</script>", re.DOTALL)
        login = web.joinpath("api-key.js").read_text("utf-8")
        script = login.replace("/* MERCURY_PAGE */", "\n".join(scripts.findall(html)))
        html = scripts.sub("", html)
        end = "</body>" if "</body>" in html else "</html>"
        html = html.replace(end, f"<script>{script}</script>{end}", 1)
        cache = "no-store"
    return HTMLResponse(html, headers={"Cache-Control": cache})


@router.get("/", response_class=HTMLResponse)
@router.get("/app", response_class=HTMLResponse)
async def chat_page(request: Request) -> HTMLResponse:
    """加载对话和工具执行进度。"""
    web = files("mercury_agent").joinpath("web")
    page = web.joinpath("index.html").read_text("utf-8")
    page = page.replace("/* MERCURY_ACTIVITY */", web.joinpath("activity.js").read_text("utf-8"))
    return _page(request, page)


@router.get("/knowledge", response_class=HTMLResponse)
async def knowledge_page(request: Request) -> HTMLResponse:
    """知识库与对话工作台共用一个 FastAPI 服务。"""
    page = files("mercury_agent").joinpath("web/knowledge.html").read_text("utf-8")
    return _page(request, page, cache="no-cache")


# 模板和 Python 路由随同一进程一起加载，避免新页面调用旧版的动态 ID 路由。
_MEMORY_TEMPLATE = files("mercury_agent").joinpath("web/memories.html").read_text("utf-8")


@router.get("/memories", response_class=HTMLResponse)
async def memory_page(request: Request) -> HTMLResponse:
    return _page(request, _MEMORY_TEMPLATE)


@router.get("/agents/edit", response_class=HTMLResponse)
@router.get("/agents/new", response_class=HTMLResponse)
async def agent_builder(request: Request) -> HTMLResponse:
    web = files("mercury_agent").joinpath("web")
    page = web.joinpath("agent-builder.html").read_text("utf-8")
    page = page.replace(
        "/* MERCURY_BUILDER_PICKERS */", web.joinpath("builder-pickers.css").read_text("utf-8")
    )
    page = page.replace(
        "/* MERCURY_BUILDER_NAVIGATION */", web.joinpath("builder-navigation.js").read_text("utf-8")
    )
    page = page.replace(
        "/* MERCURY_BUILDER_MATERIALS_JS */",
        web.joinpath("builder-materials.js").read_text("utf-8"),
    ).replace(
        "/* MERCURY_BUILDER_MATERIALS_CSS */",
        web.joinpath("builder-materials.css").read_text("utf-8"),
    )
    return _page(request, page)


@router.get("/admin", response_class=HTMLResponse)
async def admin_page(request: Request) -> HTMLResponse:
    page = files("mercury_agent").joinpath("web/admin.html").read_text("utf-8")
    return _page(request, page)


@router.get("/connectors", response_class=HTMLResponse)
async def connectors_page(request: Request) -> HTMLResponse:
    """管理连接器的授权、工具目录和检索预览。"""
    page = files("mercury_agent").joinpath("web/connectors.html").read_text("utf-8")
    return _page(request, page)
