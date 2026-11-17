"""项目自带的 H5 对话页面。"""

from importlib.resources import files

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter(include_in_schema=False)


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
@router.get("/app", response_class=HTMLResponse, include_in_schema=False)
async def chat_page() -> HTMLResponse:
    """从 Python 包资源中返回静态聊天页面。"""
    page = (
        files("mercury_agent")
        .joinpath("web")
        .joinpath("index.html")
        .read_text(encoding="utf-8")
    )
    return HTMLResponse(content=page)
