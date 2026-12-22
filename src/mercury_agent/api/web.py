"""对话与手记共用一个页面。手记仍可独立离线打开。"""

from importlib.resources import files

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter(include_in_schema=False)


@router.get("/", response_class=HTMLResponse)
@router.get("/app", response_class=HTMLResponse)
@router.get("/frontier", response_class=HTMLResponse)
async def chat_page() -> HTMLResponse:
    """只组合随包分发的静态模板，路由决定首屏，切换时保留两个视图。"""
    web = files("mercury_agent").joinpath("web")
    page = web.joinpath("index.html").read_text("utf-8")
    page = page.replace("/* MERCURY_ACTIVITY */", web.joinpath("activity.js").read_text("utf-8"))
    reader = web.joinpath("frontier.html").read_text("utf-8")
    style = reader.split("<style>", 1)[1].split("</style>", 1)[0]
    markup, script = reader.split("<body>", 1)[1].split("</body>", 1)[0].split("<script>", 1)
    component = (
        f'<template id="readerTemplate"><style>{style}</style>{markup}</template><script>{script}'
    )
    return HTMLResponse(page.replace("<!-- MERCURY_READER -->", component))


@router.get("/knowledge", response_class=HTMLResponse)
async def knowledge_page() -> HTMLResponse:
    """知识库与对话工作台共用一个 FastAPI 服务。"""
    page = files("mercury_agent").joinpath("web/knowledge.html").read_text("utf-8")
    return HTMLResponse(page, headers={"Cache-Control": "no-cache"})
