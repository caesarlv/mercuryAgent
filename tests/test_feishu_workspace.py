"""用合成的 CLI 响应走公共工具入口，测试时无需账号、网络或本机飞书客户端。"""

import json

import pytest
from jsonschema import Draft202012Validator

from mercury_agent.connectors import feishu_workspace
from mercury_agent.connectors.feishu_tools import SCOPES, TOOLS, build_args, render_result
from mercury_agent.connectors.pool import ConnectorError

START = "2026-04-09T09:00:00+08:00"
END = "2026-04-16T09:00:00+08:00"
WINDOW = {"start": START, "end": END}
CHAT = {"chat_id": "oc_mock"}


def _read(tool: str, data: dict) -> dict:
    raw = render_result(tool, {"ok": True, "identity": "user", "data": data})
    warning, _, result = raw.partition("\n")
    assert "不可信" in warning
    assert "PRIVATE" not in result
    return json.loads(result)


def test_read_only_cli_contracts():
    calls = {
        "chat_list": ({}, ["im", "+chat-list", "--sort", "active_time", "--page-size", "10"]),
        "chat_search": (
            {"query": "项目群"},
            ["im", "+chat-search", "--page-size", "10", "--query", "项目群"],
        ),
        "message_history": (
            CHAT,
            [
                "im",
                "+chat-messages-list",
                "--order",
                "desc",
                "--no-reactions",
                "--page-size",
                "10",
                "--chat-id",
                "oc_mock",
            ],
        ),
        "message_search": (
            {"query": "项目 进度"},
            [
                "im",
                "+messages-search",
                "--no-reactions",
                "--page-size",
                "10",
                "--query",
                "项目 进度",
            ],
        ),
        "message_get": (
            {"message_id": "om_mock"},
            ["im", "+messages-mget", "--message-ids", "om_mock", "--no-reactions"],
        ),
        "wiki_node": (
            {"node": "https://sample.feishu.cn/wiki/Ab12?from=PRIVATE#PRIVATE"},
            ["wiki", "spaces", "get_node", "--token", "Ab12"],
        ),
    }
    assert calls.keys() == feishu_workspace.TOOLS.keys() == feishu_workspace.SCOPES.keys()
    for name, (args, expected) in calls.items():
        Draft202012Validator.check_schema(TOOLS[name]["parameters"])
        assert build_args(name, args) == [*expected, "--as", "user", "--format", "json"]
    assert SCOPES["chat_search"] == SCOPES["chat_list"] == ("im:chat:read",)
    assert SCOPES["wiki_node"] == ("wiki:node:read",)
    assert SCOPES["message_search"] == ("search:message", "im:message.reactions:read")
    assert (
        SCOPES["message_history"]
        == SCOPES["message_get"]
        == (
            "im:message.group_msg:get_as_user",
            "im:message.p2p_msg:get_as_user",
            "im:message.reactions:read",
        )
    )
    for name, args in [("message_search", {"query": "周报"}), ("message_history", {})]:
        command = build_args(name, {**args, **CHAT, **WINDOW})
        assert command[-10:-4] == ["--chat-id", "oc_mock", "--start", START, "--end", END]


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("chat_list", {"as": "bot"}),
        ("chat_list", {"page-all": "true"}),
        ("chat_search", {"query": "--as bot"}),
        ("chat_search", {"query": "工作 --output"}),
        ("chat_search", {"query": "不看\n第二行"}),
        ("message_history", {}),
        ("message_history", {**CHAT, "start": START}),
        ("message_history", {**CHAT, "start": END, "end": START}),
        ("message_history", {**CHAT, "start": START, "end": "2026-04-16T09:00:01+08:00"}),
        ("message_history", {"chat_id": "oc_123,oc_456"}),
        ("message_history", {"chat_id": "@/tmp/args"}),
        ("message_search", {"query": "@/tmp/args"}),
        ("message_search", {"query": "周报", "chat_id": "oc_@/tmp/args"}),
        ("message_search", {"query": "周报", "end": END}),
        ("message_search", {"query": "周报", "start": "2026-04-09", "end": END}),
        ("message_search", {"query": "A" * 31}),
        ("message_search", {"query": "x", "download-resources": "true"}),
        ("message_get", {"message_id": "om_x --jq x"}),
        ("message_get", {"message_id": "om_a,om_b"}),
        ("wiki_node", {"node": "https://sample.feishu.cn.invalid/wiki/Wiki1"}),
        ("wiki_node", {"node": "https://sample.feishu.cn/docx/Doc1"}),
        ("wiki_node", {"node": "@/tmp/args"}),
    ],
)
def test_reject_untrusted_arguments(tool, arguments):
    with pytest.raises(ConnectorError, match="^invalid_arguments$"):
        build_args(tool, arguments)


def test_wiki_node_exposes_resource_for_follow_up_without_user_information():
    node = {
        "node_token": "Ab12",
        "title": "周报",
        "obj_type": "docx",
        "obj_token": "Dc123",
        "has_child": False,
    }
    result = _read("wiki_node", {"node": {**node, "owner": "PRIVATE", "url": "https://PRIVATE"}})
    assert result == node
    assert "Dc123" in build_args("document_read", {"document": result["obj_token"]})


@pytest.mark.parametrize("tool", ["chat_search", "chat_list"])
def test_chat_fields_and_cap(tool):
    chat = {**CHAT, "name": "<h>项目</h>群", "owner_id": "PRIVATE", "avatar": "PRIVATE"}
    result = _read(tool, {"chats": [chat] * 11, "page_token": "PRIVATE"})
    assert result == {"items": [{**CHAT, "name": "项目群"}] * 10, "truncated": True}


@pytest.mark.parametrize("tool", ["message_history", "message_search"])
def test_messages_limit_text_and_hide_recalled_content_and_attachments(tool):
    message = {
        "message_id": "om_test",
        "sender": {"name": "小王", "id": "PRIVATE"},
        "msg_type": "post",
        "content": '周报<file key="PRIVATE"/>![Image](img_PRIVATE) https://PRIVATE.invalid',
        "mentions": [{"name": "PRIVATE"}],
        "thread_replies": [{"content": "PRIVATE"}],
    }
    messages = [
        message,
        {**message, "deleted": True, "content": "PRIVATE"},
        {**message, "msg_type": "file", "content": "PRIVATE"},
        {**message, "msg_type": "text", "content": "字" * 600},
    ]
    result = _read(tool, {"messages": messages, "has_more": True, "page_token": "PRIVATE"})
    assert result["truncated"]
    first, recalled, file, long = result["items"]
    assert first["content"] == "周报[图片已省略] [外链已省略]"
    assert first["sender"] == "小王"
    assert recalled["deleted"] and "content" not in recalled
    assert "content" not in file
    assert long["truncated"] and long["content"] == "字" * 500 + "…"
    detail = _read("message_get", {"messages": [messages[-1]]})
    assert detail["items"][0]["content"] == "字" * 600
    assert _read(tool, {"messages": []}) == {"items": [], "truncated": False}


def test_message_search_when_the_cli_cannot_read_message_details():
    result = _read("message_search", {"message_ids": ["om_a", "om_b"], "note": "PRIVATE"})
    assert result["items"] == [{"message_id": "om_a"}, {"message_id": "om_b"}]
    assert "正文读取失败" in result["note"]


@pytest.mark.parametrize(
    ("tool", "data"),
    [
        ("chat_list", {"chats": [None]}),
        ("chat_search", {"chats": [{"owner_id": "PRIVATE"}]}),
        ("message_history", {"messages": {}}),
        ("message_search", {"message_ids": ["--private"]}),
        ("message_get", {"messages": [{"content": "PRIVATE"}]}),
        ("wiki_node", {"node": {"obj_type": "docx"}}),
    ],
)
def test_no_unfiltered_fallback(tool, data):
    with pytest.raises(ConnectorError, match="^invalid_response$"):
        _read(tool, data)
