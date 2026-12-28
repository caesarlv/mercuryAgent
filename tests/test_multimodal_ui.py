"""用 Node 运行聊天页附件代码。测试不请求 TOS 或模型服务。"""

import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")
WEB = Path(__file__).parents[1] / "src/mercury_agent/web"
pytestmark = pytest.mark.skipif(not NODE, reason="需要 Node 运行前端脚本")

HARNESS = r"""
import assert from "node:assert/strict";
import {File} from "node:buffer";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";
class Element {
  children = [];
  dataset = {};
  classList = {toggle() {}};
  style = {};
  value = "";
  isConnected = true;
  append(...items) { this.children.push(...items); }
  prepend(item) { this.children.unshift(item); }
  replaceChildren(...items) { this.children = items; }
  querySelector() { return new Element(); }
  setAttribute() {}
  focus() {}
}
const elements = new Map();
const $ = key => {
  if (!elements.has(key)) elements.set(key, new Element());
  return elements.get(key);
};
const state = {userId:"alice", agent:"demo", agents:["demo"], mode:"agent", pendingFiles:[]};
const revoked = [];
const requests = [];
const noop = () => {};
const page = {
  state, $, starting:false, userBubble:null, inKnowledge:()=>false, knowledgeUnavailable:()=>false,
  window:{addEventListener:noop},
  document:{createElement:()=>new Element(),querySelectorAll:()=>[]},
  inputEl:$("#input"), sendButton:$("#send"), stopButton:$("#stop"),
  kbSelect:$("#kb"), kbStrategy:$("#strategy"), agentSelect:$("#agent"),
  renderScopeBar:noop, toast:noop, conversationRequest:1, scrollToBottom:noop,
  AbortController, URLSearchParams, FormData, URL:{
    createObjectURL:blob=>"blob:"+blob.size, revokeObjectURL:url=>revoked.push(url)
  },
  addMessage(role) {
    const result = {content:new Element(),meta:new Element(), activity:{finish:noop}};
    if (role==="user") page.userBubble=result;
    return result;
  },
  setThreadId:noop, isNearBottom:()=>true, setAssistantMarkdown:noop, needsRetry:()=>false,
  replyMeta:()=>"Agent",
  agentLabel:()=>"Agent", formatTokenUsage:()=>"", loadConversations:async()=>{}, followAnswer:noop,
};
const pageSource = readFileSync("index.html","utf8");
runInNewContext(pageSource.slice(pageSource.indexOf("    function canSend(message)"),
  pageSource.indexOf("    async function streamAgent(")), page);
const file = name => new File([name],name+".png",{type:"image/png"});
const meta = letter => ({file_id:letter.repeat(32)+".png",filename:"截图.png"});
"""


def run_js(test: str) -> None:
    subprocess.run(
        [NODE, "--input-type=module", "-"],
        cwd=WEB,
        input=HARNESS + test,
        encoding="utf-8",
        check=True,
        timeout=10,
    )


def test_upload_retry_only_resends_failed_image_and_transfers_preview() -> None:
    run_js(r"""
let failures = 0;
page.fetch = async (url,options) => {
  if (url === "/api/v1/files") {
    const name = options.body.get("file").name;
    assert.equal(options.body.get("user_id"),"alice");
    requests.push(name);
    if (name==="bbb.png" && failures++===0) return Response.json({}, {status:503});
    return Response.json(meta(name[0]));
  }
  requests.push(JSON.parse(options.body));
  return Response.json({answer:"OK"});
};
page.addPendingFiles([file("delete")]);
$("#attachStrip").children[0].children[2].onclick();
assert.equal(page.canSend(""), false);
assert.deepEqual(revoked, ["blob:6"]);
page.addPendingFiles([file("aa"),file("bbb")]);
await Promise.all([page.sendMessage(""),page.sendMessage("")]);
assert.equal(state.busy,false);
assert.equal(state.pendingFiles.length,2);
assert.deepEqual(requests,["aa.png","bbb.png"]);
await page.sendMessage("");
assert.equal(state.pendingFiles.length,0);
assert.deepEqual(requests.slice(0,3),["aa.png","bbb.png","bbb.png"]);
assert.deepEqual(requests[3].attachments,[meta("a").file_id,meta("b").file_id]);
assert.equal(requests[3].message,"请描述这些图片。");
assert.equal(page.userBubble.content.children[0].children.length,2);
assert.deepEqual(revoked, ["blob:6"]);
page.releaseMessageImages();
assert.deepEqual(revoked, ["blob:6","blob:2","blob:3"]);
""")


def test_history_uses_local_authenticated_route_and_ignores_stale_response() -> None:
    run_js(r"""
const button = new Element();
button.dataset.fileId = meta("a").file_id;
let signal;
page.fetch = async (url,options) => {
  assert.equal(url,"/api/v1/files/"+button.dataset.fileId+"?user_id=alice");
  assert.equal(options.redirect,"error");
  assert.equal(options.mode,"same-origin");
  signal = options.signal;
  return new Response(file("old"));
};
const delayed = page.loadMessageImage(button);
page.releaseMessageImages();
await delayed;
assert.equal(signal.aborted,true);
assert.equal(button.children.length,0);
await page.loadMessageImage(button);
assert.equal(button.children[0].src,"blob:3");
const missing = new Element();
page.fetch = async () => new Response(null,{status:404});
await page.loadMessageImage(missing);
assert.equal(missing.textContent,"图片不可用");
page.releaseMessageImages();
assert.deepEqual(revoked,["blob:3"]);
""")
