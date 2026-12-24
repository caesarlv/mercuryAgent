"""在 Node 中运行页面脚本。只模拟 DOM、计时器和接口，不启动服务。"""

import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).parents[1] / "src/mercury_agent/web"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(not NODE, reason="需要 Node 运行前端脚本")

DOM = r"""
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";

class Element {
  children = [];
  value = "";
  text = "";
  classList = {toggle() {}};
  set textContent(value) { this.text = value ?? ""; this.children = []; }
  get textContent() { return this.text + this.children.map(c => c.textContent).join(""); }
  get childElementCount() { return this.children.length; }
  append(...items) { this.children.push(...items); }
  prepend(item) { this.children.unshift(item); }
  replaceChildren(...items) { this.text = ""; this.children = items; }
  attachShadow() { return this.shadowRoot = new Element(); }
  querySelector(selector) {
    for (const child of this.children) {
      if ("." + child.className === selector || child.tag === selector) return child;
      const found = child.querySelector(selector);
      if (found) return found;
    }
    return null;
  }
  add(option) { if (option.selected || !this.value) this.value = option.value; }
  reset() {}
  focus() {}
  scrollIntoView() {}
  setAttribute() {}
  removeAttribute() {}
  toggleAttribute() {}
}
const document = {createElement: tag => Object.assign(new Element(), {tag})};
"""


def run_js(script):
    subprocess.run(
        [NODE, "--input-type=module", "-"],
        cwd=WEB,
        input=DOM + script,
        check=True,
        encoding="utf-8",
        timeout=10,
    )


def test_chat_hides_empty_events_and_keeps_decisions():
    run_js(r"""
const page = {document, URL};
runInNewContext(readFileSync("activity.js", "utf8"), page);
function trace() {
  const parent = new Element();
  const activity = page.createActivity(parent);
  const [host] = parent.children;
  const rows = host.shadowRoot.querySelector(".list");
  const headline = host.shadowRoot.querySelector(".headline");
  return {activity, host, rows, headline};
}
const empty = trace();
empty.activity.push("memory_retrieved", {count: 0, status: "ok"});
empty.activity.push("memory_queued", {job_id: "legacy"});
empty.activity.push("memory_saved", {count: 0});
empty.activity.push("memory_unchanged", {count: 0});
empty.activity.finish();
assert.ok(empty.host.hidden);
assert.equal(empty.rows.childElementCount, 0);

for (const [type, data] of [
  ["memory_retrieved", {count: 0, status: "unavailable"}],
  ["memory_save_failed", {}],
  ["tool_finished", {tool_name: "memory_add", status: "failed"}],
]) {
  const failure = trace();
  failure.activity.push(type, data);
  failure.activity.finish();
  assert.ok(!failure.host.hidden);
  assert.match(failure.headline.textContent, /未完成|暂不可用/);
}

const {activity, host, rows, headline} = trace();
activity.push("memory_retrieved", {count: 1, origins: ["profile"]});
activity.push("tool_finished", {tool_name: "memory_delete", status: "waiting_approval"});
activity.finish();
assert.ok(!host.hidden);
assert.match(headline.textContent, /已参考默认天气城市/);
assert.equal(rows.childElementCount, 1);
const action = {source: "explicit", action: "delete"};
activity.push("memory_saved", {...action, count: 1});
assert.match(headline.textContent, /已删除记忆/);
activity.push("memory_unchanged", {...action, status: "rejected", count: 0});
assert.match(headline.textContent, /已取消/);
assert.match(rows.textContent, /已删除记忆/);

for (const status of ["failed", "rejected", "unchanged"]) {
  const t = trace();
  if (status !== "unchanged")
    t.activity.push("tool_finished", {tool_name: "memory_delete", status: "failed"});
  const type = status === "failed" ? "memory_save_failed" : "memory_unchanged";
  t.activity.push(type, {...action, status, count: 0});
  t.activity.finish();
  assert.equal(t.rows.childElementCount, 1);
  assert.match(t.headline.textContent, {
    failed: /未完成/, rejected: /已取消/, unchanged: /内容相同/
  }[status]);
}
""")


def test_review_one_turn_and_poll_local_results_before_index():
    run_js(r"""
const html = readFileSync("memories.html", "utf8");
const fields = {};
for (const [tag, id] of html.matchAll(/<[^>]*\bid="([^"]+)"[^>]*>/g)) {
  fields[id] = Object.assign(new Element(), {hidden: tag.includes(" hidden")});
}
const ledger = {
  mode: "read_write", auto_capture_enabled: true, session_enabled: true, waiting_sessions: 1,
  jobs: [{id: "old", status: "done", count: 2}], cards: [], changes: []
};
let poll, request, personal = [];
const main = new Element();
const tick = () => new Promise(resolve => setImmediate(resolve));
Object.assign(document, {
  getElementById: id => fields[id], querySelector: () => main, addEventListener() {}
});
async function fetch(url, {method, body}) {
  const path = url.pathname.slice("/api/v1/".length);
  if (path === "memories/sessions/review") {
    request = {method, ...JSON.parse(body)};
    ledger.waiting_sessions = 0;
    ledger.jobs.unshift({id: "new", status: "queued"});
  }
  const result = {
    agents: {agents: ["agent-common"], definitions: [{name: "agent-common"}],
             memory_available: true},
    "memories/preferences": {profile: {}},
    "memories/personal": {results: personal},
    "memories/ledger": ledger,
    "memories/sessions/review": {queued: 1}
  }[path];
  assert.ok(result, path);
  return {ok: true, json: async () => structuredClone(result)};
}
runInNewContext(html.split("<script>")[1].split("</script>")[0], {
  document, URL, URLSearchParams, fetch, workspaceAccount: {id: "test", locked: true},
  location: {origin: "https://example.invalid", search: ""},
  Option: function(label, value, _, selected) { return {value, selected}; },
  setTimeout: callback => { poll = callback; }, clearTimeout: () => { poll = null; }
});
await tick();
assert.equal(fields.notice.textContent, "");
assert.ok(!fields.sessionPanel.hidden && !fields.reviewSessions.disabled);
assert.match(fields.sessionHelp.textContent, /10 分钟.*24 轮.*1 轮/);
assert.match(fields.jobs.textContent, /变更 2 条/);
fields.reviewSessions.onclick();
await tick();
assert.deepEqual(request, {method: "POST", agent_name: "agent-common"});
assert.ok(fields.reviewSessions.disabled && fields.jobDetails.open);
assert.match(fields.jobs.textContent, /排队中/);

personal = [{origin: "card", scope: "user", kind: "fact", memory: "喝黑咖啡",
             evidence: "咖啡不加糖"}];
ledger.jobs[0] = {id: "new", status: "done", stats: {
  turns: 1, added: 1, updated: 0, merged: 0, retracted: 0, skipped: 1, reason: "证据不足"
}};
ledger.index_sync = {pending: 1, failed: 0};
await poll();
await tick();
assert.match(fields.jobs.textContent, /处理 1 轮.*新增 1 条.*更新 0 条/);
assert.match(fields.jobs.textContent, /合并 0 条.*撤回 0 条.*跳过 1 条.*证据不足/);
assert.match(fields.items.textContent, /喝黑咖啡.*咖啡不加糖/);
assert.match(fields.indexSync.textContent, /同步中/);
ledger.index_sync = {pending: 0, failed: 1};
await poll();
assert.match(fields.indexSync.textContent, /同步失败.*本地记忆仍可/);
assert.equal(poll, null);

assert.ok(fields.reviewSuggestions.hidden);
ledger.cards = [{state:"pending", kind:"preference", source:"suggestion",
  topic:"讲解方式", content:"对照 Java 讲解", scope:"user", target:"", created:Date.now()}];
await fields.reloadLedger.onclick();
assert.equal(fields.reviewSuggestions.textContent, "查看 1 条待确认建议");
fields.reviewSuggestions.onclick();
assert.ok(fields.moreSettings.open);
assert.equal(fields.stateFilter.value, "pending");
assert.match(fields.cards.textContent, /对照 Java 讲解.*确认采用.*拒绝/);
ledger.waiting_sessions = 1;
ledger.session_idle_seconds = 45;
ledger.session_max_turns = 7;
await fields.reloadLedger.onclick();
assert.match(fields.sessionHelp.textContent, /45 秒.*7 轮/);
ledger.auto_capture_enabled = false;
await fields.reloadLedger.onclick();
assert.ok(fields.reviewSessions.disabled);
assert.match(fields.sessionInfo.textContent, /关闭自动整理/);
ledger.auto_capture_enabled = true;
ledger.session_enabled = false;
for (const [mode, seconds, message] of [
  ["read", 600, /未开启记忆写入/], ["write", 600, /单轮/], ["read_write", 0, /单轮/]
]) {
  ledger.mode = mode;
  ledger.session_idle_seconds = seconds;
  await fields.reloadLedger.onclick();
  assert.ok(fields.reviewSessions.disabled);
  assert.match(fields.sessionInfo.textContent, message);
}
""")
