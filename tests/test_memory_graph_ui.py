"""用 Node 执行图谱页面实际脚本，隔离用户、来源和 Agent，所有接口均为替身。"""

import pytest
from test_async_memory_ui import NODE, run_js

pytestmark = pytest.mark.skipif(not NODE, reason="需要 Node 运行图谱页面脚本")

PAGE = r"""
const fields = {}, log = [], events = {};
const make = tag => {
  const node = Object.assign(new Element(), {tag,dataset:{},style:{setProperty(){}}});
  node.setAttribute = (k,v) => {node[k]=v};
  node.toggleAttribute = (k,on) => {node[k]=on};
  node.focus = () => {node.focused=true};
  return node;
};
for(const match of readFileSync("graph.html","utf8").matchAll(/\bid="([^"]+)"/g))
  fields[match[1]]=make("div");
fields.viewSwitch.hidden = false;
fields.knowledgeLink = make("a");
fields.fileIcon.content = {cloneNode:()=>make("svg")};
fields.confirm.showModal = () => {fields.confirm.open=true};
fields.confirm.close = () => {fields.confirm.open=false};
document.createElement = make;
document.createElementNS = (_,tag) => make(tag);
document.getElementById = id => fields[id];
let poll, url, delayed, actor="alice", status="failed", empty=false, forbidden=false;
const tick = () => new Promise(resolve=>setImmediate(resolve));
const definitions = [
  ["knowledge-agent","read_write"],["web-search-agent","read_write"],
  ["denied","off"],["only-write","write"],["reader","read"],
  ["agent-common","read_write"],["unpublished","read_write"],
].map(([name,memory_mode])=>({name,memory_mode}));
const agents = {definitions, memory_available:true, agents:definitions.slice(0,-1).map(d=>d.name)};
const memory = (memory_id,content,status,scope="user") => ({
  memory_id,content,status,scope,kind:"fact",created:"2026-07-01",entity_count:2,relation_count:1
});
const ok = body => ({ok:true,status:200,json:async()=>body});
const response = agent => {
  const memories = empty ? [] : [
    memory("1","未完成",status),
    memory("2",agent+" 小林参与活动 <img src=x>","ready","project"),
  ];
  return ok({enabled:true,unavailable:false,truncated:false,memories,
    entities:empty ? [] : ["小林","活动"].map(name=>({name,type:"其他",memory_ids:["2"]})),
    relations:empty ? [] : [{head:"小林",relation:"参与",tail:"活动",memory_ids:["2"]}]});
};
async function fetch(path,options){
  const {pathname,searchParams:p} = new URL(path,"https://example.invalid");
  assert.equal(p.get("user_id"),"alice");
  log.push({pathname,p,method:options.method});
  if(pathname==="/api/v1/agents")return ok(agents);
  if(pathname==="/api/v1/knowledge/bases")return ok({bases:[{id:"kb",name:"资料",can_write:true}]});
  if(pathname==="/api/v1/knowledge/bases/kb/graph")
    return ok({enabled:true,documents:[{id:"d",job_id:"v",version:2,status:"unbuilt",
      updated_at:"2026-05-01",filename:"排班.md"}],entities:[],relations:[]});
  if(pathname==="/api/v1/memories/graph/1/retry"){
    assert.equal(p.get("agent_name"),"agent-common");
    assert.equal(options.method,"POST");
    status="queued";
    return ok({status});
  }
  assert.equal(pathname,"/api/v1/memories/graph");
  if(forbidden)return {ok:false,status:403,json:async()=>({error:{message:"未授权"}})};
  if(delayed)return delayed();
  return response(p.get("agent_name"));
}
function start(search="?view=memory&agent=agent-common") {
  runInNewContext(readFileSync("graph.js","utf8"),{
    document,fetch,URLSearchParams,Option:class{constructor(label,value){this.label=label;this.value=value}},
    workspaceAccount:{id:"alice"},localStorage:{getItem:()=>actor},
    window:{addEventListener:(event,handler)=>events[event]=handler},
    location:{search},history:{replaceState:(_,__,path)=>url=path},
    matchMedia:()=>({matches:false}),clearTimeout:()=>{poll=null},setTimeout:fn=>{poll=fn}
  });
  return tick();
}
"""


def test_personal_graph_selection_sources_and_filters():
    run_js(
        PAGE
        + r"""
await start();
assert.deepEqual(fields.agent.children.map(o=>o.value),["reader","agent-common"]);
assert.equal(fields.agent.value,"agent-common");
assert.equal(url,"/graph?view=memory&agent=agent-common");
assert.equal(fields.library.href,"/memories?agent_name=agent-common");
assert.match(fields.documents.textContent,/小林参与活动 <img src=x>/);
assert.match(fields.documents.textContent,/项目/);
assert.match(fields.documents.textContent,/对话整理/);
assert.equal(fields.documents.querySelector("img"),null);
const edge=fields.drawing.children[0].children.find(n=>n.class==="edge");
edge.onclick();
assert(fields.documents.children[1].focused);
assert(fields.documents.children[1]["data-selected"]);
assert(!fields.documents.children[0]["data-selected"]);
fields.docFilter.value="2";
fields.term.value="  小林  ";
await fields.docFilter.onchange();
assert.equal(log.at(-1).p.get("memory_id"),"2");
assert.equal(log.at(-1).p.get("q"),"小林");
assert(!log.at(-1).p.has("document_id"));
await fields.reset.onclick();
assert(!log.at(-1).p.has("memory_id"));
assert(!log.some(item=>item.pathname.includes("/knowledge")));
fields.agent.value="reader";
await fields.agent.onchange();
assert.equal(log.at(-1).p.get("agent_name"),"reader");
assert.equal(fields.documents.querySelector(".primary"),null);
assert.match(fields.progress.textContent,/只读/);
empty=true;
await fields.refresh.onclick();
assert.match(fields.emptyBody.textContent,/历史记忆不会自动补建/);
assert(fields.results.hidden && fields.jobs.hidden);
"""
    )


def test_retry_requires_explicit_confirmation_and_poll_only_reads():
    run_js(
        PAGE
        + r"""
await start();
const retry=fields.documents.querySelector(".primary");
assert.equal(retry.textContent,"重试");
retry.onclick();
await fields.confirm.onclose();
assert(log.every(x=>x.method==="GET"));
retry.onclick();
fields.confirm.returnValue="ok";
await fields.confirm.onclose();
assert.match(fields.progress.textContent,/自动刷新/);
status="running";
await poll();
assert.match(fields.documents.textContent,/建图中/);
status="failed";
await poll();
assert.equal(poll,null);
assert.match(fields.documents.textContent,/建图失败/);
assert.deepEqual(log.filter(x=>x.method==="POST").map(x=>x.pathname),
  ["/api/v1/memories/graph/1/retry"]);
"""
    )


def test_agent_and_view_switches_discard_old_results():
    run_js(
        PAGE
        + r"""
await start();
let done;
delayed=()=>new Promise(resolve=>done=resolve);
const old=fields.refresh.onclick();
delayed=null;
fields.agent.value="reader";
await fields.agent.onchange();
done(response("old-agent"));
await old;
assert.match(fields.documents.textContent,/reader/);
assert.doesNotMatch(fields.documents.textContent,/old-agent/);
delayed=()=>new Promise(resolve=>done=resolve);
const outdated=fields.refresh.onclick();
await fields.docView.onclick();
done(response("old-memory"));
await outdated;
assert.equal(url,"/graph?kb=kb");
assert(fields.agent.hidden && !fields.kb.hidden);
assert.match(fields.documents.textContent,/排班.md/);
assert.doesNotMatch(fields.documents.textContent,/old-memory/);
assert.equal(fields.drawing.children.length,0);
delayed=null;
await fields.memoryView.onclick();
assert.equal(fields.agent.value,"reader");
assert.doesNotMatch(fields.documents.textContent,/排班.md/);
assert.equal(fields.knowledgeLink.href,"/knowledge?kb=kb");
"""
    )


@pytest.mark.parametrize("change", ["forbidden", "storage", "during_request"])
def test_account_switch_or_revocation_erases_stale_results(change):
    run_js(
        PAGE
        + f'const change="{change}";'
        + r"""
await start();
assert.match(fields.documents.textContent,/小林/);
if(change==="forbidden"){
  forbidden=true;
  await fields.refresh.onclick();
  assert.match(fields.notice.textContent,/未授权/);
} else if(change==="storage") {
  actor="bob";
  events.storage();
} else {
  delayed=async()=>{actor="bob";return response("旧账号")};
  await fields.refresh.onclick();
}
assert(fields.jobs.hidden && fields.results.hidden);
assert.equal(fields.documents.children.length,0);
assert.equal(fields.entities.children.length,0);
assert.equal(fields.drawing.children.length,0);
assert.equal(fields.focusName.textContent,"");
assert.equal(fields.relations.children.length,0);
"""
    )


def test_invalid_agent_does_not_fall_back_to_another_agent():
    run_js(
        PAGE
        + r"""
await start("?view=memory&agent=only-write");
assert.deepEqual(log.map(x=>x.pathname),["/api/v1/agents"]);
assert.match(fields.notice.textContent,/不可用/);
assert(fields.jobs.hidden && fields.results.hidden);
"""
    )
