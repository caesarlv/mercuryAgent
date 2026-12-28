"""图谱页面复用账号登录和权限，点击建图才提交，后台完成后自动显示结果。"""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_async_memory_ui import NODE, run_js

from mercury_agent.api.web import router


@pytest.mark.parametrize("login", [True, False])
def test_graph_workspace(login):
    app = FastAPI()
    app.state.require_api_key = login
    app.include_router(router)
    with TestClient(app) as client:
        response = client.get("/graph")
        assert response.status_code == 200
        assert response.headers["Cache-Control"] == "no-store"
        assert 'href="/graph" id="graphLink"' in client.get("/knowledge").text
        html = response.text
        assert ("mercuryLogin" in html) is login
        assert "MERCURY_GRAPH" not in html and "function confirmBuild" in html
        assert "bolt://" not in html and "<iframe" not in html


@pytest.mark.skipif(not NODE, reason="需要 Node 运行图谱页面脚本")
def test_build_confirm_poll_and_open_version():
    run_js(r"""
const fields = {}, log = [];
const make = tag => Object.assign(new Element(), {tag,dataset:{},style:{setProperty(){}}});
for (const match of readFileSync("graph.html","utf8").matchAll(/\bid="([^"]+)"/g)) {
  fields[match[1]] = make("div");
}
fields.knowledgeLink = make("a");
fields.fileIcon.content = {cloneNode:()=>make("svg")};
fields.confirm.showModal = () => {};
document.createElement = make;
document.createElementNS = (_,tag) => make(tag);
document.getElementById = id => fields[id];
const tick = () => new Promise(resolve=>setImmediate(resolve));
let poll, status = "unbuilt";
async function fetch(path,options){
  const url = new URL(path,"http://localhost");
  assert.equal(url.searchParams.get("user_id"),"alice");
  log.push(options.method+" "+url.pathname);
  const ok = body=>({ok:true,json:async()=>body});
  if(url.pathname.endsWith("/bases"))
    return ok({bases:[{id:"b",name:"研发",can_write:true,document_count:1}]});
  if(options.method==="POST") {
    status = "queued";
    return ok({status});
  }
  const ready = status==="ready";
  return ok({enabled:true,documents:[
    {id:"d",filename:"值班.md",version:3,job_id:"v3",status,updated_at:"2026-01-01"}
  ],entities:ready ? ["林晓","平台"].map(name=>({name,type:"其他",document_ids:["d"]})) : [],
    relations:ready ? [{head:"林晓",relation:"维护",tail:"平台",document_ids:["d"]}] : []});
}
runInNewContext(readFileSync("graph.js","utf8"),{
  document,fetch,URLSearchParams, Option:class {},
  workspaceAccount:{id:"alice"},localStorage:{getItem:()=>"alice"},
  location:{search:""},history:{replaceState(){}},matchMedia:()=>({matches:false}),
  clearTimeout:()=>{poll=null},setTimeout:fn=>{poll=fn}
});
await tick();
assert.equal(fields.jobs.hidden,false);
assert.equal(fields.empty.hidden,false);
const build=fields.documents.querySelector(".primary");
build.onclick();
await fields.confirm.onclose();
assert(log.every(s=>s.startsWith("GET")));
build.onclick();
fields.confirm.returnValue="ok";
await fields.confirm.onclose();
assert.deepEqual(log.filter(s=>s.startsWith("POST")),
  ["POST /api/v1/knowledge/bases/b/versions/v3/graph"]);
assert.match(fields.progress.textContent,/自动刷新/);
status="ready";
await poll();
assert.equal(fields.explore.hidden,false);
assert.equal(fields.focusName.textContent,"林晓");
fields.entities.children[1].onclick();
assert.equal(fields.focusName.textContent,"平台");
assert.equal(fields.relations.querySelector("a").href,"/knowledge?kb=b&version=v3");
assert.equal(poll,null);
""")


def test_append_files_without_leaving_graph():
    run_js(r"""
const fields = {}, uploads=[];
const make=tag=>Object.assign(new Element(), {tag,dataset:{},style:{setProperty(){}}});
for(const m of readFileSync("graph.html","utf8").matchAll(/\bid="([^"]+)"/g))
 fields[m[1]]=make("div");
fields.fileInput.accept=".md,.pdf";
fields.knowledgeLink=make("a");
fields.fileIcon.content={cloneNode:()=>make("svg")};
document.createElement=make;
document.getElementById=id=>fields[id];
let tick,status="none";
async function fetch(path,options){
 const url=new URL(path,"http://localhost");
 const ok=body=>({ok:true,json:async()=>body});
 if(url.pathname.endsWith("/bases"))return ok({bases:[{id:"kb",name:"共享",can_write:true}]});
 if(options.method==="POST"){
  assert.equal(url.pathname,"/api/v1/knowledge/bases/kb/documents");
  uploads.push(options.body.file.name);
  status="indexing";return ok({deduplicated:uploads.length>1});
 }
 return ok({enabled:true,documents:status==="none"?[]:
 [{id:"doc",status,filename:"文档.md",updated_at:"2026-01-01"}],
 index_tasks:status==="indexing"?[{doc_id:"doc",version:1,status:"processing"}]:[],entities:[],relations:[]});
}
runInNewContext(readFileSync("graph.js","utf8"),{
 document,fetch,URLSearchParams,Option:class {},FormData:class {append(k,v){this[k]=v}},
 workspaceAccount:{id:"alice"},localStorage:{getItem:()=>"alice"},location:{search:""},
 history:{replaceState(){}},matchMedia:()=>({matches:false}),clearTimeout:()=>{tick=null},setTimeout:fn=>{tick=fn}
});
await new Promise(resolve=>setImmediate(resolve));
assert.equal(fields.appendFiles.hidden,false);
fields.appendFiles.onclick();
fields.fileInput.onchange({target:{files:["文档.md","第二份.pdf","不支持.bin"].map(name=>({name,size:4}))}});
await fields.startUpload.onclick();
assert.deepEqual(uploads,["文档.md","第二份.pdf"]);
assert.match(fields.uploadMessage.textContent,/已提交 1 份 · 复用 1 份 · 未提交 1 份/);
assert.match(fields.progress.textContent,/自动刷新/);
assert.match(fields.documents.textContent,/正在解析/);
status="failed";await tick();
assert.equal(tick,null);
assert.match(fields.documents.textContent,/重试/);
""")
