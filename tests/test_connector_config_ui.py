"""在 Node 中核对连接器页面的试配、工具选择和保存请求，不改动真实配置。"""

import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).parents[1] / "src/mercury_agent/web"


@pytest.mark.skipif(not shutil.which("node"), reason="需要 Node 执行页面脚本")
def test_builtin_search_is_not_a_connector_and_existing_bindings_survive():
    js = r"""
const assert = require("node:assert/strict");
const fields = new Map();
const el = id => {
  if (!fields.has(id)) fields.set(id, {
    children:[], append(...items){this.children.push(...items)},
    replaceChildren(){this.children=[]}, toggleAttribute(){}, hidden:false, style:{}
  });
  return fields.get(id);
};
const window={addEventListener(){}}, Option=class {constructor(text,value){this.value=value}};
const workspaceAccount={id:"owner"}, label={};
const web="volcengine_search_web_search";
const services=[{name:"volcengine_search",authorized:true},{name:"weather",authorized:true}];
const view={items:services, library_available:true, user_id:"owner"};
const endpoint="/api/v1/connectors";
let requests=[], saved;
const agents={agents:["web-search-agent","knowledge-agent"],definitions:[]};
const api=async (path,method,body)=>{
  if(method==="PUT"){saved=body;return body.original}
  if(path.startsWith("/api/v1/agents"))return agents;
  if(path.startsWith("/api/v1/tools"))return [
    {name:web,source_name:"volcengine_search"},
    {name:"weather_get_forecast",source_name:"weather"},
    {name:"search_web"}, {name:"read_source"}
  ];
  requests.push(body);
};
let pending;
function run(fn){pending=fn()}
function resetPreview(){}
async function refresh(){}
"""
    js += (WEB / "tool-presets.js").read_text() + (WEB / "connector-config.js").read_text()
    js += r"""
renderPlan=()=>{};
(async()=>{
  assert.deepEqual(configurableServices(services).map(s=>s.name),["weather"]);
  await loadAgents(true,false);
  assert.equal(el("agentbar").hidden,true);
  assert.equal(dirty(),false);
  assert.deepEqual([...metadata.keys()],["weather_get_forecast"]);
  assert.deepEqual(requests[0].tool_names,["weather_get_forecast"]);
  assert.equal(requests[0].agent_name,null);
  agents.agents.push("personal");
  agents.definitions.push({name:"personal",owner_id:"owner",tool_names:[web],
                            approval_required_tools:[web]});
  await loadAgents(true,false);
  assert.deepEqual(agentSelect.children.map(o=>o.value),["personal",""]);
  assert.deepEqual(configurableNames(draft.keys()),[]);
  draft.set("weather_get_forecast",false);
  assert.equal(dirty(),true);
  commit();await pending;
  assert.deepEqual(saved.tool_names,[web,"weather_get_forecast"]);
  assert.deepEqual(saved.approval_required_tools,[web]);
})().catch(err=>{console.error(err);process.exitCode=1});
"""
    subprocess.run(["node", "-"], input=js, text=True, check=True)
