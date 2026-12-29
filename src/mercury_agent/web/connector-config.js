// 预览与真实会话共享服务端选择逻辑。只有用户保存时才走 Agent 发布接口。
const agentSelect = el("agent");
let catalog, original, draft, lastPlan, pickerDraft, readOnlyPicker;
let metadata = new Map();
// 专用运行时有固定工具流程。平台内置搜索仍可在 Agent 编辑页管理。
const specialNames = new Set(["knowledge-agent"]);
const builtins = new Set(["volcengine_search_web_search"]);
const configurableServices = items => items.filter(item=>item.name!=="volcengine_search");
const configurableNames = names => [...names].filter(name=>!builtins.has(name));
let baseline, libraryDefault;
const toolTitles = {
  search_tools:"查找其他工具",
  knowledge_search:"共享知识库",query_agent_library:"专属知识库",ask_knowledge_agent:"知识库问答",
  graph_search:"知识图谱",volcengine_search_web_search:"联网搜索", memory_search:"查询个人记忆",
  memory_add:"保存个人记忆",delegate_private_agent:"委派子 Agent",read_file:"读取技能说明",
  read_result:"续读工具结果",count_words:"统计词数"
};
function icon(name) {
  const paths = {
    weather:"M5 11a5 5 0 0 1 10-3M8 1v2M1 8h2M3 3l1.5 1.5M15 3l-1 1M7.5 20a4 4 0 0 1-.2-8 6 6 0 0 1 11.4 1 3.5 3.5 0 1 1 .2 7Z",
    local_filesystem:"M2 7V5q0-2 2-2h5l3 3h8q2 0 2 2v10q0 2-2 2H4q-2 0-2-2Z M2 10h20",
    globe:"M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M2 12h20M12 2c6 5 6 15 0 20-6-5-6-15 0-20Z",
    search_tools:"M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0M15 15l6 6M7 10h6M10 7v6",
    graph_search:"M15 5a3 3 0 1 1-6 0 3 3 0 1 1 6 0ZM8 18a3 3 0 1 1-6 0 3 3 0 1 1 6 0ZM22 18a3 3 0 1 1-6 0 3 3 0 1 1 6 0ZM6 15l5-7M18 15l-5-7M8 18h8",
    file:"M5 3h10l4 4v14H5ZM14 3v5h5M9 12h6M9 16h5"
  };
  const tile=node("span",null,"tile "+name);
  const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
  svg.setAttribute("viewBox","0 0 24 24"); svg.setAttribute("aria-hidden","true");
  const path=document.createElementNS(svg.namespaceURI,"path");
  path.setAttribute("d",paths[name] || (["volcengine_search","volcengine_search_web_search"].includes(name)?paths.globe:paths.file));
  svg.append(path);tile.append(svg);return tile;
}
function renderBudget(limits) {
  const box=el("budget"); box.replaceChildren();
  const fmt=n=>n.toLocaleString("zh-CN")+" 字符";
  const rows=[
    ["工具发现", "每轮 "+limits.searches+" 次 · 每次最多 "+limits.matches+" 个"],
    ["工具定义",limits.top_k+" 个以内 · "+fmt(limits.schema)],
    ["工具结果",fmt(limits.context)],["历史对话",fmt(limits.history)]
  ];
  rows.push(["模型窗口",limits.window_tokens
    ? "最多 "+limits.window_tokens.toLocaleString("zh-CN")+" tokens" : "按当前模型估算"]);
  if(limits.summary){
    rows.push(["摘要与任务记录","各最多 "+fmt(limits.summary)]);
    if(limits.summary_trigger&&limits.summary_target){
      const pct=n=>n.toLocaleString("zh-CN",{style:"percent",maximumFractionDigits:1});
      rows.push(["输入占用",pct(limits.summary_trigger)+" 触发 · 目标 "+pct(limits.summary_target)]);
    }
  }
  for(const [title,value] of rows){
    const row=node("div");row.append(node("span",title),node("strong",value));box.append(row);
  }
  el("storageInfo").textContent="单次工具结果超过 "+fmt(Math.min(limits.inline,limits.context))+" 时，正文暂存到工作区，模型通过 read_result 分页续读。有效期 "+limits.ttl/60+" 分钟，工作区容量 "+limits.quota+" MiB。";
}
function tabStats(active){
  el("configuration").hidden=active;
  el("execution").hidden=!active;
  el("configTab").setAttribute("aria-pressed",String(!active));
  el("statsTab").setAttribute("aria-pressed",String(active));
}
el("configTab").onclick=()=>tabStats(false);
el("statsTab").onclick=()=>tabStats(true);
function titleOf(name){return toolTitles[name] || metadata.get(name)?.title || name}
function toolRow(name, tag, detail){
  const item=metadata.get(name);
  const line=node("div",null,"tool");
  const info=node("div");
  const title=titleOf(name);
  info.append(node("strong",title));
  if(title!==name)info.append(node("small",name));
  if(detail)info.append(node("small",detail));
  line.append(icon(toolTitles[name]?name:item?.source_name||name),info);
  if (tag) line.append(node("span",tag,"badge"));
  return line;
}
function stored(def) {
  const approvals=new Set(def?.approval_required_tools);
  return new Map((def?.tool_names||[]).map(n=>[n,approvals.has(n)]));
}
function dirty(){
  if (!draft) return false;
  if (!original && el("library").checked!==libraryDefault) return true;
  const saved=baseline;
  return draft.size!==saved.size || [...draft].some(([n,v])=>saved.get(n)!==v);
}
function discardOK(){return !dirty()||confirm("放弃当前未保存的工具配置？")}
window.addEventListener("beforeunload",event=>{if(dirty()){event.preventDefault();event.returnValue=""}});
function editable(){
  return !original || original.owner_id===workspaceAccount.id || (!original.owner_id&&catalog.can_manage_shared);
}
function selectAgent(name){
  original=catalog.definitions.find(d=>d.name===name);
  draft=stored(original);
  el("libraryOption").hidden=!!original||!view.library_available;
  el("library").checked=!original&&view.library_available;
  if(!original){
    // 试配只挑选已授权的只读工具。保存需要单独填写名称并提交。
    for(const n of ["graph_search","weather_get_forecast","weather_get_alerts","count_words"]){
      if(metadata.get(n)?.authorized && (n!=="graph_search"||view.library_available)) draft.set(n,false);
    }
    el("model").value=catalog.definitions[0]?.model||"";
  }
  agentSelect.value=original?.name||"";
  baseline=new Map(draft);
  libraryDefault=el("library").checked;
  const trialOnly=!catalog.agents.length;
  el("agentPanel").toggleAttribute("data-trial",trialOnly);
  el("agentTitle").textContent=trialOnly?"工具试配":"Agent 工具";
  el("agentbar").hidden=trialOnly;
  el("trialActions").hidden=!trialOnly;
  el(trialOnly?"trialActions":"agentbar").append(el("configure"));
  el("configure").textContent=editable()?"配置工具":"查看配置";
  el("newDraft").hidden=!original;
  el("more").hidden=!original||!editable();
  if(original)el("editAgent").href="/agents/edit?"+new URLSearchParams({name:original.name});
  el("scope").textContent=!original?"先预览模型能用的工具，满意后再创建个人 Agent。":
    editable()?"":"此共享 Agent 的工具由管理员配置。";
  el("query").value="";
  return preview();
}
async function loadAgents(myself,keep){
  const current=keep?original?.name:"";
  draft=null; original=null;lastPlan=null; metadata.clear();
  el("agentPanel").hidden=!myself;
  el("configuration").style.gridTemplateColumns=myself?"":"1fr";
  el("plan").hidden=true;
  el("draftbar").hidden=true;
  if(!myself)return;
  const params="?"+new URLSearchParams({user_id:workspaceAccount.id});
  const [agents,tools]=await Promise.all([api("/api/v1/agents"+params),api("/api/v1/tools"+params)]);
  catalog={...agents,agents:agents.agents.filter(n=>!specialNames.has(n))};
  for (const t of tools) {
    if(builtins.has(t.name)||t.source_name==="volcengine_search")continue;
    const op=t.upstream_name||t.name;
    const preset=presets.find(([source,,,ops])=>source===t.source_name&&Object.hasOwn(ops,op));
    const server=view.items.find(i=>i.name===t.source_name);
    metadata.set(t.name,{...t,title:preset?.[3][op]||op,confirm:preset?.[2]??true,
      authorized:t.source_type==="python"||!!server?.authorized,
      group:label[t.source_name]||server?.name||"内置能力"});
  }
  agentSelect.replaceChildren();
  for(const name of catalog.agents){
    const def=catalog.definitions.find(d=>d.name===name);
    const title=def?.display_name||name;
    agentSelect.append(new Option(title+(def?.owner_id?" · 个人":" · 共享"),name));
  }
  agentSelect.append(new Option("新 Agent · 试配草稿",""));
  const preferred=catalog.agents[0]||"";
  await selectAgent(catalog.agents.includes(current)?current:preferred);
}
function renderPlan(data,query){
  lastPlan=data;
  el("plan").hidden=false;
  const initial=el("initial");initial.replaceChildren();
  el("initialSize").textContent=data.initial.length+" 个工具";
  for(const n of data.initial){
    const tag=draft.get(n)?"需确认":n==="search_tools"?"系统":builtins.has(n)?"Agent 内置":"直接使用";
    initial.append(toolRow(n,tag));
  }
  if(!data.initial.length)initial.append(node("small","还没有可用工具。请配置工具或检查授权。"));
  el("discovery").hidden=false;
  const changes=dirty();
  el("draftbar").hidden=!!original&&!changes;
  const selected=configurableNames(draft.keys());
  const approvals=selected.filter(n=>draft.get(n)).length;
  el("draftState").textContent="勾选 "+selected.length+" 个工具"+(approvals?" · "+approvals+" 个需确认":"")+(changes?" · 未保存":"");
  el("save").textContent=original?"保存配置":"创建个人 Agent";
  el("discard").hidden=!catalog.agents.length&&!changes;
  el("discard").textContent=catalog.agents.length?"放弃":"重置";
  const alerts=[];
  const unbound=!(el("library").checked||original?.private_knowledge||original?.knowledge_base_ids.length||original?.knowledge_delegate);
  if(draft.has("graph_search") && unbound){
    alerts.push("知识图谱需要绑定知识库才能查询实体关系。");
  }
  if(draft.has("knowledge_search") && unbound){
    alerts.push("共享知识库检索需要绑定知识库才会返回原文。");
  }
  for (const [key,hint] of [["blocked","待绑定凭据"],["missing","工具未注册"],["oversize","单个工具超出定义预算"]]){
    if(data[key].length) alerts.push(hint+" · "+data[key].map(titleOf).join("、"));
  }
  el("warning").textContent=alerts.join("。");
  el("showBound").textContent="查看 "+data.deferred.length+" 个工具 ›";
  el("showBound").disabled=!data.deferred.length;
  el("previewForm").hidden=!data.deferred.length;
  el("explanation").textContent=data.deferred.length?"用关键词模拟 search_tools，仅查本地目录，不调用模型或执行工具。":"当前没有按需工具，可在配置中添加。";
  el("examples").replaceChildren();
  const samples=data.deferred.filter(n=>metadata.has(n)).slice(0,3);
  for(const name of samples)button(el("examples"),titleOf(name),()=>{
    el("query").value=titleOf(name);el("previewForm").requestSubmit();
  });
  if(!query)return;
  const matches=data.items.filter(t=>!t.direct);
  el("previewInfo").textContent=matches.length?
    "新加载 "+matches.length+" 个工具 · 下一次请求共 "+data.after.length+" 个 · 业务工具定义 "+data.after_chars.toLocaleString()+" 字符":
    "没有匹配的可加载工具。试试完整工具名，或检查勾选范围和授权。";
  for(const hit of matches){
    const row=toolRow(hit.name,draft.get(hit.name)?"需确认":"搜索命中");
    const detail=node("details");
    detail.append(node("summary","匹配详情"),node("small",metadata.get(hit.name)?.description||titleOf(hit.name)));
    if(hit.score!=null)detail.append(node("small","BM25 "+hit.bm25.toFixed(3)+" · 余弦 "+hit.cosine.toFixed(3)+" · RRF "+hit.score.toFixed(4)));
    row.querySelector("div").append(detail);el("output").append(row);
  }
  if(matches.length)el("output").append(node("small","下一次请求 · "+data.after.map(titleOf).join("、")));
}
async function preview(query=""){
  resetPreview();
  const data=await api(endpoint+"/preview","POST",{user_id:view.user_id,agent_name:original?.name||null,query,
    private_knowledge:!original&&el("library").checked,...(!original||dirty()?{tool_names:[...draft.keys()]}:{})});
  renderPlan(data,query);
}
agentSelect.onchange=()=>{
  const name=agentSelect.value;
  if(!discardOK()){agentSelect.value=original?.name||"";return}
  el("plan").hidden=true;el("draftbar").hidden=true;
  run(()=>selectAgent(name),"正在读取工具配置…");
};
el("newDraft").onclick=()=>{
  if(discardOK())run(()=>selectAgent(""),"正在准备试配…");
};
el("discard").onclick=()=>run(()=>selectAgent(original?.name||catalog.agents[0]));
el("library").onchange=()=>run(()=>preview(el("query").value.trim()),"正在核对知识库配置…");
el("query").oninput=resetPreview;
el("previewForm").onsubmit=event=>{
  event.preventDefault();
  const query=el("query").value.trim();
  if(query)run(()=>preview(query),"正在检索本地目录…");
};
function picker(server=null, readOnly=false){
  readOnlyPicker=readOnly||!editable();
  pickerDraft=new Map(draft);
  const deferred=server===true;
  const sourceItem=typeof server==="string"&&view.items.find(s=>s.name===server);
  const filtered=deferred?lastPlan.deferred:sourceItem?sourceItem.tools:configurableNames(new Set([...metadata.keys(),...pickerDraft.keys()]));
  el("pickerTitle").textContent=deferred?"按需发现的工具":sourceItem?(label[server]||server):readOnlyPicker?"当前工具配置":"配置工具";
  el("apply").hidden=readOnlyPicker;
  el("cancelPicker").textContent=readOnlyPicker?"关闭":"取消";
  const box=el("options");
  function updateCount(){
    const selected=configurableNames(pickerDraft.keys());
    el("picked").textContent=readOnlyPicker?filtered.length+" 个工具":"已选 "+selected.length+" 个 · "+selected.filter(n=>pickerDraft.get(n)).length+" 个需确认";
  }
  function render(){
    box.replaceChildren();
    const query=el("filter").value.trim().toLowerCase();
    const groups=new Map();
    for(const name of filtered){
      const info=metadata.get(name);
      const group=info?.group||"其他工具";
      if(![titleOf(name),name,group,info?.description||""].join(" ").toLowerCase().includes(query))continue;
      if(!groups.has(group))groups.set(group,[]);
      groups.get(group).push(name);
    }
    for(const [group,names] of groups){
      if(!sourceItem)box.append(node("h3",group+" · "+names.length));
      for(const name of names){
        const info=metadata.get(name);
        if(readOnlyPicker){
          const tag=sourceItem&&!sourceItem.authorized?"待绑定":pickerDraft.get(name)?"需确认":
            lastPlan?.initial.includes(name)?"首轮可用":lastPlan?.deferred?.includes(name)?"按需发现":
            pickerDraft.has(name)?"已选":"";
          const row=toolRow(name,tag);
          if(info?.description){
            const d=node("details");
            d.append(node("summary","工具说明"),node("small",info.description));
            row.querySelector("div").append(d);
          }
          box.append(row);continue;
        }
        const row=node("div",null,"tool"),choice=node("label"),title=node("span",titleOf(name));
        const toggle=node("input");toggle.type="checkbox";toggle.checked=pickerDraft.has(name);
        const approval=node("label"),ask=node("input");ask.type="checkbox";
        ask.checked=pickerDraft.get(name)??info?.confirm??true;
        toggle.disabled=!toggle.checked&&!info?.authorized;
        ask.disabled=!toggle.checked;
        title.append(node("code",name));
        if(!info?.authorized)title.append(node("small","未授权或未注册","error"));
        choice.append(toggle,title);approval.append(ask,"执行前确认");
        toggle.onchange=()=>{
          ask.disabled=!toggle.checked;
          if(toggle.checked)pickerDraft.set(name,ask.checked);else pickerDraft.delete(name);
          updateCount();
        };
        ask.onchange=()=>{pickerDraft.set(name,ask.checked);updateCount()};
        row.append(choice,approval);box.append(row);
      }
    }
    if(!box.childElementCount)box.append(node("p",filtered.length?"无匹配工具":"目录为空，请检查目录同步和账号授权。"));
    updateCount();
  }
  el("filter").value=""; el("filter").oninput=render; render();el("picker").showModal();
}
el("configure").onclick=()=>picker();
el("showBound").onclick=()=>picker(true,true);
el("cancelPicker").onclick=el("closePicker").onclick=()=>el("picker").close();
el("selectTools").onsubmit=event=>{
  event.preventDefault();
  if(readOnlyPicker||!editable())return;
  el("picker").close();
  draft=new Map(pickerDraft);
  el("query").value="";
  el("plan").hidden=true;
  run(()=>preview(),"正在核对工具范围…");
};
function commit(newFields){
  const tools={tool_names:[...draft.keys()],approval_required_tools:[...draft.keys()].filter(name=>draft.get(name))};
  const path="/api/v1/agents"+(original?"/"+encodeURIComponent(original.name):"")+"?"+new URLSearchParams({user_id:workspaceAccount.id});
  const body=original?{original,model:original.model,system_prompt:original.system_prompt,
    skill_names:original.skill_names,knowledge_delegate:original.knowledge_delegate,...tools}:{...newFields,...tools};
  run(async()=>{
    const saved=await api(path,original?"PUT":"POST",body);
    original=saved;draft=stored(saved);baseline=new Map(draft);
    await refresh();
    return "已保存 "+(saved.display_name||saved.name)+" 的工具配置。";
  },"正在保存…");
}
el("save").onclick=()=>{
  if(!editable()||(original&&!dirty()))return;
  if(!original){
    el("libraryHint").textContent=el("library").checked?"将同时创建一个空的专属知识库。":"可在更多配置中绑定知识库。";
    el("publish").showModal();return
  }
  if(!original.owner_id&&!confirm("保存后，所有使用此共享 Agent 的成员都会使用新的工具配置。确认保存？"))return;
  commit();
};
el("cancelPublish").onclick=()=>el("publish").close();
el("createForm").onsubmit=event=>{
  event.preventDefault();
  if(original||!draft)return;
  const values={display_name:el("displayName").value.trim(),name:el("slug").value.trim(),model:el("model").value.trim(),
    system_prompt:el("prompt").value.trim(),version:"1.0.0",runtime_type:"deepagents",skill_names:[],memory_mode:"off",private_knowledge:el("library").checked};
  if(!values.display_name||!values.system_prompt||!values.model)return;
  el("publish").close();commit(values);
};
