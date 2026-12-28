// 只向 Mercury 请求当前账号可见的数据，图库连接由服务端管理。
(() => {
  const $ = id => document.getElementById(id);
  const labels = {indexing:"索引中",index_failed:"索引失败", unbuilt:"未建图", queued:"排队中", processing:"建图中", running:"建图中", ready:"已建图", failed:"建图失败"};
  const scopes = {user:"账号",agent:"助手",project:"项目"};
  const kinds = {fact:"对话整理",preference:"主动保存",episode:"任务经历",procedure:"工具经验"};
  const busy = item => ["queued","processing","running","indexing"].includes(item.status) || Boolean(item.indexTask && item.indexTask.status!=="failed");
  const colors = {人物:"#3578dc",组织:"#8660d4",系统:"#13897e",产品:"#3873a1",事件:"#be6a22",地点:"#338257",概念:"#bc529a"};
  const color = type => colors[type] || "#657991";
  const compact = matchMedia("(max-width:680px)");
  const chunk = () => compact.matches ? 4 : 6;
  const initial = new URLSearchParams(location.search);
  const selected = {kb:initial.get("kb"), agent:initial.get("agent")};
  const user = workspaceAccount.id;
  let personal, choices = [], base, data, focus = "", page = 0, filter = "", term = "";
  let serial = 0, timer, pending, submitting = false;
  let located = [];
  const el = (tag, cls, text) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    return node;
  };
  function button(label, fn, cls="link") {
    const b = el("button",cls,label);
    b.onclick = fn;
    return b;
  }
  function notice(message="", error=false) {
    $("notice").textContent = message;
    $("notice").toggleAttribute("data-error", error);
  }
  function source(doc, text) {
    const a = el("a","",text || doc.filename);
    a.href = "/knowledge?" + new URLSearchParams({kb:base.id, ...(doc.job_id && {version:doc.job_id})});
    a.title = doc.filename;
    return a;
  }
  function apiPath() { return "/knowledge/bases/" + encodeURIComponent(base.id); }
  function sameAccount() {
    return workspaceAccount.id===user &&
      (workspaceAccount.locked || (localStorage.getItem("mercury.userId") || "local-user")===user);
  }
  async function request(path, params={}, method="GET", payload) {
    if (!sameAccount()) throw Error("当前用户已切换，请刷新页面。");
    const args = new URLSearchParams({...params,user_id:user});
    const res = await fetch("/api/v1" + path + "?" + args, {method,cache:"no-store",body:payload});
    const body = await res.json().catch(() => null);
    if (!sameAccount()) throw Error("当前用户已切换，请刷新页面。");
    if (!res.ok || !body) {
      const message = body?.error?.message || (typeof body?.detail==="string" && body.detail);
      throw Object.assign(Error(message || "请求失败，请刷新重试。"), {code:body?.error?.code,status:res.status});
    }
    return body;
  }
  let files=[], uploading=false;
  function showUpload(on) {
    $("appendPanel").hidden=!on;
    $("appendFiles").setAttribute("aria-expanded",String(on));
    if(on)$("uploadTarget").textContent="追加到「"+base.name+"」";
  }
  function fileRows() {
    $("uploadList").replaceChildren(...files.map((item,i)=>{
      const line=el("div");
      line.append(el("span","",item.file.name),el("span",item.error?"bad":item.done?"good":"",item.message));
      if(!uploading)line.append(button("移除",()=>{files.splice(i,1);fileRows()}));
      return line;
    }));
    const n=files.filter(f=>!f.done&&!f.invalid).length;
    $("startUpload").disabled=uploading||!n;
    $("startUpload").textContent=uploading?"上传中…":n?"上传并建图（"+n+"）":"上传并建图";
  }
  function stageFiles(incoming){
    if(uploading||personal||!base?.can_write||!data?.enabled)return;
    files=files.filter(f=>!f.done);
    for(const file of incoming){
      if(files.some(f=>f.file.name===file.name))continue;
      const reason=!file.size||file.size>10*1024**2?"文件为空或超过 10 MiB":
        !$("fileInput").accept.split(",").some(ext=>file.name.toLowerCase().endsWith(ext))?"格式不支持":"";
      const exists=data.rows.some(d=>d.filename===file.name);
      files.push({file,invalid:!!reason,error:!!reason,message:reason||(exists?"同名 · 内容变化时更新版本":"待上传")});
    }
    $("uploadMessage").textContent="请确认文件和目标库。同一批次同名文件只保留第一份。";
    fileRows();
  }
  $("appendFiles").onclick=()=>showUpload($("appendPanel").hidden);
  $("closeUpload").onclick=()=>showUpload(false);
  $("pickFiles").onclick=()=>$("fileInput").click();
  $("fileInput").onchange=e=>{stageFiles(e.target.files);e.target.value=""};
  $("dropArea").ondragover=e=>{e.preventDefault();$("dropArea").classList.add("dragging")};
  $("dropArea").ondragleave=()=>$("dropArea").classList.remove("dragging");
  $("dropArea").ondrop=e=>{e.preventDefault();$("dropArea").ondragleave();stageFiles(e.dataTransfer.files)};
  $("startUpload").onclick=async()=>{
    if(uploading||submitting||personal||!base?.can_write||!data?.enabled||!sameAccount())return;
    const target=base,path=apiPath()+"/documents";
    uploading=true;
    const locks=["kb","pickFiles","memoryView","refresh","closeUpload","appendFiles"];
    for(const id of locks)$(id).disabled=true;
    clearTimeout(timer);++serial;
    $("results").inert=$("jobs").inert=true;
    let added=0,reused=0;
    try {
      for(const item of files){
        if(target!==base||!sameAccount())break;
        if(item.done||item.invalid)continue;
        const form=new FormData();form.append("file",item.file);
        item.message="上传中…";item.error=false;fileRows();
        try{
          const saved=await request(path,{},"POST",form);
          item.done=true;
          if(saved.deduplicated){reused++;item.message="内容相同 · 已复用"}
          else{added++;item.message="已提交索引"}
        }catch(e){
          item.error=true;item.message=e.message;
          if([401,403].includes(e.status))break;
        }
      }
    }finally{
      uploading=false;
      for(const id of locks)$(id).disabled=false;
      $("results").inert=$("jobs").inert=false;
      if(!sameAccount())return checkIdentity();
      if(target!==base)return;
      fileRows();
      $("uploadMessage").textContent="已提交 "+added+" 份 · 复用 "+reused+" 份 · 未提交 "+files.filter(f=>!f.done).length+" 份";
      if(added)await applyFilter("","");else await load(true);
    }
  };
  function clear() {
    $("appendFiles").hidden=true;showUpload(false);
    files=[];$("uploadList").replaceChildren();$("startUpload").disabled=true;
    $("uploadMessage").textContent="上传后可继续添加，建图进度见下方。";
    data = null;
    pending = null;
    located = [];
    if ($("confirm").open) $("confirm").close();
    for (const id of ["jobs","results","empty"]) $(id).hidden = true;
    for (const id of ["documents","entities","drawing","relations","docFilter","focusName","focusType",
      "confirmBody","progress","stats","degree"]) $(id).replaceChildren();
  }
  function empty(title, message, action) {
    $("emptyTitle").textContent = title;
    $("emptyBody").textContent = message;
    $("empty").hidden = false;
    $("add").hidden = !action;
    if (action) {
      $("add").textContent = action;
      $("add").href = $("library").href;
    }
  }
  // 只保留当前账号的一种来源。切换时立即清空旧数据并使所有在途响应失效。
  function switchView(memory) {
    personal = memory;
    $("docView").setAttribute("aria-pressed",String(!personal));
    $("memoryView").setAttribute("aria-pressed",String(personal));
    $("memoryHint").hidden = !personal;
    $("jobTitle").textContent = personal ? "来源记忆" : "文档建图";
    $("library").textContent = personal ? "管理记忆 ↗" : "管理知识库 ↗";
    $("library").href = personal ? "/memories" : "/knowledge";
    $("docFilter").setAttribute("aria-label",personal ? "按来源记忆筛选" : "按来源文档筛选");
    $("limits").textContent = "当前只显示部分结果，请按来源或关键词缩小范围。";
    document.title = (personal ? "个人记忆" : "知识图谱")+" · Mercury";
    history.replaceState(null,"",personal ? "/graph?view=memory" : "/graph");
    return catalog();
  }
  function resetSelection() {
    if ($("govern")) $("govern").hidden = true;
    clear();
    filter = term = focus = $("term").value = "";
    submitting = $("results").inert = $("jobs").inert = false;
    $("agent").disabled = $("kb").disabled = false;
  }
  function checkIdentity() {
    if (sameAccount()) return;
    ++serial;
    clearTimeout(timer);
    resetSelection();
    base = null;
    choices = [];
    for (const id of ["agent","kb"]) {
      $(id).hidden = true;
      $(id).replaceChildren();
    }
    notice("账号已切换，请刷新页面。",true);
  }
  // 工作台同时负责切换账号后重新导航。等待导航时也不保留原账号内容。
  if (typeof window !== "undefined") {
    window.addEventListener("storage", checkIdentity);
    window.addEventListener("pageshow", checkIdentity);
  }
  async function catalog() {
    const token = ++serial;
    clearTimeout(timer);
    resetSelection();
    base = null;
    choices = [];
    for (const id of ["kb","agent"]) {
      $(id).hidden = true;
      $(id).replaceChildren();
    }
    $("refresh").disabled = true;
    notice(personal ? "正在读取可用 Agent…" : "正在读取知识库…");
    try {
      const result = await request(personal ? "/agents" : "/knowledge/bases");
      if (token !== serial) return;
      notice();
      if (personal) {
        if (!result.memory_available)
          return empty("长期记忆未启用","请先启用长期记忆，再查看个人记忆图谱。");
        choices = result.definitions.filter(a => result.agents.includes(a.name) &&
          !["knowledge-agent","web-search-agent"].includes(a.name) &&
          ["read","read_write"].includes(a.memory_mode))
          .map(a => ({id:a.name,name:a.display_name || a.name,can_write:a.memory_mode==="read_write"}));
        if (!choices.length)
          return empty("暂无可读取个人记忆的 Agent","请在 Agent 设置中开启记忆读取。");
      } else {
        choices = result.bases;
        if (!choices.length)
          return empty("还没有可查看的知识库","创建知识库并添加文档后，在这里查看实体和关系。","进入知识库 ↗");
      }
      const key = personal ? "agent" : "kb";
      $(key).replaceChildren(...choices.map(b => new Option(b.name,b.id)));
      $(key).hidden = false;
      const item = selected[key] ? choices.find(b => b.id===selected[key]) :
        choices.find(b => personal ? b.id==="agent-common" : b.document_count) || choices[0];
      if (!item) {
        $(key).selectedIndex = -1;
        notice(personal ? "该 Agent 不可用，请重新选择。" : "找不到指定的知识库，请选择一个有权访问的知识库。",true);
        return;
      }
      return selectBase(item);
    } catch(e) { if (token === serial) sameAccount() ? notice(e.message,true) : checkIdentity(); }
    finally { if (serial === token) $("refresh").disabled = false; }
  }
  function selectBase(item) {
    if (!item) return;
    resetSelection();
    base = item;
    if ($("govern") && !personal) {
      $("govern").hidden = false;
      $("govern").href = "/graph/manage?" + new URLSearchParams({kb:item.id});
    }
    const key = personal ? "agent" : "kb";
    selected[key] = $(key).value = item.id;
    if (personal) $("library").href = "/memories?" + new URLSearchParams({agent_name:item.id});
    else $("library").href = $("knowledgeLink").href = "/knowledge?" + new URLSearchParams({kb:item.id});
    const params = personal ? {view:"memory", agent:item.id} : {kb:item.id};
    history.replaceState(null,"","/graph?" + new URLSearchParams(params));
    document.title = item.name + (personal ? " · 个人记忆" : " · 知识图谱") + " · Mercury";
    return load();
  }
  // 每次切换文档、搜索或刷新都淘汰上一次响应，防止慢请求覆盖新选择。
  async function load(quiet=false, retry=true) {
    const token = ++serial;
    clearTimeout(timer);
    $("refresh").disabled = true;
    if (!quiet) notice("正在读取图谱…");
    try {
      const params = personal ? {agent_name:base.id} : {};
      if (filter) params[personal ? "memory_id" : "document_id"] = filter;
      if (term) params.q = term;
      const view = await request(personal ? "/memories/graph" : apiPath()+"/graph",params);
      if (token !== serial) return;
      const rows = personal ? view.memories.map((m,index) => ({...m,id:m.memory_id,number:index+1})) : view.documents;
      if(!personal)for(const row of rows){
        row.indexTask=view.index_tasks?.find(t=>t.doc_id===row.id);
        if(row.status==="indexing"&&row.indexTask?.status==="failed")row.status="index_failed";
      }
      data = {...view,rows};
      notice();
      if (filter && !rows.some(d => d.status==="ready" && d.id===filter)) {
        filter = "";
        return load();
      }
      render();
      if (view.enabled && rows.some(busy))
        timer = setTimeout(() => token===serial && load(true),2500);
    } catch(e) {
      if (token !== serial) return;
      if (!sameAccount()) return checkIdentity();
      if (retry && e.code==="index_changed") return load(quiet,false);
      if (filter && ["not_found","memory_not_found"].includes(e.code)) { filter=""; return load(false,false); }
      clear();
      notice(e.message,true);
    } finally { if (token === serial) $("refresh").disabled=false; }
  }
  function applyFilter(doc, q) {
    filter = doc;
    term = $("term").value = q.trim();
    located = [];
    focus = "";
    return load();
  }
  $("docView").onclick = () => personal && switchView(false);
  $("memoryView").onclick = () => !personal && switchView(true);
  for (const id of ["kb","agent"])
    $(id).onchange = () => selectBase(choices.find(b => b.id === $(id).value));
  $("refresh").onclick = () => base && data ? load() : catalog();
  $("search").onsubmit = e => { e.preventDefault(); applyFilter($("docFilter").value,$("term").value); };
  $("docFilter").onchange = () => applyFilter($("docFilter").value,$("term").value);
  $("term").onsearch = () => { if (!$("term").value && term) applyFilter(filter,""); };
  $("reset").onclick = () => applyFilter("","");

  function confirmBuild(doc, action) {
    pending = {base,doc,action};
    $("confirmTitle").textContent = "确认" + action + "？";
    $("confirmBody").textContent = action==="重试索引" ? "重新解析「"+doc.filename+"」并在成功后自动建图。" : personal ?
      "将重新提取记忆 "+doc.number+" 中的实体和关系。原始记忆不会被修改，调用模型可能产生费用。" :
      "将把「" + doc.filename + "」第 " + doc.version +
      " 版的文档切片发送给配置的抽取模型，可能产生模型费用。" +
      (doc.status==="ready" ? "重建期间该文档的图谱不可用，成功后替换原结果。" : "无需重新上传文档。");
    $("submitBuild").textContent = action;
    $("confirm").returnValue = "";
    $("confirm").showModal();
  }
  $("confirm").onclose = async () => {
    if ($("confirm").returnValue!=="ok" || submitting || !pending || pending.base !== base) return;
    const {doc,action} = pending;
    pending = null;
    if (!sameAccount()) return checkIdentity();
    if (personal && (!base.can_write || !data?.rows.some(m => m.id===doc.id && m.status==="failed"))) return;
    clearTimeout(timer);
    const token = ++serial;
    submitting = true;
    $("agent").disabled = $("kb").disabled = $("refresh").disabled = $("results").inert = $("jobs").inert = true;
    let failure;
    try {
      if (personal) await request("/memories/graph/"+encodeURIComponent(doc.id)+"/retry",{agent_name:base.id},"POST");
      else if(action==="重试索引") await request(apiPath()+"/versions/"+encodeURIComponent(doc.indexTask.job_id)+"/retry",{},"POST");
      else await request(apiPath()+"/versions/"+encodeURIComponent(doc.job_id)+"/graph",{},"POST");
    } catch(e) { failure = e; }
    if (token !== serial) return;
    submitting = false;
    $("agent").disabled = $("kb").disabled = $("results").inert = $("jobs").inert = false;
    if (!sameAccount()) return checkIdentity();
    if (failure && [401,403].includes(failure.status)) {
      clear();
      $("refresh").disabled = false;
      return notice(failure.message,true);
    }
    await load();
    if (failure && token+1===serial && data) notice(failure.message,true);
  };
  function sourceRow(doc) {
    const row = el("div",personal ? "doc memory" : "doc");
    const info = el("div","info");
    const count = doc.status==="ready" ? (personal ? " · " : " · 分段累计抽取 ")+doc.entity_count+" 个实体 · "+doc.relation_count+" 条关系" : "";
    const date = new Date(personal ? doc.created : doc.updated_at).toLocaleString("zh-CN",{dateStyle:"short",timeStyle:"short"});
    if (personal) {
      row.tabIndex = -1;
      row.dataset.id = doc.id;
      row.toggleAttribute("data-selected",located.includes(doc.id));
      info.append(el("b","","记忆 "+doc.number),el("p","",doc.content),
        el("small","",[kinds[doc.kind] || "个人记忆",scopes[doc.scope] || doc.scope,date].join(" · ")+count));
    } else {
      info.append(source(doc),el("small","",(doc.version?"版本 "+doc.version+" · ":"")+date+count));
      if(doc.status==="ready" && doc.relation_count===0)
        info.append(el("small","bad","未提取到有效关系，请核对原文与本体规则。"));
    }
    const actions = el("div","actions");
    if(doc.indexTask){
      const task=doc.indexTask,failed=task.status==="failed";
      info.append(el("small",failed?"bad":"","版本 "+task.version+" · "+(failed?(task.error||"索引失败"):task.status==="pending"?"等待索引":"正在解析与索引")));
      if(failed&&base.can_write)actions.append(button("重试索引",()=>confirmBuild(doc,"重试索引")));
    }
    if (data.enabled && doc.status==="ready") actions.append(button("查看图谱",() => {
      applyFilter(doc.id,"");
      $("results").scrollIntoView({block:"center"});
    }));
    const action = personal ? (doc.status==="failed" ? "重试" : "") :
      {unbuilt:"开始建图",failed:"重试",ready:"重新建图"}[doc.status];
    if (data.enabled && base.can_write && action)
      actions.append(button(action,() => confirmBuild(doc,action),doc.status==="ready"?"":"primary"));
    if (!personal) row.append($("fileIcon").content.cloneNode(true));
    row.append(info,el("span","state "+doc.status,labels[doc.status]),actions);
    return row;
  }
  function render() {
    const {rows:docs,entities,relations,enabled,unavailable} = data;
    $("appendFiles").hidden=personal||!base.can_write||!enabled;
    if($("appendFiles").hidden)showUpload(false);
    const ready = docs.filter(d => d.status==="ready");
    const active = docs.some(busy);
    const failed = docs.filter(d => d.status==="failed"||d.indexTask?.status==="failed").length;
    const unit = personal ? " 条" : " 份";
    $("empty").hidden = $("results").hidden = true;
    $("jobs").hidden = !docs.length;
    $("documents").replaceChildren(...docs.map(sourceRow));
    $("progress").textContent = ready.length+" / "+docs.length+unit+"已建图" +
      (failed ? " · "+failed+unit+"失败" : "") + (active && enabled ? " · 自动刷新中" : "") +
      (base.can_write ? "" : " · 只读");
    if (personal) {
      if (!enabled) return empty("个人记忆图谱未启用","请检查图谱配置。已保存的记忆仍可在「记忆与偏好」中管理。","管理记忆 ↗");
      if (unavailable) return empty("暂时无法读取记忆图谱","请稍后刷新。已保存的记忆不会受到影响。");
      if (!docs.length) return empty("暂无可展示的记忆","这里只显示启用图谱后新增或更新、且当前 Agent 可读取的有效记忆。历史记忆不会自动补建。","查看个人记忆 ↗");
      if (!ready.length && !active) return empty("记忆建图未完成",base.can_write ?
        "原始记忆仍可使用。请在下方选择失败记录，手动重试。" : "原始记忆仍可使用。请切换到有记忆读写权限的 Agent 后重试。");
    }
    if (!enabled) return empty("知识图谱未启用","启动 Neo4j，在项目 .env 中设置 GRAPH_ENABLED=true，核对连接配置后重启 Mercury。");
    if (!docs.length) return empty("从第一份文档开始",base.can_write?"点击上方「上传文件」，索引完成后将自动提取实体和关系。":"请联系有编辑权限的成员添加文档。");
    if (unavailable) return empty("暂时无法读取图谱","请刷新重试，文档建图状态见下方。若持续失败，请查看建图日志中的 graph.browse.failed。");
    if (!ready.length) {
      if (active) return empty("正在生成图谱","任务在后台执行，完成后这里会自动展示实体和关系。可以离开此页面。");
      if (docs.every(d => !d.job_id)) return empty("暂无生效的文档版本","请在下方检查索引失败原因，修正文件后可重新上传。");
      return empty(failed?"建图未完成":"为文档生成知识图谱",failed?
        "请检查抽取模型与 Neo4j 的连接状态。原文和知识库索引仍可使用。":
        base.can_write?"在下方选择一份文档，点击「开始建图」。完成后，选择实体即可查看它的关联对象和来源文档。":"当前知识库还没有已建图的文档，请联系有编辑权限的成员。");
    }
    $("results").hidden = false;
    $("docFilter").replaceChildren(new Option(personal ? "全部来源记忆" : "全部来源文档",""),
      ...ready.map(d => new Option(personal ? "记忆 "+d.number+" · "+d.content.slice(0,32) : d.filename,d.id)));
    $("docFilter").value = filter;
    $("limits").hidden = !data.truncated;
    $("stats").replaceChildren();
    for (const [count,name] of [[entities.length," 实体"],[relations.length," 关系"]]) {
      const stat = el("span");
      stat.append(el("strong","",count),name);
      $("stats").append(stat);
    }
    $("noMatch").hidden = !!entities.length;
    $("explore").hidden = !entities.length;
    if (!entities.length) {
      $("matchHint").textContent = term ? "没有匹配的实体或关系。" :
        personal ? "当前记忆中还没有提取到实体。" : "当前范围内暂无可展示的实体。可核对原文后重新建图。";
      $("reset").hidden = !filter && !term;
      return;
    }
    renderEntities();
  }

  // 每次聚焦一个实体。把它的入边和出边一起显示，点相邻实体能再走一跳。
  function renderEntities() {
    const degree = new Map(data.entities.map(e => [e.name,0]));
    for (const edge of data.relations) {
      for (const name of new Set([edge.head,edge.tail])) degree.set(name,degree.get(name)+1);
    }
    const matches = name => term && name.toLowerCase().includes(term.toLowerCase()) ? 1 : 0;
    const entities = data.entities.slice().sort((a,b) =>
      matches(b.name)-matches(a.name) || degree.get(b.name)-degree.get(a.name));
    $("entities").replaceChildren(...entities.map(item => {
      const b = button("",() => select(item.name),"entry");
      b.dataset.name = b.title = item.name;
      b.style.setProperty("--ink",color(item.type));
      b.append(el("span","dot"),el("span","clip",item.name),el("small","",item.type));
      return b;
    }));
    const keep = degree.has(focus);
    select(keep ? focus : entities[0].name,keep ? page : 0);
  }
  function locate(ids) {
    if (!sameAccount()) return checkIdentity();
    located = ids;
    let first;
    for (const row of $("documents").children) {
      const hit = ids.includes(row.dataset.id);
      row.toggleAttribute("data-selected",hit);
      if (hit && !first) first = row;
    }
    first?.focus({preventScroll:true});
    first?.scrollIntoView({block:"center"});
  }
  function sources(item) {
    const block = el("div","sources");
    for (const id of (personal ? item.memory_ids : item.document_ids)) {
      const doc = data.rows.find(item => item.id===id);
      if (!doc) continue;
      if (personal) {
        const link = button("记忆 "+doc.number,() => locate([doc.id]));
        link.title = doc.content;
        block.append(link);
      } else block.append(source(doc,doc.filename + " · v" + doc.version + " ↗"));
    }
    return block;
  }
  function select(name, index=0) {
    focus = name;
    const entity = data.entities.find(e => e.name===name);
    const edges = data.relations.filter(r => r.head===name || r.tail===name);
    const pages = Math.max(1,Math.ceil(edges.length/chunk()));
    page = Math.max(0,Math.min(index,pages-1));
    for (const entry of $("entities").children) {
      entry.setAttribute("aria-pressed",String(entry.dataset.name===name));
    }
    $("focusName").textContent = name;
    $("focusType").textContent = entity.type;
    $("focusType").style.setProperty("--ink",color(entity.type));
    $("degree").textContent = edges.length+" 条直接关系";
    $("pages").hidden = pages===1;
    $("page").textContent = (page+1)+" / "+pages;
    $("prev").disabled = !page;
    $("next").disabled = page>=pages-1;
    const slice = edges.slice(page*chunk(),(page+1)*chunk());
    draw(entity,slice);
    const panel = $("relations");
    const head = el("div","detail");
    head.append(el("small","","实体来源"),sources(entity));
    panel.replaceChildren(head);
    for (const edge of slice) {
      const detail = el("div","detail"), text = el("div");
      text.append(button(edge.head,() => select(edge.head)),"  "+edge.relation+" → ",button(edge.tail,() => select(edge.tail)));
      detail.append(text,sources(edge));
      panel.append(detail);
    }
    panel.scrollTop = 0;
  }
  $("prev").onclick = () => select(focus,page-1);
  $("next").onclick = () => select(focus,page+1);
  compact.onchange = () => { if (!$("explore").hidden && !$("results").hidden) select(focus); };

  // 固定排布避免节点重叠。所有模型输出都通过 textContent 添加。
  function svg(tag,attrs={},value) {
    const node = document.createElementNS("http://www.w3.org/2000/svg",tag);
    for (const [key,v] of Object.entries(attrs)) node.setAttribute(key,v);
    if (value!=null) node.textContent = value;
    return node;
  }
  function draw(entity,edges) {
    const mobile = compact.matches, width = mobile?345:840;
    const rows = mobile ? edges.length : Math.ceil(edges.length/2);
    const height = mobile ? 94+rows*64 : Math.max(245,rows*115+34);
    const scene = svg("svg",{viewBox:"0 0 "+width+" "+height,role:"group","aria-label":focus+" 的关联实体"});
    const defs = svg("defs");
    const marker = svg("marker",{id:"direction",markerWidth:7,markerHeight:7,refX:6,refY:3.5,orient:"auto-start-reverse"});
    marker.append(svg("path",{d:"M0 0 7 3.5 0 7Z",fill:"#8299bf"}));
    defs.append(marker);
    scene.append(defs);
    const short = (s,n) => Array.from(s).length>n ? Array.from(s).slice(0,n-1).join("")+"…" : s;
    function node(name,x,y,center=false) {
      const w = mobile?148:166, h = center?56:46;
      const g = svg("g",{class:center?"node center":"node",transform:"translate("+x+" "+y+")"});
      g.append(svg("title",{},name),svg("rect",{x:-w/2,y:-h/2,width:w,height:h,rx:14}));
      if (!center) {
        const item = data.entities.find(e => e.name===name);
        g.append(svg("circle",{cx:-w/2+14,cy:0,r:4.4,fill:color(item?.type)}));
        g.setAttribute("role","button");
        g.setAttribute("aria-label","查看实体 "+name);
        g.setAttribute("tabindex","0");
        g.onclick = () => select(name);
        g.onkeydown = e => {
          if (e.key==="Enter" || e.key===" ") { e.preventDefault(); select(name); }
        };
      }
      g.append(svg("text",{x:center?0:7,y:5,"text-anchor":"middle"},short(name,mobile?7:8)));
      scene.append(g);
    }
    const cx = mobile?92:width/2, cy = mobile?35:height/2;
    for (const [i,edge] of edges.entries()) {
      const forward = edge.head===entity.name;
      const other = forward ? edge.tail : edge.head;
      const side = i%2 ? 1 : -1;
      const y = mobile?102+64*i:cy+(Math.floor(i/2)-(Math.ceil((edges.length-i%2)/2)-1)/2)*115;
      const x = mobile?258:cx+side*310;
      const start = cx+side*83, end = x-side*85, mid = (start+end)/2;
      // 各条入边错开箭头，窄屏上用共用主线和独立分支表达方向。
      const sy = cy+(y-cy)*.16;
      const d = mobile?"M28 "+y+" H182":"M"+start+" "+sy+" C"+mid+" "+sy+" "+mid+" "+y+" "+end+" "+y;
      if (mobile && i===0)
        scene.append(svg("path",{d:"M28 63 V"+(102+64*(edges.length-1)),stroke:"#9eafd0","stroke-width":1.8}));
      const edgeLine = svg("path",{d,fill:"none",stroke:"#9eafd0","stroke-width":1.8});
      edgeLine.setAttribute(forward?"marker-end":"marker-start","url(#direction)");
      const lx = mobile?105:mid, ly = mobile?y:(sy+y)/2;
      const group = svg("g",{class:"edge"});
      if (personal) {
        group.setAttribute("role","button");
        group.setAttribute("aria-label","定位来源记忆 "+edge.head+" "+edge.relation+" "+edge.tail);
        group.setAttribute("tabindex","0");
        group.onclick = () => locate(edge.memory_ids);
        group.onkeydown = e => {
          if (e.key==="Enter" || e.key===" ") { e.preventDefault(); locate(edge.memory_ids); }
        };
      }
      group.append(svg("title",{},edge.head+" "+edge.relation+" "+edge.tail),edgeLine,
        svg("rect",{x:lx-49,y:ly-13,rx:6,width:98,height:26,fill:"#eef3fc"}),
        svg("text",{x:lx,y:ly+5,"text-anchor":"middle"},short(edge.relation,6)));
      scene.append(group);
      node(other,x,y);
    }
    node(entity.name,cx,cy,true);
    $("drawing").replaceChildren(scene);
  }
  switchView(!$("viewSwitch").hidden && initial.get("view")==="memory");
})();
