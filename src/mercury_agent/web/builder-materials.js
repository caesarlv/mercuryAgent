(() => {
  "use strict";
  const host = document.getElementById("builderMaterials");
  if (!host) return;
  const formats = [".txt",".md",".markdown",".pdf",".csv",".docx",".xlsx",".html",".htm"];
  const userId = () => localStorage.getItem("mercury.userId") || "local-user";
  const element = (tag, text, cls) => {
    const el = document.createElement(tag);
    if (text != null) el.textContent = text;
    if (cls) el.className = cls;
    return el;
  };
  function button(text, action) {
    const el = element("button", text, "materialAction");
    el.type = "button";
    el.onclick = action;
    return el;
  }

  let context = null, queue = [], documents = [], listError = "", notice = "";
  let requests = new AbortController(), uploading = null, listing = null, listRevision = 0, poll;
  let visible = false, previouslyPending = false, pickerTarget = null;
  const retrying = new Set();
  const heading = element("div", null, "materialHeading");
  const title = element("h3", "资料文件");
  const picker = element("input");
  picker.type = "file"; picker.multiple = true; picker.hidden = true; picker.accept = formats.join(",");
  const add = button("＋ 添加文件", () => picker.click());
  const help = element("p", "", "materialHelp");
  const rows = element("ul", null, "materialRows");
  const status = element("p", "", "materialMessage");
  status.setAttribute("role","status");
  const reload = button("重新读取资料", () => loadDocuments());
  heading.append(title,add); host.append(heading,picker,help,rows,status,reload);

  function validOwner(ctx) {
    return ctx?.base?.id && ctx.base.owner_agent && ctx.base.owner_agent === ctx.agentName;
  }
  function maySelect() {
    return context?.enabled && context.available && userId() === context.user &&
      (!context.base || (validOwner(context) && context.base.can_write === true));
  }
  function mayUpload() {
    return maySelect() && validOwner(context) && context.base.private_enabled === true;
  }
  function isTarget(ctx) {
    return validOwner(ctx) && ctx.available && context?.available && ctx.user === userId() &&
      ctx.epoch === context.epoch && ctx.user === context.user && ctx.agentName === context.agentName && ctx.base.id === context.base?.id;
  }
  function queuedCount(state) {
    return queue.filter(item => item.state === state).length;
  }
  function pendingIndex() {
    return documents.some(doc => ["queued","indexing"].includes(doc.versions[0]?.state)) ||
      queue.some(item => item.state === "accepted");
  }
  function size(bytes) {
    return bytes < 1024 * 1024 ? Math.max(1,Math.ceil(bytes / 1024)) + " KB" :
      (bytes / (1024*1024)).toFixed(1) + " MB";
  }
  function row(name, detail, state, tone) {
    const li = element("li",null,"materialRow");
    const info = element("div",null,"materialInfo");
    info.append(element("strong",name),element("small",detail));
    const badge = element("span",state,"materialState");
    badge.dataset.tone = tone;
    li.append(info,badge);
    return li;
  }
  function render() {
    if (!context) return;
    host.hidden = !context.enabled && !context.base && !queue.length;
    const matchesUser = context.user === userId();
    const readable = matchesUser && context.available && validOwner(context);
    const canSelect = maySelect();
    add.hidden = !canSelect;
    add.textContent = mayUpload() ? "＋ 上传文件" : "＋ 选择文件";
    help.textContent = !matchesUser ? "用户已切换，请刷新页面。" :
      !context.available || (context.base && !readable) ? "当前无法读取该 Agent 的专属资料。" :
      !canSelect ? (queue.some(item=>item.state!=="accepted") && !context.enabled ? "尚未上传的文件保留在本页，可移除或重新启用专属库后继续。" :
        context.enabled ? "当前用户只能查看这些资料。" : "启用专属知识库后可在这里添加文件。") :
      (mayUpload() ? "支持 PDF、Word、Excel、Markdown 等文件，每份最多 10 MiB。" :
        (context.editing ? "保存" : "发布") + "后自动上传。刷新或离开本页会清除尚未上传的文件。每份最多 10 MiB。") +
        (context.base?.index_policy!=="local" ? "文档片段会发送至已配置的向量服务生成向量。" : "");
    const entries = [];
    if (matchesUser && (!context.base || validOwner(context))) {
      for (const item of queue) {
        const label = {waiting:mayUpload() ? "等待上传" : "待上传",sending:"上传中",failed:"上传失败",invalid:"无法上传",accepted:"已提交索引"}[item.state];
        const li = row(item.name,item.error || size(item.bytes),label,["invalid","failed"].includes(item.state) ? "error" : "pending");
        if (item.state === "failed" && mayUpload()) {
          li.append(button("重试", () => { item.state="waiting"; item.error=""; uploadPending(); }));
        }
        if (["waiting","failed","invalid"].includes(item.state)) {
          li.append(button("移除", () => { queue=queue.filter(entry=>entry!==item); render(); }));
        }
        entries.push(li);
      }
      for (const doc of readable ? documents : []) {
        const version = doc.versions[0];
        if (!version) continue;
        const ready = doc.versions.find(v=>v.id===doc.active_version_id);
        let detail = "v"+version.version, state, tone;
        let retryId=null, retryLabel="重试索引";
        if (version.state==="failed") {
          state="索引失败"; tone="error"; detail += " · "+(version.error || "未能解析文档");
          retryId=version.id;
        } else if (version.state==="ready") {
          state="未启用"; tone="pending";
          if (ready) {
            detail="v"+ready.version+" · "+ready.chunk_count+" 个片段";
            const hybrid=ready.index_status?ready.index_status==="hybrid_ready":ready.vector_state==="ready"&&ready.native_ready;
            if (hybrid) { state="混合索引就绪"; tone="ready"; }
            else if (context.base.index_policy==="local") { state="关键词索引就绪"; tone="ready"; }
            else {
              state="仅关键词可用"; tone="error";
              retryId=ready.id; retryLabel="重建混合索引";
              if (ready.error) detail+=" · "+ready.error;
            }
          }
        } else {
          state=version.state==="queued" ? "等待索引" : "索引中"; tone="pending";
        }
        if (ready && ready.id!==version.id && version.state!=="ready") detail+=" · v"+ready.version+" 仍可检索";
        const li=row(doc.filename,detail,state,tone);
        if (retryId && mayUpload()) {
          const action=button(retryLabel,()=>retryIndex(retryId));
          action.disabled=retrying.has(retryId);
          li.append(action);
        }
        entries.push(li);
      }
    }
    rows.replaceChildren(...entries);
    rows.hidden=!entries.length;
    status.textContent=matchesUser ? listError || notice : "";
    reload.hidden=!readable || !listError;
    const pending=queue.some(item=>item.state!=="accepted");
    if (pending!==previouslyPending) {
      previouslyPending=pending;
      host.dispatchEvent(new CustomEvent("buildermaterialschanged",{bubbles:true,detail:{pending}}));
    }
  }
  async function request(ctx, path, options = {}) {
    if (!isTarget(ctx)) throw Error("资料库或当前用户已变更，请刷新页面。");
    let response;
    try {
      response = await fetch("/api/v1/knowledge/bases/"+encodeURIComponent(ctx.base.id)+path+"?"+
        new URLSearchParams({user_id:ctx.user}),{cache:"no-store",signal:requests.signal,...options});
    } catch(err) {
      if (err.name==="AbortError") throw err;
      throw Error("无法连接资料服务，请检查连接后重试。");
    }
    const data = await response.json().catch(()=>null);
    if (!response.ok || !data) {
      throw Error(typeof data?.detail==="string" ? data.detail : data?.error?.message || "请求未完成（"+response.status+"），请重试。");
    }
    return data;
  }
  function schedulePoll() {
    clearTimeout(poll);
    if (visible && !document.hidden && pendingIndex() && !listError) poll=setTimeout(()=>loadDocuments(),2100);
  }
  function loadDocuments(force=false) {
    const ctx=context;
    if (!isTarget(ctx)) return Promise.resolve();
    if (listing && !force) return listing;
    clearTimeout(poll);
    const revision=++listRevision;
    const receipts=new Set(queue.filter(item=>item.state==="accepted"));
    const task=(async()=>{
      try {
        const data=await request(ctx,"/documents");
        if (!isTarget(ctx) || revision!==listRevision) return;
        if (!Array.isArray(data.documents)) throw Error("未能读取文档列表。");
        documents=data.documents;
        // This read starts after the upload transaction commits. Older GETs cannot retire a newer receipt.
        queue=queue.filter(item=>!receipts.has(item));
        listError="";
      } catch (err) {
        if (isTarget(ctx) && revision===listRevision && err.name!=="AbortError") listError=err.message;
      } finally {
        if (revision===listRevision) { listing=null; render(); schedulePoll(); }
      }
    })();
    listing=task;
    return task;
  }
  function validate(file) {
    if (!file.size || file.size>10*1024*1024) return "请选择非空且不超过 10 MiB 的文件。";
    if (!formats.some(ext=>file.name.toLowerCase().endsWith(ext))) return "此文件格式暂不支持。";
    return "";
  }
  function select(files) {
    if (!maySelect()) return;
    notice="";
    for (const file of files) {
      const error=validate(file);
      queue.push({file:error ? null : file,name:file.name,bytes:file.size,kb:context.base?.id,state:error ? "invalid" : "waiting",error});
    }
    render();
    if (mayUpload()) uploadPending();
  }
  picker.onclick=()=>{pickerTarget=context;};
  picker.onchange=()=>{
    if (!pickerTarget || pickerTarget.epoch===context?.epoch) select(Array.from(picker.files));
    picker.value=""; pickerTarget=null;
  };
  function counts(uploaded=0) {
    return {uploaded,failed:queuedCount("failed")+queuedCount("invalid"),pending:queuedCount("waiting")+queuedCount("sending")};
  }
  function uploadPending() {
    if (uploading) return uploading;
    const ctx=context;
    if (!mayUpload() || !isTarget(ctx) || !queuedCount("waiting")) return Promise.resolve(counts());
    const task=(async()=>{
      let uploaded=0, needsRefresh=false;
      while (isTarget(ctx) && mayUpload()) {
        const item=queue.find(entry=>entry.state==="waiting");
        if (!item) {
          if (!needsRefresh) break;
          needsRefresh=false;
          await loadDocuments(true);
          continue;
        }
        item.kb=ctx.base.id; item.state="sending"; render();
        try {
          const data=new FormData();
          data.append("file",item.file);
          const result=await request(ctx,"/documents",{method:"POST",body:data});
          if (!isTarget(ctx)) break;
          if (!result.id) throw Error("服务端未返回索引任务，请重试。");
          item.state="accepted"; item.file=null; uploaded++; needsRefresh=true;
        } catch (err) {
          if (!isTarget(ctx)) break;
          item.state="failed"; item.error=err.message || "上传失败，请重试。";
        }
      }
      if (needsRefresh && isTarget(ctx)) await loadDocuments(true);
      return counts(uploaded);
    })();
    uploading=task;
    task.finally(()=>{ if(uploading===task) { uploading=null; render(); } });
    return task;
  }
  async function retryIndex(id) {
    const ctx=context;
    if (!mayUpload() || !isTarget(ctx) || retrying.has(id)) return;
    retrying.add(id); notice=""; render();
    try {
      await request(ctx,"/versions/"+encodeURIComponent(id)+"/retry",{method:"POST"});
      if (isTarget(ctx)) await loadDocuments(true);
    } catch(err) {
      if (isTarget(ctx)) notice=err.message;
    } finally {
      if (isTarget(ctx)) { retrying.delete(id); render(); }
    }
  }
  function setContext({user,enabled,base=null,editing=false,agentName="",available=true}) {
    const previous=context;
    const sameUser=previous && previous.user===user;
    const fromDraft=sameUser && !previous.base && (!previous.editing || previous.agentName===agentName);
    const sameTarget=sameUser && previous.base?.id===base?.id &&
      (!base && !previous.editing || previous.agentName===agentName) && previous.available===available;
    context={user,enabled,base,editing,agentName,available,epoch:(previous?.epoch || 0)+(sameTarget ? 0 : 1)};
    if (!sameTarget) {
      requests.abort(); requests=new AbortController();
      clearTimeout(poll); listRevision++; uploading=null; listing=null; retrying.clear();
      documents=[]; listError=notice="";
      if ((!fromDraft && !(sameUser && previous.agentName===agentName)) || (base && !validOwner(context))) queue=[];
      else for (const item of queue) {
        if (base && item.kb && item.kb!==base.id) {
          item.state="invalid"; item.file=null; item.error="原专属库已更换，请重新选择文件。";
        } else if (item.state==="sending") {
          item.state="failed"; item.error="上次上传结果尚未确认，请检查资料列表或重试。";
        }
      }
    }
    render();
    if (validOwner(context) && !sameTarget) loadDocuments();
  }
  window.addEventListener("storage",event=>{
    if ((event.key==="mercury.userId" || event.key===null) && context && userId()!==context.user) {
      requests.abort(); clearTimeout(poll); queue=[]; documents=[]; context.available=false; render();
    }
  });
  const onVisible=()=>{
    if (visible && !document.hidden && isTarget(context)) loadDocuments();
    else clearTimeout(poll);
  };
  document.addEventListener("visibilitychange",onVisible);
  window.addEventListener("focus",onVisible);
  new IntersectionObserver(([entry])=>{
    if (visible!==entry.isIntersecting) { visible=entry.isIntersecting; onVisible(); }
  }).observe(host);
  window.builderMaterials={setContext,uploadPending,hasPending:()=>queue.some(item=>item.state!=="accepted")};
})();
