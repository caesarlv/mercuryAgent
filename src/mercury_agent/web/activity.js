// 对话和手记使用同一份事件协议。每个工具调用只有一个可展开的节点。
function createActivity(parent) {
  const el = (tag, text, cls) => {
    const element = document.createElement(tag);
    if (text != null) element.textContent = text;
    if (cls) element.className = cls;
    return element;
  };
  const host = el("div");
  host.hidden = true;
  parent.prepend(host);
  const root = host.attachShadow({mode:"open"});
  const panel = el("details", null, "panel");
  const summary = el("summary");
  const headline = el("span", "", "headline");
  const toggle = el("span", "查看过程", "toggle");
  const list = el("div", null, "list");
  summary.append(el("i"), headline, toggle);
  panel.append(summary, list);
  panel.ontoggle = () => {toggle.textContent = panel.open ? "收起" : "查看过程"};
  root.append(el("style", `
    :host{display:block;min-width:0;color:#51545d;font:14px/1.55 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}
    :host([hidden]){display:none}
    .panel{margin:0 0 12px}
    summary{display:flex;gap:10px;align-items:center;cursor:pointer;min-height:32px;list-style:none;border-radius:8px}
    summary::-webkit-details-marker{display:none}
    summary:hover{color:#0066cc}
    summary:focus-visible,a:focus-visible{outline:2px solid #0071e3;outline-offset:2px}
    .headline,.title{overflow:hidden;white-space:nowrap;text-overflow:ellipsis;min-width:0}
    .toggle{color:#06c;font-size:13px;flex:none}
    summary:after{content:"";width:6px;height:6px;transform:rotate(45deg);border:solid currentColor;border-width:1.5px 1.5px 0 0;flex:none;margin-right:4px}
    details[open]>summary:after{transform:rotate(135deg) translate(-1px,1px)}
    i{width:7px;height:7px;flex:none;border-radius:50%;background:#88919b;margin:0 3px}
    .live>summary>i,.busy i{background:#0071e3;box-shadow:0 0 0 4px #0071e317}
    @media(prefers-reduced-motion:no-preference){.live>summary>i{animation:pulse 1.6s ease-in-out infinite}}
    @keyframes pulse{50%{opacity:.42}}
    .list{background:#f7f8fa;border-radius:16px;padding:2px 15px;margin:8px 0 16px;max-height:min(55vh,490px);overflow:auto;scrollbar-gutter:stable}
    .list details+details{border-top:1px solid #0000000d}
    .list summary{padding:10px 0;gap:9px}
    .label{font-size:12px;color:#06c;flex:none}
    .title{display:block;color:#24252a;font-weight:500}
    .subject{flex:1;min-width:0}
    small,time{color:#666b75;font-size:12px;display:block;overflow-wrap:anywhere}time{flex:none}.subject small{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.failed .subject small{white-space:normal}
    .failed small{color:#6c6c74}
    .failed i{background:#a6a9b0}
    .skipped>summary{color:#63666f;font-size:13px}
    .skipped>summary:after{margin-left:auto}
    .accepted i{background:#24845a}
    .accepted .label{color:#24704f}
    article{overflow-wrap:anywhere;padding:0 0 14px 22px;font-size:13px}
    p{margin:2px 0 6px;white-space:pre-wrap}
    a{display:block;color:#0066cc;text-decoration:none}
    a:hover{text-decoration:underline}
    section{margin-top:10px}
    @media(max-width:580px){.list{padding:0 9px}.list summary{gap:6px}.title{white-space:normal;overflow-wrap:anywhere;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical}article{padding-left:0}summary{gap:7px}.headline{font-size:13px}}
  `), panel);
  const names = {search_frontier:"检索", read_source:"阅读", save_insight:"核对"};
  const rows = new Map();
  const sourcesByUrl = new Map();
  const hostName = source => {
    try { return new URL(source.url).hostname.replace(/^www[.]/,"") } catch { return "" }
  };
  let done = false;
  function refresh() {
    const all = [...rows.values()];
    const running = all.filter(r => r.pending);
    const tools = all.filter(r => !r.memory);
    const totals = [];
    const searches = tools.filter(r=>r.name==="search_frontier").length;
    const count = accepts => [...sourcesByUrl.values()].filter(accepts).length;
    const read = count(s=>s.state==="已读" || s.state==="已采纳");
    const accepted = count(s=>s.state==="已采纳");
    if (searches) totals.push("检索 "+searches+" 次");
    if (read) totals.push("已读 "+read+" 篇");
    if (accepted) totals.push("采纳 "+accepted+" 篇");
    if (!totals.length) totals.push(tools.length ? tools.length+" 次工具调用" : "记忆记录");
    const failures = all.filter(r => r.failed);
    if (failures.length && !accepted) {
      const onlyPages=failures.every(r=>r.name==="read_source");
      totals.push(failures.length+(onlyPages?" 次未读到正文":" 次未完成"));
    }
    const current = running.at(-1);
    panel.classList.toggle("live", !done);
    headline.textContent = done ? totals.join(" · ") : current ?
      (running.length > 1 ? running.length+" 项并行 · " : "")+"正在"+(names[current.name] || "调用")+" · "+current.title.textContent :
      (tools.length ? totals.join(" · ")+" · 正在整理" : "正在准备回答");
    headline.title = headline.textContent;
  }
  // 历史流可能保存的是工具给模型的指令，回放时仅展示可判断的事实。
  function failureText(name,text) {
    if (name==="read_source" && /原文不可读|未能完成正文读取|工具执行失败或超时|无效的当轮来源/.test(text))
      return "未能读取正文";
    if (name==="search_frontier" && /请|不得|已查过/.test(text))
      return text.includes("已查过")?"已检索相同条件":"本次检索未返回可用资料";
    if (name==="save_insight" && /请|不得|必须|写出|story|subject|quote|工具执行失败/.test(text))
      return "这条建议未通过收录检查";
    return text;
  }
  function push(type, data = {}) {
    const memory = {memory_retrieved:"检索记忆",memory_saved:"保存记忆",memory_save_failed:"保存记忆"}[type];
    if (done || (!memory && type!=="tool_started" && type!=="tool_finished")) return false;
    const name = data.tool_name || type;
    const pending = type==="tool_started";
    const prior = !pending && !data.call_id && [...rows.values()].find(r=>r.name===name && r.pending);
    const key = data.call_id || prior?.key || Symbol();
    let row = rows.get(key);
    if (!row) {
      const item=el("details"), top=el("summary"), body=el("article");
      const title=el("span","","title"), status=el("small"), time=el("time"), subject=el("div",null,"subject");
      subject.append(title,status);
      top.append(el("i"),el("span",memory?"记忆":names[name]||"工具","label"),subject,time);
      item.append(top,body);
      list.append(item);
      row={key,name,item,title,status,time,body,memory};
      rows.set(key,row);
    }
    if (pending && row.pending===false) return true;
    host.hidden=false;
    row.pending=pending;
    row.failed=data.status==="failed" || type==="memory_save_failed";
    row.item.className=pending?"busy":row.failed?"failed":"";
    row.input=data.input ?? row.input;
    const input=row.input;
    const args=typeof input==="string" ? input : Object.entries(input||{}).filter(([,v])=>v!=null && v!=="").map(([k,v])=>k+"　"+v).join("\n");
    const sources=data.sources || [];
    row.title.textContent=memory || input?.关键词 || input?.文章 || sources[0]?.title ||
      (name==="save_insight" ? "核对引用与建议" : names[name] || name);
    row.title.title=row.title.textContent;
    row.time.textContent=Number.isFinite(data.duration_ms) ? (data.duration_ms<1000 ? data.duration_ms+" ms" : (data.duration_ms/1000).toFixed(1)+" 秒") : "";
    const result=failureText(name,data.error || "") || data.output || (memory && !row.failed ? (data.count??0)+" 条" : "");
    row.status.textContent=pending?"进行中":row.failed?(result||"未完成"):names[name]||memory?result||"已完成":"已完成";
    if (name==="save_insight" && row.failed && !sources.length && !args)
      row.status.textContent="这条建议未通过核对，未写入手记";
    row.body.replaceChildren();
    if (name==="read_source" && sources.length) {
      const source=sources[0];
      const page=hostName(source);
      const info=row.failed?result:source.date||"日期待核";
      row.status.textContent=[page,info].filter(Boolean).join(" · ");
    }
    if (name==="save_insight" && !pending && !row.failed && sources[0]?.title) {
      row.title.textContent=sources[0].title;
      row.title.title=row.title.textContent;
      row.status.textContent=[hostName(sources[0]),sources[0].date,"原句已核对"].filter(Boolean).join(" · ");
      row.item.classList.add("accepted");
    }
    if (name==="search_frontier" && sources.length) {
      const sites = [...new Set(sources.map(hostName).filter(Boolean))];
      if (sites.length) row.status.textContent += " · " + sites.slice(0,3).join("、") + (sites.length>3?" 等":"");
    }
    if (args && !(sources.length && input?.文章 && Object.keys(input).length===1))
      row.body.append(el("p",args));
    if ((!names[name] && !memory || name==="read_source" && !row.failed && !pending) && result)
      row.body.append(el("p",result));
    for (const source of sources) {
      let url;
      try {url=new URL(source.url)} catch {continue}
      if (url.protocol!=="https:" || url.username || url.password) continue;
      const block=el("section"), link=el("a",(source.title || url.hostname)+" ↗");
      link.href=url.href;
      link.target="_blank";
      link.rel="noopener noreferrer";
      const info=el("small");
      let record=sourcesByUrl.get(url.href);
      if (!record) {
        record={labels:[],excerpts:[],state:""};
        sourcesByUrl.set(url.href,record);
      }
      record.labels.push(info);
      if (source.state==="已采纳" || !record.state || record.state==="候选") record.state=source.state;
      if (source.date) record.date=source.date;
      if (name==="read_source" && row.failed) record.state="读取失败";
      if (name==="read_source" && !row.failed && record.state!=="已采纳") record.state="已读";
      for (const label of record.labels)
        label.textContent=[url.hostname,record.date,record.state].filter(Boolean).join(" · ");
      block.append(link,info);
      const excerpt=el("p");
      record.excerpts.push(excerpt);
      block.append(excerpt);
      if (source.quote && !/skip to (?:main )?content|press enter to search|opens in a new window/i.test(source.quote)) {
        if (source.state==="已采纳") {
          record.quote=source.quote;
          for(const place of record.excerpts) place.textContent="“"+record.quote+"”";
        } else if (!record.quote) excerpt.textContent=source.quote;
      }
      if (record.quote) excerpt.textContent="“"+record.quote+"”";
      row.body.append(block);
    }
    if (!row.body.childElementCount) row.body.append(el("p",pending?"等待返回结果…":memory?"仅记录条数，不展示记忆正文。":"没有返回更多信息。"));
    refresh();
    return true;
  }
  function finish() {
    if (done) return;
    done=true;
    for (const source of sourcesByUrl.values()) {
      if (source.state!=="已读") continue;
      for (const label of source.labels) label.textContent+=" · 未收录";
    }
    for (const r of rows.values()) if (r.pending) {
      r.pending=false;
      r.failed=true;
      r.item.className="failed";
      r.status.textContent="未收到结果";
      if (r.body.textContent==="等待返回结果…") r.body.replaceChildren();
      r.body.append(el("p","本次调用未返回结果。"));
    }
    // 给已经展开的行保留阅读位置。其余无法读取的页面归到一处，链接仍能打开。
    const missed=[...rows.values()].filter(r=>r.name==="read_source" && r.failed && !r.item.open);
    if (missed.length>1) {
      const group=el("details",null,"skipped");
      group.append(el("summary","未读到正文的尝试 · "+missed.length+" 次"));
      for (const r of missed) group.append(r.item);
      list.append(group);
    }
    refresh();
  }
  return {
    push, finish, get open(){return panel.open},
    get readCount(){return [...sourcesByUrl.values()].filter(s=>s.state==="已读"||s.state==="已采纳").length}
  };
}
