// 同一申请刷新后可重新获取剩余有效期内的二维码。授权 URL 不进入模型、会话历史或本地存储。
async function feishuScan(box, actions, {onFinish, incremental = false, active = () => true, replacePending = false}) {
  const actor = workspaceAccount.id;
  let data, timer, busy = false, done = false;
  const alive = () => box.isConnected && active() && actor === workspaceAccount.id;
  const post = async (suffix, body) => {
    const path = "/api/v1/connectors/feishu/authorize" + suffix;
    const response = await fetch(path + "?" + new URLSearchParams({actor_id:actor}), {
      method:"POST", cache:"no-store", redirect:"error", referrerPolicy:"no-referrer",
      headers:body ? {"Content-Type":"application/json"} :
        data?.attempt_id ? {"X-Feishu-Attempt":data.attempt_id} : {},
      body:body && JSON.stringify(body)
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const error = new Error(data.error?.message || "飞书授权服务暂不可用，请重试。");
      error.code = data.error?.code;
      throw error;
    }
    return data;
  };
  const add = (parent, tag, text) => {
    const item = document.createElement(tag);
    if (text) item.textContent = text;
    parent.append(item);
    return item;
  };
  box.hidden = false;
  box.replaceChildren();
  const dialog = add(box, "dialog");
  dialog.className = "mercury-scan";
  dialog.setAttribute("aria-label","飞书扫码授权");
  add(dialog,"h3","飞书扫码授权");
  const prompt = add(dialog, "div", "正在向飞书申请二维码…");
  prompt.setAttribute("role","status");
  // 弹窗在请求前就展示，慢网络或手机窄屏下也能立刻看到反馈。
  dialog.showModal();
  dialog.oncancel = event => { event.preventDefault(); if (timer) poll(true); };
  try {
    data = await post("", {actions, incremental, replace_pending:replacePending});
  } catch (error) {
    if (!alive()) return;
    if (error.code !== "login_pending") return finish("error", error.message);
    prompt.textContent = "上次扫码尚未完成，申请范围与本次不同。换码会停止上次等待，已生效的授权不变。";
    const buttons = add(dialog,"div");
    buttons.className = "actions";
    const replace = add(buttons,"button","按本次范围重新生成二维码");
    const back = add(buttons,"button","返回");
    replace.type = back.type = "button";
    replace.onclick = () => {
      dialog.close();
      feishuScan(box,actions,{onFinish,incremental,active,replacePending:true})
        .catch(() => finish("error","换码失败，请重试。"));
    };
    back.onclick = () => finish("cancelled","仍保留上一次扫码等待。");
    dialog.oncancel = event => { event.preventDefault(); back.click(); };
    return;
  }
  if (!alive()) { dialog.close(); return; }
  const deadline = data && Date.now() + Number(data.expires_in) * 1000;
  if (data) {
    let url;
    try { url = new URL(data.verification_url); } catch { /* 只显示通用错误 */ }
    if (url?.protocol === "https:" && url.hostname.endsWith(".feishu.cn") &&
        !url.username && !url.password && !url.port) {
      const png = data.qr_data_uri;
      if (typeof png === "string" && /^data:image\/png;base64,[A-Za-z0-9+/]+=*$/.test(png)) {
        const img = add(dialog,"img");
        img.alt = "用飞书扫一扫，确认授权";
        img.width = img.height = 248;
        img.src = png;
        img.style.cssText = "display:block;width:248px;max-width:100%;height:auto;margin:12px auto;background:white;border-radius:8px";
        prompt.textContent = "请用飞书扫一扫，核对账号和权限后确认。请勿转发二维码。";
      } else {
        prompt.textContent = "请通过下方链接在飞书确认授权。";
      }
      const link = add(dialog,"a","在浏览器中打开飞书授权页 ↗");
      link.href = url.href;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
    } else {
      prompt.textContent = "未取得有效的飞书链接，请取消后重试。";
    }
  }
  const status = add(dialog, "div");
  status.style.margin = "8px 0";
  const buttons = add(dialog, "div");
  buttons.className = "approval-actions actions";
  const check = add(buttons, "button", "检查授权结果");
  const cancel = add(buttons, "button", "取消本次扫码");
  check.type = cancel.type = "button";
  function remaining() {
    const seconds = deadline ? Math.max(0, Math.ceil((deadline - Date.now()) / 1000)) : 0;
    return seconds ? " · 剩余 " + Math.floor(seconds/60) + " 分 " + seconds%60 + " 秒" : "";
  }
  const waiting = () => { status.textContent = "等待确认，扫码后自动检查" + remaining(); };
  function finish(state, note) {
    done = true;
    clearTimeout(timer);
    dialog.close();
    box.replaceChildren();
    return onFinish(state,note);
  }
  async function poll(stop = false) {
    if (busy || done || !alive()) return;
    clearTimeout(timer);
    busy = check.disabled = cancel.disabled = true;
    try {
      const result = await post(stop ? "/cancel" : "/check");
      if (!alive()) return;
      if (result.state === "completed") return finish("completed","飞书授权已确认。");
      if (result.state === "cancelled") return finish("cancelled","已停止等待扫码。");
      if (result.state !== "pending" || (deadline && Date.now() >= deadline))
        return finish("expired","二维码已失效，请重新扫码。");
      waiting();
    } catch (error) {
      if (!alive()) return;
      if (error.code) return finish("error",error.message);
      if (deadline && Date.now() >= deadline) return finish("expired","请重新核对授权状态。");
      status.textContent = "暂时无法连接服务，稍后自动重试。";
    } finally {
      busy = check.disabled = cancel.disabled = false;
      if (!done && alive()) timer = setTimeout(poll, 3000);
    }
  }
  waiting();
  check.onclick = () => poll();
  cancel.onclick = () => poll(true);
  cancel.focus({preventScroll:true});
  timer = setTimeout(poll, 3000);
}
