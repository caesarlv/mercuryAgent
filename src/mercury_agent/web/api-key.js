// 只有服务端要求 API 密钥时才加载。每个页面独立登录，不跨页面传递密钥。
(() => {
  const send = window.fetch.bind(window);
  let key = "";
  const login = document.createElement("dialog");
  login.style.cssText = "width:min(385px,91vw);padding:26px;border:1px solid #ddd;border-radius:20px;box-shadow:0 24px 95px #10213f30;color:#172235;background:white";
  login.innerHTML = `
    <style>#mercuryLogin::backdrop{background:#edf0f9ce;backdrop-filter:blur(10px)}</style>
    <form autocomplete="off" style="display:grid;gap:12px;margin:0">
      <strong style="font:650 20px system-ui">登录 Mercury</strong>
      <label for="apiKeyInput">API 访问密钥</label>
      <input id="apiKeyInput" type="password" autocomplete="off" required autofocus
        style="width:100%;padding:12px;border-radius:9px;border:1px solid #bbc4d5" placeholder="输入你的 Mercury 访问密钥">
      <small style="color:#59687f">只在当前页面内存中使用。刷新或进入其他页面时需要重新输入。</small>
      <span role="alert" style="color:#b43130;font-size:13px"></span>
      <button type="submit" style="background:#1166d9;padding:11px;color:white;border:0;border-radius:9px;font-weight:550">登录</button>
    </form>`;
  login.id = "mercuryLogin";
  document.body.append(login);
  login.addEventListener("cancel", event => event.preventDefault());
  login.showModal();
  const input = login.querySelector("input");
  const button = login.querySelector("button");
  const error = login.querySelector("[role=alert]");

  function request(input, init = {}) {
    const url = new URL(input, location.origin);
    if (url.origin !== location.origin || !url.pathname.startsWith("/api/v1/")) {
      return send(input, init);
    }
    const headers = new Headers(init.headers);
    headers.set("Authorization", "Bearer " + key);
    // 只在本服务调用 API，不携带密钥跟随重定向。
    return send(url.href, {...init, headers, redirect:"error", mode:"same-origin", cache:"no-store"});
  }

  login.querySelector("form").onsubmit = async event => {
    event.preventDefault();
    if (button.disabled) return;
    key = input.value.trim().replace(/^Bearer\s+/i, "");
    input.value = "";
    error.textContent = "";
    button.disabled = true;
    let actor;
    try {
      const result = await request("/api/v1/connectors");
      if (!result.ok) {
        error.textContent = result.status === 401 ? "密钥无效，请重新输入。" : "当前无法验证登录，请检查服务状态。";
        return;
      }
      actor = (await result.json()).actor;
      if (!actor) throw new Error();
    } catch {
      error.textContent = "登录失败，请检查密钥和服务连接。";
      return;
    } finally {
      if (!actor) {
        key = "";
        button.disabled = false;
        input.focus();
      }
    }
    login.close();
    login.remove();
    startPage(request, actor, accountStorage(window.localStorage, actor), accountStorage(window.sessionStorage, actor));
  };
  window.addEventListener("pagehide", () => { key = ""; input.value = ""; });
  window.addEventListener("pageshow", event => { if (event.persisted) location.reload(); });

  // 本地偏好、操作草稿与会话 ID 按登录身份隔离。密钥不交给存储对象。
  function accountStorage(storage, actor) {
    const prefix = "mercury.actor." + encodeURIComponent(actor) + ":";
    return {
      getItem: name => name === "mercury.userId" ? actor : storage.getItem(prefix + name),
      setItem: (name, value) => storage.setItem(prefix + name, value),
      removeItem: name => storage.removeItem(prefix + name),
    };
  }

  function startPage(fetch, mercuryActor, localStorage, sessionStorage) {
    // 原生下载链接不能自定义请求头，登录后通过同一请求函数下载原件。
    const originalFileLink = document.getElementById("download");
    if (originalFileLink) originalFileLink.addEventListener("click", async event => {
      event.preventDefault();
      try {
        const result = await fetch(originalFileLink.href);
        if (!result.ok) throw new Error();
        const link = document.createElement("a");
        link.href = URL.createObjectURL(await result.blob());
        link.download = document.getElementById("docTitle")?.textContent || "download";
        link.click();
        setTimeout(() => URL.revokeObjectURL(link.href), 60000);
      } catch {
        window.alert("下载失败，请检查访问权限。");
      }
    });
    /* MERCURY_PAGE */
  }
})();
