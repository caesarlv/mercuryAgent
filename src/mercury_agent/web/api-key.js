// 账号凭据仅在提交表单时发送。每个页面的请求绑定当前浏览器会话。
(() => {
  const send = window.fetch.bind(window);
  const endpoint = "/api/v1/session";
  const channel = window.BroadcastChannel ? new BroadcastChannel("mercury.web.session") : null;
  const options = {credentials:"same-origin", mode:"same-origin", redirect:"error", cache:"no-store"};
  const browserHeaders = {"X-Mercury-Session":"browser"};
  const root = document.documentElement;
  let active = null;
  let leaving = false;
  let pending = false;
  let mode = "login";
  let retryMode = "login";

  const login = document.createElement("dialog");
  login.className = "mercury-login";
  login.id = "mercuryLogin";
  login.setAttribute("aria-labelledby", "mercuryLoginTitle");
  login.innerHTML = `
    <form method="post" novalidate>
      <div class="login-brand">Mercury<small></small></div>
      <h2 id="mercuryLoginTitle"></h2>
      <p id="loginHint"></p>
      <dl id="registrationReceipt" hidden>
        <dt>工作区</dt><dd id="submittedTenant"></dd>
        <dt>用户名</dt><dd id="submittedUsername"></dd>
      </dl>
      <div class="login-fields">
        <div id="tenantField">
          <label for="loginTenant">工作区</label>
          <select id="loginTenant" name="tenant"></select>
        </div>
        <p id="registrationNotice" hidden role="status"></p>
        <div id="usernameField">
          <label for="loginUsername">用户名</label>
          <input id="loginUsername" name="username" type="text" autocomplete="username" required
            spellcheck="false" autocorrect="off" autocapitalize="none" placeholder="输入用户名">
        </div>
        <div id="currentField">
          <label for="currentPassword">当前密码</label>
          <input id="currentPassword" name="current_password" type="password" autocomplete="current-password" required placeholder="输入当前密码">
        </div>
        <div>
          <label id="passwordLabel" for="loginPassword">密码</label>
          <input id="loginPassword" name="password" type="password" autocomplete="current-password" required placeholder="输入密码">
        </div>
        <div id="confirmField">
          <label for="loginConfirm">确认密码</label>
          <input id="loginConfirm" name="confirm" type="password" autocomplete="new-password" required placeholder="再次输入密码">
        </div>
      </div>
      <div id="authError" role="alert"></div>
      <div class="login-actions">
        <button id="authCancel" type="button" hidden>取消</button>
        <button id="authSubmit" type="submit">登录</button>
      </div>
      <div class="login-switch"><span></span><button id="authToggle" type="button">申请注册</button></div>
    </form>`;
  const find = selector => login.querySelector(selector);
  const brand = find(".login-brand");
  const logo = document.querySelector("#mercuryHeader .mercury-brand svg")?.cloneNode(true);
  if (logo) {
    const gradient = logo.querySelector("linearGradient");
    if (gradient) {
      gradient.id = "loginGradient";
      logo.querySelector("rect").setAttribute("fill","url(#loginGradient)");
    }
    brand.prepend(logo);
  }
  brand.querySelector("small").textContent = root.dataset.environment || "";
  const form = find("form");
  const tenant = find("#loginTenant");
  const username = find("#loginUsername");
  const current = find("#currentPassword");
  const password = find("#loginPassword");
  const confirmPassword = find("#loginConfirm");
  const submit = find("#authSubmit");
  const cancel = find("#authCancel");
  const toggle = find("#authToggle");
  const error = find("#authError");
  const secretFields = [current, password, confirmPassword];
  const pageTitle = document.title;
  document.body.append(login);

  for (const input of secretFields) {
    const wrap = document.createElement("div");
    wrap.className = "login-secret";
    const reveal = document.createElement("button");
    reveal.type = "button";
    reveal.setAttribute("aria-label", "显示" + input.labels[0].textContent);
    reveal.setAttribute("aria-controls", input.id);
    reveal.setAttribute("aria-pressed","false");
    reveal.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">
      <path d="M2 12s3.4-7 10-7 10 7 10 7-3.4 7-10 7S2 12 2 12z"/>
      <circle cx="12" cy="12" r="3"/><path class="slash" d="M3 3l18 18"/>
    </svg>`;
    input.replaceWith(wrap);
    wrap.append(input, reveal);
    reveal.onclick = () => {
      const show = input.type === "password";
      input.type = show ? "text" : "password";
      reveal.setAttribute("aria-pressed",String(show));
      input.focus();
    };
  }

  function clearSecrets() {
    for (const input of secretFields) {
      input.value = "";
      input.type = "password";
      input.nextElementSibling.setAttribute("aria-pressed","false");
    }
  }

  function updateRegistration() {
    const closed = mode === "register" && tenant.selectedOptions[0]?.dataset.closed === "true";
    const notice = find("#registrationNotice");
    notice.hidden = !closed;
    notice.textContent = closed ? "此工作区未开放注册，请联系租户管理员。" : "";
    submit.disabled = closed;
    username.disabled = password.disabled = closed;
    confirmPassword.disabled = closed || (mode !== "register" && mode !== "password");
  }
  tenant.onchange = () => {
    clearSecrets();
    updateRegistration();
  };

  function showForm(next, message = "") {
    mode = next;
    const changing = mode === "password";
    const registering = mode === "register";
    const submitted = mode === "submitted";
    const retry = mode === "retry";
    const heading = {
      retry:"暂时无法连接", password:"修改密码", register:"申请注册",
      submitted:"注册申请已提交", login:active ? "切换账号" : "登录工作区",
    }[mode];
    if (!active) document.title = heading + " · Mercury";
    find("h2").textContent = heading;
    find("#loginHint").textContent = {
      password:"修改后，其他设备需要重新登录。",
      register:"工作区管理员审核通过后，你就可以登录了。",
      submitted:"正在等待管理员审核。通过后，请用下方账号和刚才设置的密码登录。",
      login:"在此浏览器保持登录 7 天。",
    }[mode] || "";
    find("#loginHint").hidden = retry;
    find("#registrationReceipt").hidden = !submitted;
    find(".login-fields").hidden = retry || submitted;
    find("#tenantField").hidden = changing || tenant.options.length < 2;
    find("#usernameField").hidden = changing;
    find("#currentField").hidden = current.disabled = !changing;
    find("#confirmField").hidden = !changing && !registering;
    find("#passwordLabel").textContent = changing ? "新密码" : "密码";
    password.nextElementSibling.setAttribute("aria-label", changing ? "显示新密码" : "显示密码");
    password.autocomplete = changing || registering ? "new-password" : "current-password";
    password.placeholder = changing || registering ? "8–128 个字符" : "输入密码";
    username.placeholder = registering ? "3–32 位，以字母或数字开头" : "输入用户名";
    username.readOnly = changing;
    clearSecrets();
    error.textContent = message;
    find(".login-switch").hidden = changing || retry || submitted;
    find(".login-switch span").textContent = registering ? "已有账号？" : "还没有账号？";
    toggle.textContent = registering ? "去登录" : "申请注册";
    cancel.hidden = !active;
    cancel.textContent = submitted ? "完成" : "取消";
    submit.textContent = {
      retry:"重新连接", password:"保存新密码", register:"提交申请",
      submitted:"返回登录", login:active ? "切换账号" : "登录",
    }[mode];
    if (submitted) submit.setAttribute("aria-describedby","mercuryLoginTitle loginHint registrationReceipt");
    else submit.removeAttribute("aria-describedby");
    updateRegistration();
    if (!login.open) login.showModal();
    if (retry || submitted) submit.focus();
    else if (changing) current.focus();
    else if (submit.disabled) (tenant.options.length > 1 ? tenant : toggle).focus();
    else username.focus();
  }

  async function promptLogin(next = "login") {
    if (leaving) return;
    retryMode = next;
    if (next === "password") {
      username.value = active.username;
    } else {
      try {
        const response = await send(endpoint + "/workspaces", {...options,headers:browserHeaders});
        if (!response.ok) throw Error();
        const {workspaces} = await response.json();
        if (!workspaces?.length) throw Error();
        tenant.replaceChildren(...workspaces.map(w => {
          const item = new Option(w.name || w.id, w.id);
          item.dataset.closed = String(w.registration_open === false);
          return item;
        }));
        if (active) tenant.value = active.tenant;
        username.value = "";
      } catch {
        showForm("retry","未能加载工作区，请检查连接后重试。");
        return;
      }
    }
    showForm(next);
  }

  function resetPage() {
    if (leaving) return;
    leaving = true;
    // 切换账号后丢弃旧页面的知识库、用户和编辑器定位参数。
    root.style.visibility = "hidden";
    history.replaceState(null, "", "/");
    location.reload();
  }

  async function logout() {
    const result = await send(endpoint, {
      ...options, method:"DELETE", headers:{"X-Mercury-Session":active.session_id},
    });
    if (!result.ok && result.status !== 401) throw Error("退出失败");
    channel?.postMessage("changed");
    resetPage();
  }

  async function request(resource, init = {}) {
    const url = new URL(resource instanceof Request ? resource.url : resource, location.href);
    if (url.origin !== location.origin || !url.pathname.startsWith("/api/v1/")) {
      return send(resource, init);
    }
    if (leaving) throw new DOMException("登录已变更", "AbortError");
    const headers = new Headers(init.headers ?? resource.headers);
    headers.set("X-Mercury-Session", active.session_id);
    const response = await send(resource, {...init, ...options, headers});
    // 部分连接器自身也可能返回 401，先复核网页登录，避免误登出和重载循环。
    if (response.status === 401) await restore();
    return response;
  }

  function start(info) {
    active = info;
    root.dataset.tenant = info.tenant_name || info.tenant || "";
    root.dataset.role = info.role;
    root.removeAttribute("data-auth-pending");
    document.title = pageTitle;
    if (login.open) login.close();
    const storage = store => accountStorage(store, info.actor, info.tenant);
    startPage(request, info.actor, storage(window.localStorage), storage(window.sessionStorage), {
      username:info.username, role:info.role, expires_at:info.expires_at, passwordEnabled:info.password_enabled !== false,
      switchAccount: () => promptLogin(), changePassword: () => promptLogin("password"), logout,
    });
    const delay = info.expires_at * 1000 - Date.now();
    if (delay > 0) setTimeout(restore, delay + 1000);
  }

  async function restore() {
    if (pending || leaving) return;
    pending = true;
    let info;
    try {
      const response = await send(endpoint, {...options, headers:browserHeaders});
      if (response.status === 401) {
        if (active) resetPage();
        else await promptLogin();
        return;
      }
      if (!response.ok) throw Error();
      info = await response.json();
      if (!info.actor || !info.session_id) throw Error();
    } catch {
      if (!active) showForm("retry","请检查网络连接，然后重试。");
      return;
    } finally {
      pending = false;
    }
    if (!active) start(info);
    else if (info.session_id !== active.session_id || info.role !== active.role) resetPage();
  }

  function invalid(input, message) {
    error.textContent = message;
    input.focus();
  }
  form.oninput = () => { error.textContent = ""; };
  toggle.onclick = () => showForm(mode === "login" ? "register" : "login");
  cancel.onclick = () => login.close();
  login.addEventListener("cancel", event => {
    if (!active || pending) event.preventDefault();
  });
  login.addEventListener("close", clearSecrets);
  form.onsubmit = async event => {
    event.preventDefault();
    if (pending || leaving) return;
    if (submit.disabled) return;
    if (mode === "submitted") return showForm("login");
    if (mode === "retry") return active ? promptLogin(retryMode) : restore();
    const name = username.value.trim();
    const changing = mode === "password";
    if (!changing && !name) return invalid(username,"请输入用户名。");
    if (mode === "register" && !/^[a-zA-Z0-9][a-zA-Z0-9._-]{2,31}$/.test(name)) {
      return invalid(username,"用户名须为 3–32 位，以字母或数字开头，可包含点、下划线和短横线。");
    }
    if (changing && !current.value) return invalid(current,"请输入当前密码。");
    if (!password.value) return invalid(password,"请输入密码。");
    if (mode !== "login") {
      const length = Array.from(password.value).length;
      if (!password.value.trim() || length < 8 || length > 128) {
        return invalid(password,"密码需要 8–128 个字符，不能全为空格。");
      }
      if (password.value !== confirmPassword.value) return invalid(confirmPassword,"两次输入的密码不一致。");
    }
    pending = submit.disabled = cancel.disabled = toggle.disabled = tenant.disabled = true;
    const action = submit.textContent;
    submit.textContent = mode === "login" ? "正在登录…" : changing ? "正在保存…" : "正在提交…";
    error.textContent = "";
    let info;
    try {
      const body = changing ? {current_password:current.value,new_password:password.value} :
        {tenant:tenant.value, username:name, password:password.value};
      const response = await send(mode === "login" ? endpoint : endpoint + "/" + mode, {
        ...options, method:"POST", body:JSON.stringify(body),
        headers:{"Content-Type":"application/json","X-Mercury-Session":changing ? active.session_id : "browser"},
      });
      info = await response.json();
      if (!response.ok) {
        error.textContent = info.error?.message || "操作失败，请重试。";
        if (response.status === 401 || (mode === "login" && response.status === 403)) {
          const target = changing ? current : password;
          target.value = "";
          target.focus();
        }
        return;
      }
      if (mode === "register") {
        if (response.status !== 202 || info.status !== "pending" || info.tenant !== body.tenant ||
            info.username !== body.username) throw Error();
      } else if (!info.actor || !info.session_id) throw Error();
    } catch {
      error.textContent = "未能连接服务器，请检查网络后重试。";
      return;
    } finally {
      pending = submit.disabled = cancel.disabled = toggle.disabled = tenant.disabled = false;
      submit.textContent = action;
    }
    // 提交申请不改变登录身份，也不需要让其他标签页重载。
    if (mode === "register") {
      username.value = info.username;
      find("#submittedTenant").textContent = info.tenant_name || tenant.selectedOptions[0].text;
      find("#submittedUsername").textContent = info.username;
      return showForm("submitted");
    }
    clearSecrets();
    channel?.postMessage("changed");
    if (active) resetPage();
    else start(info);
  };

  if (channel) channel.onmessage = () => {
    if (!pending) resetPage();
  };
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && active) restore();
  });
  window.addEventListener("pagehide", event => {
    clearSecrets();
    if (event.persisted) root.style.visibility = "hidden";
  });
  window.addEventListener("pageshow", event => {
    if (event.persisted) location.reload();
  });
  restore();

  // 本地偏好、操作草稿与会话 ID 按登录身份隔离，密码不写入本地存储。
  function accountStorage(storage, actor, tenant) {
    const prefix = "mercury.actor." + (tenant?encodeURIComponent(tenant)+":":"") + encodeURIComponent(actor) + ":";
    return {
      getItem: name => name === "mercury.userId" ? actor : storage.getItem(prefix + name),
      setItem: (name, value) => storage.setItem(prefix + name, value),
      removeItem: name => storage.removeItem(prefix + name),
    };
  }

  function startPage(fetch, mercuryActor, localStorage, sessionStorage, mercurySession) {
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
