// 页面初始化时固定身份，避免异步请求执行到一半被别的标签页换成另一个用户。
const workspaceAccount = (() => {
  const get = id => document.getElementById(id);
  const locked = typeof mercuryActor !== "undefined";
  const admin = locked && ["admin","super_admin"].includes(mercurySession.role);
  const storageKey = "mercury.userId";
  const id = locked ? mercuryActor : localStorage.getItem(storageKey) || "local-user";
  const dialog = get("accountDialog");
  const select = get("userSelect");
  const help = get("accountHelp");
  const users = new Map();
  const currentPath = location.pathname;
  const tab = currentPath.startsWith("/agents/") ? "/admin" : currentPath === "/app" ? "/" : currentPath === "/graph/manage" ? "/graph" : currentPath;
  for (const link of get("mercuryNav").querySelectorAll("a")) {
    if (link.pathname === tab) link.setAttribute("aria-current", "page");
  }
  get("connectorsLink").href = "/connectors?" + new URLSearchParams({user_id:id});
  get("accountButton").onclick = () => dialog.showModal();
  get("closeAccount").onclick = () => dialog.close();
  get("accountPicker").hidden = locked;
  const environment = document.documentElement.dataset.environment;
  if (environment) get("accountTitle").textContent = "当前用户 · " + environment;
  if (locked) {
    if (!admin) {
      get("adminLink").textContent = "我的 Agent";
      if (currentPath === "/admin") {
        document.title = "我的 Agent · Mercury";
        document.querySelector(".heading h1").textContent = "我的 Agent";
      }
    }
    if (admin) {
      get("managementLink").hidden = false;
      get("managementLink").textContent = mercurySession.role === "super_admin" ? "租户管理" : "成员管理";
    }
    const role = get("accountRole");
    role.hidden = false;
    role.textContent = mercurySession.role === "super_admin" ? "超级管理员" : admin ? "租户管理员" : "普通用户";
    const password = get("changePassword");
    password.hidden = !mercurySession.passwordEnabled;
    password.onclick = () => {
      dialog.close();
      mercurySession.changePassword();
    };
    const logout = get("logout");
    const change = get("switchAccount");
    get("accountSession").hidden = false;
    const expiry = new Date(mercurySession.expires_at * 1000).toLocaleString("zh-CN", {
      month:"long", day:"numeric", hour:"2-digit", minute:"2-digit",
    });
    help.textContent = "登录有效至 " + expiry + "。切换或退出会同步到各标签页。";
    if (password.hidden) help.textContent += "请先在服务器上初始化此账号的密码。";
    change.onclick = () => {
      dialog.close();
      mercurySession.switchAccount();
    };
    logout.onclick = async () => {
      password.disabled = change.disabled = logout.disabled = true;
      logout.textContent = "正在退出…";
      try {
        await mercurySession.logout();
      } catch {
        help.textContent = "未能退出，请检查网络后重试。";
        password.disabled = change.disabled = logout.disabled = false;
        logout.textContent = "退出登录";
      }
    };
  }

  function label(uid) {
    const user = users.get(uid);
    if (user) return user.display_name === user.username ? user.username : user.display_name + " · @" + user.username;
    return locked && uid === id ? mercurySession.username || uid : uid;
  }
  function display() {
    const user = users.get(id);
    const name = user?.display_name || label(id);
    get("accountName").textContent = name;
    const tenant=document.documentElement?.dataset?.tenant;
    get("accountHandle").textContent = locked
      ? tenant || "@" + mercurySession.username
      : user ? "@" + user.username : "用户 ID";
    get("accountAvatar").textContent = Array.from(name)[0]?.toUpperCase() || "人";
    get("accountButton").title = locked ? label(id) : label(id) + " · " + id;
    get("accountButton").setAttribute("aria-label", "当前用户 " + label(id));
    get("accountDisplay").textContent = label(id);
    get("accountId").textContent = locked ? (tenant ? "工作区 · " + tenant : "") : "用户 ID　" + id;
  }

  // 主动切换后回到同一工作区的起点。清除上一身份独有的 URL 参数、表单和运行状态。
  function navigateToUser(uid, external=false) {
    if (locked || uid === id || !uid) return;
    const pendingFiles = window.builderMaterials?.hasPending();
    if (!external && (pendingFiles || location.pathname === "/knowledge")) {
      if (!confirm("切换用户将重新打开当前工作区，未提交的表单和待上传文件不会随用户切换。继续吗？")) {
        select.value = id;
        return;
      }
    }
    if (!external) localStorage.setItem(storageKey, uid);
    if (external && pendingFiles) {
      sessionStorage.setItem("mercury.uploadNotice." + id, "用户已切换，待上传的文件未提交，请重新选择。");
    }
    const path = location.pathname;
    const target = path === "/agents/edit" ? "/admin" : path;
    const params = target === "/connectors" ? "?" + new URLSearchParams({user_id:uid}) : "";
    location.replace(target + params);
  }
  select.onchange = () => navigateToUser(select.value);
  get("addUser").onclick = async () => {
    const username = prompt("用户标识（英文、数字、点、下划线或短横线）")?.trim();
    if (!username) return;
    const display_name = prompt("显示名称",username)?.trim();
    if (!display_name) return;
    try {
      const response = await fetch("/api/v1/users", {
        method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({username,display_name})
      });
      const result = await response.json();
      if (!response.ok) throw Error(result.error?.message || "创建用户失败，请检查用户标识。");
      users.set(result.id,result);
      select.append(new Option(label(result.id),result.id));
      navigateToUser(result.id);
    } catch(error) { help.textContent = error.message; }
  };
  function recheckUser() {
    if (locked) return;
    const next = localStorage.getItem(storageKey) || "local-user";
    if (next !== id) navigateToUser(next,true);
  }
  window.addEventListener("storage", event => {
    if (event.key === storageKey || event.key === null) recheckUser();
  });
  window.addEventListener("pageshow", event => { if (event.persisted) recheckUser(); });

  display();
  async function loadUsers() {
    try {
      const response = await fetch("/api/v1/users",{cache:"no-store"});
      if (!response.ok) throw Error("未能读取用户信息，请刷新页面。");
      const result = await response.json();
      for (const user of result.users) users.set(user.id,user);
      if (!locked) {
        for (const uid of users.keys()) select.append(new Option(label(uid),uid));
        select.value = id;
      }
      display();
      if (!users.has(id)) help.textContent = "当前用户不存在，请切换到可用账号。";
    } catch(error) { help.textContent = error.message; }
  }
  const ready = loadUsers();
  return {id,locked,label,ready,admin};
})();
