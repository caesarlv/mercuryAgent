(() => {
  const editor = document.getElementById("editor");
  const tabs = Array.from(document.querySelectorAll("#panelNav [data-panel]"));
  const panels = new Map(tabs.map(tab => [tab.dataset.panel, document.getElementById(tab.dataset.panel)]));
  const tabList = document.querySelector("#panelNav .tabList");
  const stacked = window.matchMedia("(max-width: 1080px)");
  const mobile = window.matchMedia("(max-width: 720px)");
  const inspector = document.getElementById("configInspector");
  let current;

  function showPanel(id, {focus = false, updateUrl = true} = {}) {
    const panel = panels.get(String(id).replace(/^#/, ""));
    if (!panel || panel.hidden) return false;
    const previous = current;
    current = panel.id;
    for (const tab of tabs) {
      const active = tab.dataset.panel === current;
      tab.tabIndex = active ? 0 : -1;
      tab.setAttribute("aria-selected", String(active));
      panels.get(tab.dataset.panel).toggleAttribute("data-active", active);
      if (focus && active) tab.focus();
    }
    editor.dataset.enhanced = "";
    if (previous && previous !== current) {
      const topInset = mobile.matches ? document.getElementById("panelNav").offsetHeight : document.querySelector(".titleStrip").offsetHeight;
      if (panel.getBoundingClientRect().top < topInset + document.getElementById("mercuryHeader").offsetHeight) panel.scrollIntoView({block: "start"});
    }
    if (updateUrl && location.hash.slice(1) !== current) {
      const url = new URL(location.href);
      url.hash = current;
      history.replaceState(history.state, "", url);
    }
    return true;
  }

  // Specialized runtimes can hide configuration groups after their definitions arrive.
  function syncAvailability() {
    for (const tab of tabs) tab.hidden = panels.get(tab.dataset.panel).hidden;
    if (!current || panels.get(current).hidden) {
      const target = tabs.find(tab => !tab.hidden);
      if (target) showPanel(target.dataset.panel, {updateUrl: Boolean(location.hash)});
    }
  }
  window.showBuilderPanel = showPanel;
  for (const tab of tabs) tab.addEventListener("click", () => showPanel(tab.dataset.panel));
  tabList.addEventListener("keydown", event => {
    const available = tabs.filter(tab => !tab.hidden);
    const index = available.indexOf(event.target);
    if (index < 0) return;
    const offsets = stacked.matches ? {ArrowLeft: -1, ArrowRight: 1} : {ArrowUp: -1, ArrowDown: 1};
    let next;
    if (event.key === "Home") next = available[0];
    else if (event.key === "End") next = available[available.length - 1];
    else if (event.key in offsets) next = available[(index + offsets[event.key] + available.length) % available.length];
    if (next) {
      event.preventDefault();
      showPanel(next.dataset.panel, {focus: true});
    }
  });
  // Browser validation needs the first invalid input visible before it receives focus.
  editor.addEventListener("invalid", event => {
    const firstInvalid = editor.querySelector("input:invalid, textarea:invalid, select:invalid");
    const panel = firstInvalid?.closest(".cfgPanel");
    if (panel && event.target === firstInvalid) showPanel(panel.id);
  }, true);
  const observer = new MutationObserver(syncAvailability);
  for (const panel of panels.values()) observer.observe(panel, {attributes: true, attributeFilter: ["hidden"]});
  window.addEventListener("hashchange", () => showPanel(location.hash, {updateUrl: false}));
  function setOrientation() {
    tabList.setAttribute("aria-orientation", stacked.matches ? "horizontal" : "vertical");
  }
  function setInspector() {
    inspector.open = !mobile.matches;
  }
  stacked.addEventListener("change", setOrientation);
  mobile.addEventListener("change", setInspector);
  setOrientation();
  setInspector();
  showPanel(location.hash, {updateUrl: false});
  syncAvailability();
})();
