// The graph owns all graph filters. The outer page owns browser history.
// "graph" is a live location (including focus/edge); "scope" freezes a search
// independently, so visiting another case never changes a prior search.
const legacy = ["cscope", "cmode", "cmod", "csub", "cstg", "cstk", "cvis", "cprn"];
export const graphFields = ["graph", "scope", ...legacy];
export const hasScope = s => Boolean(s.scope || s.cscope);
const expired = "旧版因果图的范围已失效，无法按原条件还原。";
const stale = "图谱与原范围中的案例不一致，已暂停检索。请重新选择范围或清除限制。";
const unavailable = "未能载入同一站点的生命周期图谱。请检查站点构建或重新加载页面。";

// URLs stay short for thousands of cases. Re-evaluate the saved query on
// reload, then check the complete ID set (not just a count or row offsets).
async function scopeKey({ ids, scope }) {
  if (!crypto.subtle) throw new Error("请通过 HTTPS 或 localhost 打开站点以校验图谱范围。");
  const bytes = new TextEncoder().encode(JSON.stringify([scope, [...ids].sort()]));
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return ids.length + "." + Array.from(digest, b => b.toString(16).padStart(2, "0")).join("") + scope;
}

export function createLifecycle({ docs, index, readState, writeState }) {
  const pane = document.getElementById("map-pane");
  const status = document.getElementById("map-status");
  const apply = document.getElementById("map-search");
  const open = document.getElementById("map-open");
  let frame, loading, cached;
  const rowOf = id => {
    if (id.includes("/")) {
      const row = index.byKey.get(id.replace("/", "\u0000"));
      if (docs[row]?.lifecycle_key !== id) throw new Error(stale);
      return row;
    }
    const rows = index.byId.get(id);
    if (rows?.length !== 1 || !docs[rows[0]].lifecycle) throw new Error(stale);
    return rows[0];
  };
  function checked(snapshot) {
    const rows = new Set(snapshot.ids.map(rowOf));
    if (rows.size !== snapshot.ids.length || !snapshot.scope.startsWith("#")) throw new Error(stale);
    return rows;
  }
  function reset(s) {
    const next = { ...s, graph: "", scope: "", k: 0 };
    for (const key of legacy) next[key] = "";
    return next;
  }
  function problem(message) {
    apply.disabled = true;
    open.hidden = true;
    if (frame) frame.hidden = true;
    status.hidden = false;
    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "more";
    retry.textContent = "清除图谱条件，重新打开";
    retry.onclick = () => writeState({ ...reset(readState()), e: "" }, { push: true });
    status.replaceChildren(message, retry);
    status.focus();
  }
  function reflect(snapshot) {
    open.href = "lifecycle.html" + snapshot.hash;
    open.hidden = false;
    apply.textContent = "在 " + snapshot.ids.length.toLocaleString() + " 条中检索";
    apply.disabled = false; // Empty scope is allowed and must remain empty.
  }
  function changed(event) {
    const s = readState();
    if (s.view !== "map" || frame.hidden) return;
    try {
      const snap = frame.contentWindow.lifecycleBridge.read();
      if (event.type === "lifecycle-entry") {
        const id = event.detail.id;
        if (id !== snap.selected) throw new Error(stale);
        const entry = docs[rowOf(id)];
        writeState({ graph: snap.hash, q: id, e: entry.repo + "/" + entry.id }, { push: true });
        return;
      }
      reflect(snap);
      // Do not redraw the iframe (and lose the active input) on its own events.
      writeState({ ...s, graph: snap.hash }, { push: !event.detail?.replace, silent: true });
    } catch (err) { problem(err.message); }
  }
  function mount(hash) {
    if (loading) return loading;
    frame = document.createElement("iframe");
    frame.id = "map-frame";
    frame.title = "生命周期故障传播图谱";
    frame.src = "lifecycle.html" + hash;
    loading = new Promise((resolve, reject) => {
      frame.addEventListener("load", () => {
        const win = frame.contentWindow;
        if (!win.lifecycleBridge) {
          frame.remove();
          loading = null;
          reject(new Error(unavailable));
          return;
        }
        win.addEventListener("lifecycle-change", changed);
        win.addEventListener("lifecycle-entry", changed);
        resolve(win.lifecycleBridge);
      }, { once: true });
      pane.append(frame);
    });
    return loading;
  }

  apply.addEventListener("click", async () => {
    const s = readState();
    const before = location.hash;
    apply.disabled = true;
    try {
      const snap = frame.contentWindow.lifecycleBridge.read();
      const rows = checked(snap);
      const scope = await scopeKey(snap);
      if (before !== location.hash) return;
      cached = { scope, rows };
      // A new scope starts a clean browse, even when a previous query had
      // category, pattern, confidence or repository constraints.
      writeState({ scope, graph: snap.hash, mode: s.mode }, { push: true });
    } catch (err) { if (before === location.hash) problem(err.message); }
  });

  async function show(s, current, focus) {
    apply.disabled = true;
    open.hidden = true;
    const held = docs[index.byKey.get(s.e.replace("/", "\u0000"))];
    const hash = s.graph || (held?.lifecycle ? "#id=" + encodeURIComponent(held.lifecycle_key || held.id) : "");
    try {
      if (legacy.some(k => s[k])) throw new Error(expired);
      if (hash && !hash.startsWith("#")) throw new Error(stale);
      const api = await mount(hash);
      if (!current()) return;
      frame.hidden = false;
      status.hidden = true;
      if (api.read().hash !== hash) {
        api.restore(hash);
        frame.contentWindow.scrollTo(0, 0);
      }
      const snap = api.read();
      const requested = new URLSearchParams(hash.slice(1)).get("id");
      if (requested && snap.selected !== requested) {
        throw new Error("该案例不在当前图谱范围中，请清除条件后重新选择。");
      }
      reflect(snap);
      if (focus) frame.focus({ preventScroll: true });
    } catch (err) { if (current()) problem(err.message); }
  }

  async function resolve(s, current) {
    if (s.cscope) throw new Error(expired);
    if (!s.scope) return null;
    if (s.scope === cached?.scope) return cached.rows;
    if (!/^\d+\.[0-9a-f]{64}#./.test(s.scope)) throw new Error(stale);
    const hash = s.scope.slice(s.scope.indexOf("#"));
    const api = await mount(hash);
    if (!current()) return null;
    if (api.read().scope !== hash) api.restore(hash);
    const snap = api.read();
    const rows = checked(snap);
    if (snap.scope !== hash || await scopeKey(snap) !== s.scope) throw new Error(stale);
    cached = { scope: s.scope, rows };
    return rows;
  }
  return { show, resolve, reset };
}
