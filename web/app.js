"use strict";

(() => {
  const $ = id => document.getElementById(id);
  const modal = $("modal");
  const mediaUrls = new Map();
  function fetchMediaUrl(id) {
    if (!id || !code) return Promise.resolve(null);
    if (!mediaUrls.has(id)) {
      mediaUrls.set(id, api("media/" + encodeURIComponent(id), undefined, true)
        .then(blob => URL.createObjectURL(blob))
        .catch(() => { mediaUrls.delete(id); return null; }));
    }
    return mediaUrls.get(id);
  }
  function clearMediaUrls() {
    for (const pending of mediaUrls.values()) {
      pending.then(url => { if (url) URL.revokeObjectURL(url); });
    }
    mediaUrls.clear();
  }
  const scene = makeScene($("scene"), (r, f) => {
    if (f) chooseFurniture(r, f);
    else if (r !== room) chooseRoom(r);
  }, cur => {
    if (viewMode === "walk" && cur && cur !== walkRoom) {
      walkRoom = cur;
      renderWalkHud();
      updateStageFoot();
    }
  }, null, fetchMediaUrl);
  let code, state, realState, exampleState, room, furniture, hitId, preview, walkRoom;
  let showExampleWhenHasHome = false, hideExampleWhenEmpty = false;
  let tab = "标签", combined = true, overhead = false, viewMode = "orbit", showChange = true;
  let busy = false, toastTimer, photoURL;
  const assetLabels = new Map(Object.entries({
    bed: "双人床", buffet: "餐边柜 / 矮柜", chair: "餐椅", coffee: "茶几",
    console: "电视柜 / 地柜", desk: "书桌", dining: "餐桌", dishwasher: "洗碗机",
    double: "双台盆洗手台", drawer: "床头柜 / 抽屉柜", fridge: "双门冰箱",
    kitchen: "厨房水槽", lounge: "单人休闲椅", office: "办公椅", oven: "嵌入式烤箱",
    shelf: "书架 / 置物架", sink: "洗手台", sofa: "布艺沙发", stove: "燃气灶",
    toilet: "马桶", tub: "浴缸", tv: "电视", vanity: "镜柜 / 浴室柜",
    wardrobe: "衣柜 / 高柜", washer: "洗衣机"
  }));
  const isExampleMode = () => !!state?.isExample;
  const hasRealHome = () => !!realState?.rooms?.length;
  const group = () => state.rooms.filter(r => r.group === room.group);
  const groupNo = r => [...new Set(state.rooms.map(x => x.group))].indexOf(r.group) + 1;
  const byId = (rows, id) => rows.find(row => row.id === id);
  const itemCount = f => f.containers.reduce((n, c) => n + c.items.length, 0);
  const terms = line => [...new Set(line.split(/[,，、;；]/).map(s => s.trim()).filter(Boolean))];
  const newId = () => Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, "0")).join("");
  const area = polygon => Math.abs(polygon.reduce((sum, p, index) => {
    const next = polygon[(index + 1) % polygon.length];
    return sum + p.x * next.z - p.z * next.x;
  }, 0) / 2);
  const number = value => Number(value.toFixed(2));
  const aiOff = "本地服务未配置 AI，外部调用已停用。";
  const categories = new Map(Object.entries({
    storage: "收纳家具", bed: "床", table: "桌类", sofa: "沙发", chair: "椅子", television: "电视",
    refrigerator: "冰箱", washerDryer: "洗衣机或烘干机", stove: "灶台", sink: "水槽", toilet: "马桶",
    bathtub: "浴缸", oven: "烤箱", dishwasher: "洗碗机", fireplace: "壁炉", stairs: "楼梯"
  }));

  function el(tag, cls, ...children) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    node.append(...children.filter(value => value != null));
    return node;
  }
  const div = (cls, ...children) => el("div", cls, ...children);
  const meta = text => el("p", "meta", text);
  const note = text => el("p", "note", text);
  const notice = text => el("p", "notice", text);
  const badge = (text, cls = "") => el("span", "badge " + cls, text);
  function icon(name) {
    const create = tag => document.createElementNS("http://www.w3.org/2000/svg", tag);
    const svg = create("svg"), use = create("use");
    svg.setAttribute("class", "icon");
    svg.setAttribute("aria-hidden", "true");
    use.setAttribute("href", "#i-" + name);
    svg.append(use);
    return svg;
  }
  function button(text, run, cls = "", symbol) {
    const node = el("button", cls, symbol ? icon(symbol) : null, text);
    node.type = "button";
    node.onclick = run;
    return node;
  }
  function tool(title, symbol, run, cls = "") {
    const node = button("", run, "square " + cls, symbol);
    node.title = title;
    node.setAttribute("aria-label", title);
    return node;
  }
  function toggle(text, on, run, cls = "") {
    const node = button(text, run, cls);
    node.setAttribute("aria-pressed", String(on));
    return node;
  }
  function field(value = "", placeholder = "", required = true) {
    const input = el("input");
    input.value = value;
    input.placeholder = placeholder;
    input.required = required;
    input.maxLength = 120;
    input.autocomplete = "off";
    return input;
  }
  const label = (text, input) => el("label", "", text, input);
  function checkbox(checked = false) {
    const input = el("input");
    input.type = "checkbox";
    input.checked = checked;
    return input;
  }
  const check = (input, text) => el("label", "check", input, el("span", "", text));
  function required(input) {
    const text = input.value.trim();
    if (!text) throw Error("请填写有效内容，不能只输入空格。");
    return text;
  }
  function toast(message) {
    clearTimeout(toastTimer);
    $("toast").textContent = message;
    $("toast").hidden = false;
    toastTimer = setTimeout(() => { $("toast").hidden = true; }, 3500);
  }

  // 配对凭据不持久化。所有媒体同样经过鉴权，不直接将 API 地址赋给图片或链接。
  async function api(route, data, binary = false) {
    const headers = { Authorization: "Bearer " + code };
    const options = { headers, cache: "no-store", redirect: "error", credentials: "omit" };
    if (data !== undefined) {
      options.method = "POST";
      if (data instanceof Blob) options.body = data;
      else {
        headers["Content-Type"] = "application/json";
        options.body = JSON.stringify(data);
      }
    }
    let response;
    try {
      response = await fetch("/api/" + route, options);
    } catch {
      throw Error("无法连接本地服务，请检查网络与服务状态。若刚才正在保存，请先刷新核对。");
    }
    if (!response.ok) {
      const message = (await response.json().catch(() => ({}))).error;
      throw Object.assign(Error(message || "操作失败，请重试。"), { status: response.status });
    }
    return binary ? response.blob() : response.json();
  }

  function close() {
    if (modal.open) modal.close();
    modal.replaceChildren();
    clearPhoto();
  }
  modal.addEventListener("cancel", event => {
    event.preventDefault();
    if (!busy) close();
  });
  function dialog(title, ...content) {
    clearPhoto();
    const heading = el("h2", "", title);
    heading.id = "dialog-title";
    const body = div("stack", ...content);
    modal.replaceChildren(div("spread", heading, tool("关闭", "close", close)), body);
    if (!modal.open) modal.showModal();
    modal.scrollTop = 0;
    return body;
  }
  function editor(title, fields, action, handler, danger = false) {
    const submit = el("button", "primary" + (danger ? " danger" : ""), action);
    submit.type = "submit";
    const error = el("p", "error");
    error.setAttribute("role", "alert");
    const form = el("form", "stack", ...fields, error,
      div("actions", button("取消", close), submit));
    dialog(title, form);
    form.onsubmit = event => {
      event.preventDefault();
      error.textContent = "";
      perform(handler, submit, error);
    };
    return submit;
  }
  function confirmAction(title, message, action, handler, destructive = false) {
    editor(title, [el("p", "", message)], action, handler, destructive);
  }
  async function perform(handler, trigger, error) {
    if (busy) return;
    busy = true;
    const original = trigger && Array.from(trigger.childNodes);
    if (trigger) trigger.textContent = "处理中…";
    const locked = [modal, $("desk"), $("welcome"), $("account"), $("search")];
    locked.forEach(node => { node.inert = true; });
    try {
      await handler();
    } catch (e) {
      if (e.status === 401) disconnect(e.message);
      else if (e.status === 409) {
        editor("空间数据已更新", [notice("本次操作没有保存。请获取最新版本后重新编辑，以免覆盖另一台设备的改动。")],
          "刷新数据", refresh);
      } else if (error) error.textContent = e.message;
      else if (modal.open) dialog("操作未完成", notice(e.message));
      else toast(e.message);
    } finally {
      if (trigger) trigger.replaceChildren(...original);
      locked.forEach(node => { node.inert = false; });
      busy = false;
    }
  }
  async function loadExample() {
    if (!exampleState) exampleState = await api("example");
    return exampleState;
  }
  async function resolveAndAccept(next, focusPlan = false) {
    const hadReal = hasRealHome();
    realState = next;
    if (!hadReal && next.rooms.length > 0) {
      showExampleWhenHasHome = false;
    }
    const wantExample = next.rooms.length === 0 ? !hideExampleWhenEmpty : showExampleWhenHasHome;
    if (wantExample) {
      const ex = await loadExample();
      accept({ ...ex, ai: next.ai, provider: next.provider }, false);
    } else {
      accept(next, focusPlan);
    }
  }
  async function refresh() {
    await resolveAndAccept(await api("state"));
    toast("已同步最新空间数据");
  }
  function openSettings() {
    const real = hasRealHome();
    const toggleBox = checkbox(real ? showExampleWhenHasHome : !hideExampleWhenEmpty);
    const desc = real
      ? "检测到已录入自己的家庭，示例家庭默认隐藏。勾选后可临时浏览和漫游 7 房间示例，取消勾选即返回我的家。"
      : "当前尚未录入自己的房间，默认展示 7 房间典型家庭示例（只读预览）。录入真实房间后示例将自动隐藏。";
    editor("设置", [
      div("stack tight",
        el("h4", "", "示例家庭"),
        check(toggleBox, "显示示例家庭（三室两卫一厨一书房）"),
        note(desc))
    ], "保存设置", async () => {
      if (real) showExampleWhenHasHome = toggleBox.checked;
      else hideExampleWhenEmpty = !toggleBox.checked;
      await resolveAndAccept(realState);
      toast(toggleBox.checked ? "已切换到示例家庭（只读预览）" : (real ? "已返回我的家" : "已隐藏示例家庭"));
    });
  }
  function disconnect(reason = "") {
    close();
    clearMediaUrls();
    code = state = realState = exampleState = room = furniture = preview = hitId = walkRoom = null;
    showExampleWhenHasHome = hideExampleWhenEmpty = false;
    tab = "标签";
    combined = true;
    overhead = false;
    viewMode = "orbit";
    scene.clear();
    for (const id of ["rail", "stage-head", "view-options", "compare", "zoom", "walk-hud", "stage-foot", "inspector", "ai", "toast"]) {
      $(id).replaceChildren();
    }
    $("walk-hud").hidden = true;
    if ($("viewport").classList.remove) $("viewport").classList.remove("walking");
    $("toast").hidden = $("account").hidden = $("search").hidden = $("desk").hidden = $("empty").hidden = true;
    $("welcome").hidden = $("pair").hidden = $("network").hidden = false;
    $("code").value = $("query").value = "";
    $("code").type = "password";
    $("reveal").textContent = "显示";
    $("home").textContent = "家庭空间管理";
    $("pair-error").textContent = reason;
  }
  $("reveal").onclick = () => {
    const show = $("code").type === "password";
    $("code").type = show ? "text" : "password";
    $("reveal").textContent = show ? "隐藏" : "显示";
  };
  $("pair").onsubmit = event => {
    event.preventDefault();
    $("pair-error").textContent = "";
    perform(async () => {
      code = required($("code"));
      const data = await api("state");
      $("code").value = "";
      await resolveAndAccept(data);
    }, null, $("pair-error"));
  };
  $("refresh").onclick = $("retry").onclick = () => perform(refresh);
  $("settings").onclick = () => openSettings();
  $("open-example").onclick = () => perform(async () => {
    hideExampleWhenEmpty = false;
    showExampleWhenHasHome = true;
    await resolveAndAccept(realState);
  });
  $("logout").onclick = () => disconnect();

  function accept(next, focusPlan = false) {
    close();
    const previous = room;
    state = next;
    if (!next.isExample) realState = next;
    room = byId(state.rooms, room?.id) || state.rooms[0];
    furniture = room && (byId(room.furniture, furniture?.id) || room.furniture[0]);
    preview = focusPlan && state.layouts.find(p => p.roomId === room?.id && !p.archived);
    hitId = null;
    showChange = true;
    if (room?.id !== previous?.id || room?.group !== previous?.group) scene.fit();
    $("home").textContent = state.home + " / " + state.floor;
    $("account").hidden = $("search").hidden = false;
    $("ai").textContent = state.isExample ? "示例预览 · 只读" : (state.ai ? "AI 可选" : "AI 未配置");
    $("ai").title = state.isExample ? "示例家庭仅供浏览与漫游，可在设置中关闭" : (state.ai ? state.provider || "每次调用需授权" : aiOff);
    $("ai").className = state.isExample ? "badge warm" : (state.ai ? "badge" : "badge neutral");
    $("pair").hidden = $("network").hidden = true;
    $("welcome").hidden = $("empty").hidden = !!room;
    $("desk").hidden = !room;
    if (room) render();
    else {
      scene.clear();
      $("rail").replaceChildren();
      $("inspector").replaceChildren();
    }
  }
  async function save(route, payload, message) {
    if (isExampleMode()) throw Error("示例家庭仅供预览与漫游，无法修改。");
    const next = await api(route, { revision: state.revision, ...payload });
    if (route === "stitch" || route === "compose") {
      combined = true;
      scene.fit();
    } else if (route === "detach") {
      combined = false;
      scene.fit();
    }
    await resolveAndAccept(next, route === "suggest" || route === "layout");
    toast(message);
  }
  function editRoom(change, message) {
    const copy = JSON.parse(JSON.stringify(room));
    change(copy, byId(copy.furniture, furniture?.id));
    return save("room", { room: copy }, message);
  }
  function chooseRoom(next) {
    if (room.group !== next.group || !combined) scene.fit();
    room = next;
    furniture = room.furniture[0];
    hitId = preview = null;
    if (viewMode === "walk") {
      walkRoom = next;
      scene.teleport(next);
    }
    render();
  }
  function chooseFurniture(nextRoom, next, match) {
    if (room !== nextRoom || match) {
      if (room.group !== nextRoom.group || !combined || match) scene.fit();
    }
    preview = null;
    furniture = next;
    room = nextRoom;
    hitId = match?.id;
    if (match) {
      tab = match.id === next.id ? "标签" : "库存";
      combined = false;
    } else if (tab === "布局") tab = "标签";
    render();
    if (match) {
      $("stage").scrollIntoView({ block: "nearest" });
      toast(match.path);
    }
  }
  $("search").onsubmit = event => {
    event.preventDefault();
    perform(async () => {
      const query = required($("query"));
      const suffix = isExampleMode() ? "&example=1" : "";
      const { hits } = await api("search?q=" + encodeURIComponent(query) + suffix);
      const list = div("stack tight");
      for (const hit of hits) {
        list.append(button(hit.path, () => {
          const r = byId(state.rooms, hit.roomId);
          const f = r && byId(r.furniture, hit.furnitureId);
          if (!f || (hit.id !== f.id && !f.containers.some(c => byId(c.items, hit.id)))) {
            editor("空间已变化", [note("当前数据未包含这件物品，请刷新后再次查找。")], "刷新数据", refresh);
            return;
          }
          close();
          chooseFurniture(r, f, hit);
        }, "entry", "pin"));
      }
      dialog("全屋寻物", meta(`「${query}」 · ${hits.length} 个结果`),
        hits.length ? list : note("没找到匹配的家具或物品。试试更短的名称或别名。"));
    });
  };

  function entry(obj, active, subtitle, onClick, type) {
    const content = div("grow", el("span", "cut", obj.name), el("small", "cut", subtitle));
    const node = toggle(content, active, onClick, "entry " + type);
    node.prepend(icon(type === "room" ? "room" : "box"));
    node.title = obj.name;
    return node;
  }
  function railSection(title, entries) {
    return div("rail-section", el("h3", "spread", title, badge(String(entries.length), "neutral")),
      div("scroll", ...entries, entries.length ? null : meta("未扫描到家具")));
  }
  function renderRail() {
    const rooms = state.rooms.map(r => entry(r, room === r, `组 ${groupNo(r)} · ${r.furniture.length} 件家具`,
      () => chooseRoom(r), "room"));
    const items = room.furniture.map(f => entry(f, f === furniture,
      `${f.movable ? "可移动" : "固定"} · ${itemCount(f)} 件物品`, () => chooseFurniture(room, f), "furniture"));
    $("rail").replaceChildren(railSection("房间", rooms), railSection("家具", items));
    for (const node of $("rail").querySelectorAll('[aria-pressed="true"]')) {
      const list = node.parentElement;
      const a = node.getBoundingClientRect(), b = list.getBoundingClientRect();
      if (a.bottom > b.bottom) list.scrollTop += a.bottom - b.bottom;
      if (a.right > b.right) list.scrollLeft += a.right - b.right;
    }
  }
  function renderWalkHud() {
    const hud = $("walk-hud");
    const isWalk = viewMode === "walk";
    hud.hidden = !isWalk;
    if ($("viewport").classList.remove) {
      if (isWalk) $("viewport").classList.add("walking");
      else $("viewport").classList.remove("walking");
    }
    if (!isWalk) {
      hud.replaceChildren();
      return;
    }
    const padButton = (text, title, f, r, t = 0) => {
      const btn = button(text, () => {}, "");
      btn.title = title;
      btn.setAttribute("aria-label", title);
      const start = event => {
        if (event.preventDefault) event.preventDefault();
        scene.setHoldMove(f, r, t);
      };
      const stop = () => scene.setHoldMove(0, 0, 0);
      btn.addEventListener("pointerdown", start);
      btn.addEventListener("pointerup", stop);
      btn.addEventListener("pointercancel", stop);
      btn.addEventListener("pointerleave", stop);
      return btn;
    };
    const pad = div("walk-pad",
      padButton("↺", "左转 (Q)", 0, 0, 1),
      padButton("W", "前进 (W/↑)", 1, 0, 0),
      padButton("↻", "右转 (E)", 0, 0, -1),
      padButton("A", "向左 (A/←)", 0, -1, 0),
      padButton("S", "后退 (S/↓)", -1, 0, 0),
      padButton("D", "向右 (D/→)", 0, 1, 0));
    const connected = combined ? group() : [room];
    const current = walkRoom || scene.getWalkRoom() || room;
    const collideBtn = toggle("防穿墙", scene.isCollisionEnabled(), () => {
      scene.toggleCollision();
      renderWalkHud();
    }, "walk-pill");
    const bar = div("walk-bar",
      ...connected.map(r => toggle(r.name, current?.id === r.id, () => {
        walkRoom = r;
        scene.teleport(r);
        renderWalkHud();
        updateStageFoot();
      }, "walk-pill")),
      collideBtn);
    if (current?.splat && current.polygon?.length >= 3 &&
        current.surfaces?.some(s => s.kind === "wall") && typeof WebGL2RenderingContext !== "undefined") {
      const light = toggle("网格光影", scene.isMeshLightingEnabled(current.id), () => {
        scene.toggleMeshLighting(current.id);
        renderWalkHud();
      }, "walk-pill");
      light.title = "开启后用重建墙体和家具计算光影，关闭后查看 3DGS 扫描原景";
      bar.append(light);
    }
    hud.replaceChildren(pad, bar);
  }
  function updateStageFoot() {
    if (!room) return;
    const isWalk = viewMode === "walk";
    $("stage-foot").replaceChildren(
      div("legend", el("span", "", "可移动"), el("span", "fixed", "固定"),
        el("span", "selected", preview ? "变动家具" : "已选择"), el("span", "window", "窗"), el("span", "door", "门 / 开口")),
      meta(isWalk ? `第一人称漫游 · 拖动环视 · WASD/方向键移动 · Q/E 转向 · 点击右上小地图瞬移 · 当前：${(walkRoom || room).name}` :
        preview ? `${preview.title} · ${showChange ? "虚线表示原位置，尚未应用" : "正在查看当前布局"}` :
        `${overhead ? "拖动平移" : "拖动旋转 · Shift + 拖动平移"} · 滚轮缩放 · 点选家具查看详情`));
  }
  function renderStage() {
    const connected = group();
    const visible = combined ? connected : [room];
    const count = room.furniture.reduce((n, f) => n + itemCount(f), 0);
    const hasOtherGroups = connected.length < state.rooms.length;
    const composeButton = button("拼合", composeHome, "", "home");
    composeButton.disabled = !hasOtherGroups;
    composeButton.title = hasOtherGroups ? "无需 AI，通过自由摆放或门洞对齐组成完整家庭" : "所有房间已在同一家庭坐标系";
    const stitchButton = button("拼接", stitch, "", "link");
    stitchButton.disabled = !state.ai || !hasOtherGroups;
    stitchButton.title = !state.ai ? aiOff : stitchButton.disabled ? "暂无其他扫描组" : "选择不同扫描组的房间";
    $("stage-head").replaceChildren(
      div("spread", el("h2", "cut grow", room.name), composeButton, stitchButton, tool("房间设置与附件", "more", roomSettings)),
      meta(`${area(room.polygon).toFixed(1)} m² · ${room.furniture.length} 件家具 · ${count} 件物品 · 扫描组 ${groupNo(room)}`));
    const setMode = next => {
      viewMode = next;
      overhead = next === "top";
      if (next === "walk") {
        combined = true;
        walkRoom = room;
      }
      scene.fit();
      renderStage();
    };
    const scope = all => { combined = all; scene.fit(); renderStage(); };
    $("view-options").replaceChildren(div("segment",
      toggle("三维", viewMode === "orbit", () => setMode("orbit")),
      toggle("俯视", viewMode === "top", () => setMode("top")),
      toggle("漫游", viewMode === "walk", () => setMode("walk"))));
    if (connected.length > 1) {
      $("view-options").append(div("segment", toggle("单间", !combined, () => scope(false)),
        toggle(`同组 ${connected.length} 间`, combined, () => scope(true))));
    }
    const isWalk = viewMode === "walk";
    $("zoom").replaceChildren(
      tool(isWalk ? "降低视角" : "放大", "plus", () => scene.magnify(1.25)),
      tool(isWalk ? "回到房间中心" : "复位视角", "fit", scene.fit),
      tool(isWalk ? "升高视角" : "缩小", "minus", () => scene.magnify(.8)));
    $("compare").replaceChildren();
    if (preview) {
      const compare = changed => { showChange = changed; renderStage(); };
      $("compare").append(div("segment", toggle("当前布局", !showChange, () => compare(false)),
        toggle("方案预览", showChange, () => compare(true))));
    }
    updateStageFoot();
    scene.update(visible, room, preview ? null : furniture, preview && showChange ? preview.poses : null, overhead, viewMode);
    renderWalkHud();
  }
  function render() {
    renderRail();
    renderStage();
    const body = div("content scroll");
    const tabs = div("tabs", ...["标签", "库存", "布局"].map(name => toggle(name, name === tab, () => {
      tab = name;
      if (name !== "布局") preview = null;
      render();
    })));
    $("inspector").replaceChildren(tabs, body);
    if (tab === "布局") renderLayouts(body);
    else if (!furniture) body.append(note("此房间还没有家具，请在 iPhone 上扫描并上传。"));
    else if (tab === "标签") renderLabels(body);
    else renderStock(body);
  }

  function download(id, title, ext) {
    return button(title, event => perform(async () => {
      const blob = await api("media/" + encodeURIComponent(id), undefined, true);
      const link = el("a");
      link.download = `iRoom-${id}.${ext}`;
      link.href = URL.createObjectURL(blob);
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(link.href), 30000);
    }, event.currentTarget), "asset", "download");
  }
  function roomAppearanceDialog() {
    const app = room.appearance || {};
    const floorMat = el("select");
    for (const [val, text] of [["oakFloor", "橡木地板"], ["stoneFloor", "瓷砖 / 石材"]]) {
      const opt = el("option", "", text);
      opt.value = val;
      opt.selected = (app.floor?.material || (/厨|卫|厕|浴/.test(room.name) ? "stoneFloor" : "oakFloor")) === val;
      floorMat.append(opt);
    }
    const colorInput = fallback => {
      const inp = el("input");
      inp.type = "color";
      inp.value = /^#[0-9a-fA-F]{6}$/.test(fallback || "") ? fallback : "#ead7bf";
      return inp;
    };
    const floorTint = colorInput(app.floor?.tint || "#ead7bf");
    const wallTint = colorInput(app.wall?.tint || "#f2ede4");
    const ceilTint = colorInput(app.ceiling?.tint || "#faf9f6");
    const useAi = checkbox(false);
    const aiRow = state.ai ? check(useAi, "授权发送一张关键帧给 AI 识别真实材质与色调") : meta(aiOff);
    const enhanceBtn = button("自动匹配材质、家具模型与光照 AO", event => perform(async () => {
      await save("enhance", { roomId: room.id, consent: state.ai && useAi.checked }, "房间外观已照片级美化");
    }, event.currentTarget), "quiet");
    editor("房间外观与材质", [
      div("stack tight", el("h4", "", "一键美化"), aiRow, enhanceBtn,
        note("自动为未建模家具匹配高清 PBR 模型库、从关键帧采样墙地色调并生成接触阴影 AO。")),
      div("stack tight", el("h4", "", "手动微调"),
        label("地板材质", floorMat),
        div("row", label("地板色调", floorTint), label("墙面色调", wallTint), label("天花色调", ceilTint)))
    ], "保存材质", () => editRoom(r => {
      r.appearance = {
        floor: { material: floorMat.value, tint: floorTint.value },
        wall: { material: "plasterWall", tint: wallTint.value },
        ceiling: { material: "plasterWall", tint: ceilTint.value },
        source: "manual"
      };
    }, "房间材质已保存"));
  }
  function roomSettings() {
    if (isExampleMode()) {
      dialog("示例房间（只读）",
        note(`「${room.name}」属于内置 7 房间典型家庭示例，仅供浏览、寻物和第一人称漫游体验，不会写入你的家庭数据。`),
        button("打开设置管理示例显示", openSettings, "primary"));
      return;
    }
    const name = field(room.name);
    const enhanceBtn = button("照片级美化与材质设置", roomAppearanceDialog, "quiet");
    const assets = div("stack tight", el("h4", "", "原始扫描附件"));
    if (room.usdz) assets.append(download(room.usdz, "房间扫描 · USDZ", "usdz"));
    if (room.structure) assets.append(download(room.structure, "拼合结构 · USDZ", "usdz"));
    if (room.raw) assets.append(download(room.raw, "原始数据 · JSON", "json"));
    if (room.frames) assets.append(download(room.frames, "关键帧清单 · JSON", "json"));
    if (room.floorAO) assets.append(download(room.floorAO, "地面接触阴影 · PNG", "png"));
    assets.append(meta(assets.children.length === 1 ? "暂无附件" : "原始扫描不包含后续布局调整。"));
    const detachBtn = group().length > 1 ? button("移出当前扫描组", () => confirmAction("移出扫描组？",
      `将「${room.name}」移到独立扫描组，便于重新拼合位置。家具和库存不受影响。`, "确认移出",
      () => save("detach", { roomId: room.id }, "已移出扫描组")), "quiet", "link") : null;
    const remove = button("删除房间", () => confirmAction("删除房间？",
      `将删除「${room.name}」及其家具、全部库存和布局记录，无法撤销。`, "确认删除",
      () => save("delete", { roomId: room.id }, "已删除房间"), true), "quiet danger", "trash");
    editor("房间设置", [label("房间名称", name), enhanceBtn, assets, detachBtn, remove].filter(Boolean), "保存名称",
      () => editRoom(r => { r.name = required(name); }, "房间名称已保存"));
  }

  function composeHome() {
    const choices = state.rooms.filter(r => r.group !== room.group);
    if (!choices.length) return;
    const baseGroup = group();
    const other = el("select");
    for (const r of choices) {
      const option = el("option", "", `${r.name} · 扫描组 ${groupNo(r)}`);
      option.value = r.id;
      other.append(option);
    }
    let composeMode = "manual";
    let basePortal = el("select"), otherPortal = el("select");
    const status = div("compose-status ok", "可拖动目标房间调整位置，或点击下方按钮旋转");
    const canvas = el("canvas");
    canvas.id = "compose-canvas";
    canvas.setAttribute("aria-label", "拖动画布中的虚线房间以对齐位置");
    const ctx = canvas.getContext && canvas.getContext("2d");

    const xInput = field("0", "", false);
    const zInput = field("0", "", false);
    const degInput = field("0", "", false);
    [xInput, zInput, degInput].forEach(inp => { inp.type = "number"; inp.step = "any"; });

    const modeManualBtn = toggle("自由摆放", true, () => setComposeMode("manual"));
    const modePortalBtn = toggle("门洞对齐", false, () => setComposeMode("portal"));
    const manualBox = div("stack tight", canvas,
      div("row",
        button("左转 90°", () => rotateAroundCenter(-Math.PI / 2), "", "rotate"),
        button("右转 90°", () => rotateAroundCenter(Math.PI / 2), "", "rotate"),
        button("自动靠边", placeBeside, "")),
      div("row", label("X 偏移 / m", xInput), label("Z 偏移 / m", zInput), label("旋转 / °", degInput)),
      status);
    const portalBox = div("stack tight",
      note("从当前房间与待拼合房间各选一个门或开口，服务端将自动让两扇门面对面贴合并对齐地面高度。"),
      label(`「${room.name}」的门 / 开口`, basePortal),
      label("待拼合房间的门 / 开口", otherPortal));

    let dx = 0, dz = 0, yaw = 0, scaleInfo = { scale: 40, midX: 0, midZ: 0 }, dragInfo = null;
    const rotatePt = (p, angle) => {
      const c = Math.cos(angle), s = Math.sin(angle);
      return { x: p.x * c + p.z * s, z: -p.x * s + p.z * c };
    };
    const transformPt = p => {
      const r = rotatePt(p, yaw);
      return { x: r.x + dx, z: r.z + dz };
    };
    const targetRooms = () => {
      const target = byId(choices, other.value);
      return choices.filter(r => r.group === target.group);
    };
    function syncInputs() {
      xInput.value = String(number(dx));
      zInput.value = String(number(dz));
      degInput.value = String(number(yaw * 180 / Math.PI));
    }
    function rotateAroundCenter(delta) {
      const target = byId(choices, other.value);
      const center = roomCenter(target.polygon);
      const curCenter = transformPt(center);
      yaw += delta;
      const rot = rotatePt(center, yaw);
      dx = curCenter.x - rot.x;
      dz = curCenter.z - rot.z;
      syncInputs();
      drawPreview();
    }
    function placeBeside() {
      const fixedMaxX = Math.max(...baseGroup.flatMap(r => r.polygon.map(p => p.x)));
      const fixedMidZ = baseGroup.flatMap(r => r.polygon.map(p => p.z)).reduce((s, v, _, a) => s + v / a.length, 0);
      const moving = targetRooms();
      const rotPts = moving.flatMap(r => r.polygon.map(p => rotatePt(p, yaw)));
      const movMinX = Math.min(...rotPts.map(p => p.x));
      const movMidZ = rotPts.reduce((s, p) => s + p.z, 0) / rotPts.length;
      dx = fixedMaxX - movMinX + 0.02;
      dz = fixedMidZ - movMidZ;
      syncInputs();
      drawPreview();
    }
    function checkOverlap() {
      const movingPolys = targetRooms().map(r => r.polygon.map(transformPt));
      const fixedPolys = baseGroup.map(r => r.polygon);
      return movingPolys.some(mp => fixedPolys.some(fp => polygonsOverlap(mp, fp)));
    }
    function drawPreview() {
      if (!ctx) return;
      const w = canvas.clientWidth || 400, h = canvas.clientHeight || 240;
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
        canvas.width = Math.round(w * ratio);
        canvas.height = Math.round(h * ratio);
      }
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const moving = targetRooms();
      const fixedPolys = baseGroup.map(r => ({ room: r, pts: r.polygon }));
      const movingPolys = moving.map(r => ({ room: r, pts: r.polygon.map(transformPt) }));
      const allPts = [...fixedPolys, ...movingPolys].flatMap(item => item.pts);
      const x0 = Math.min(...allPts.map(p => p.x)), x1 = Math.max(...allPts.map(p => p.x));
      const z0 = Math.min(...allPts.map(p => p.z)), z1 = Math.max(...allPts.map(p => p.z));
      const pad = 26;
      const scale = Math.min((w - pad * 2) / Math.max(1, x1 - x0), (h - pad * 2) / Math.max(1, z1 - z0));
      const midX = (x0 + x1) / 2, midZ = (z0 + z1) / 2;
      scaleInfo = { scale, midX, midZ };
      const toPx = p => [w / 2 + (p.x - midX) * scale, h / 2 + (p.z - midZ) * scale];
      const overlap = checkOverlap();
      status.className = "compose-status " + (overlap ? "bad" : "ok");
      status.textContent = overlap ? "检测到房间重叠，请继续拖动或旋转分开" : "位置有效，可确认拼合为同一家庭";

      const drawPoly = (pts, fill, stroke, dash, labelText) => {
        const sp = pts.map(toPx);
        ctx.save();
        if (dash) ctx.setLineDash(dash);
        ctx.beginPath();
        ctx.moveTo(sp[0][0], sp[0][1]);
        sp.slice(1).forEach(pt => ctx.lineTo(pt[0], pt[1]));
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.restore();
        const c = toPx(roomCenter(pts));
        ctx.fillStyle = stroke;
        ctx.font = "600 12px system-ui, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(labelText, c[0], c[1]);
      };
      for (const { room: r, pts } of fixedPolys) drawPoly(pts, "#e5efe9", "#20594c", null, r.name);
      for (const { room: r, pts } of movingPolys) {
        drawPoly(pts, overlap ? "#f9dfd8cc" : "#fbead8cc", overlap ? "#a5372d" : "#a74f26", [6, 4], r.name);
      }
    }
    function fillPortals(selectEl, targetRoom) {
      selectEl.replaceChildren();
      const doors = targetRoom.surfaces.filter(s => s.kind === "door" || s.kind === "opening");
      if (!doors.length) {
        const opt = el("option", "", "无门或开口");
        opt.value = "";
        selectEl.append(opt);
        return;
      }
      doors.forEach((s, i) => {
        const opt = el("option", "", `${s.kind === "door" ? "门" : "开口"} ${i + 1} · 宽 ${number(s.size.width)}m`);
        opt.value = s.id;
        selectEl.append(opt);
      });
    }
    function setComposeMode(mode) {
      composeMode = mode;
      modeManualBtn.setAttribute("aria-pressed", String(mode === "manual"));
      modePortalBtn.setAttribute("aria-pressed", String(mode === "portal"));
      manualBox.hidden = mode !== "manual";
      portalBox.hidden = mode !== "portal";
      if (mode === "manual") drawPreview();
    }
    other.onchange = () => {
      yaw = 0;
      fillPortals(otherPortal, byId(choices, other.value));
      placeBeside();
    };
    [xInput, zInput, degInput].forEach(inp => {
      inp.oninput = () => {
        dx = Number(xInput.value) || 0;
        dz = Number(zInput.value) || 0;
        yaw = (Number(degInput.value) || 0) * Math.PI / 180;
        drawPreview();
      };
    });
    canvas.addEventListener("pointerdown", event => {
      if (event.button !== 0) return;
      canvas.setPointerCapture(event.pointerId);
      dragInfo = { id: event.pointerId, sx: event.clientX, sy: event.clientY, dx, dz };
    });
    canvas.addEventListener("pointermove", event => {
      if (!dragInfo || event.pointerId !== dragInfo.id) return;
      dx = dragInfo.dx + (event.clientX - dragInfo.sx) / scaleInfo.scale;
      dz = dragInfo.dz + (event.clientY - dragInfo.sy) / scaleInfo.scale;
      syncInputs();
      drawPreview();
    });
    canvas.addEventListener("pointerup", event => {
      if (dragInfo && event.pointerId === dragInfo.id) dragInfo = null;
    });
    fillPortals(basePortal, room);
    other.onchange();
    setComposeMode("manual");
    editor("拼合完整家庭", [
      el("p", "", `将其他扫描组并入「${room.name}」所在坐标系，组成可第一人称连续漫游的完整家庭。无需配置外部 AI。`),
      label("待拼合房间", other),
      div("segment", modeManualBtn, modePortalBtn),
      manualBox,
      portalBox
    ], "确认拼合", () => {
      if (composeMode === "portal") {
        if (!basePortal.value || !otherPortal.value) throw Error("两个房间都需要至少一个门或开口，或改用「自由摆放」。");
        return save("compose", { baseId: room.id, otherId: other.value, basePortalId: basePortal.value, otherPortalId: otherPortal.value }, "房间已按门洞拼合");
      }
      if (checkOverlap()) throw Error("检测到房间重叠，请先拖动或旋转分开后再拼合。");
      return save("compose", { baseId: room.id, otherId: other.value, offset: { x: dx, z: dz, yaw } }, "房间已拼合为同一家庭");
    });
    requestAnimationFrame(drawPreview);
  }

  function permission(description, mandatory = true) {
    const consent = checkbox();
    consent.disabled = !state.ai;
    consent.required = mandatory;
    consent.autocomplete = "off";
    const view = state.ai ? div("stack tight notice",
      el("strong", "", "外部 AI · " + (state.provider || "服务端配置的模型")), el("span", "", description),
      check(consent, mandatory ? "同意本次发送" : "同意本次发送，并使用 AI 排序")) : note(aiOff);
    return {
      view,
      reset: () => { consent.checked = false; },
      allowed: () => {
        if (state.ai && consent.checked) {
          consent.checked = false;
          return true;
        }
        if (mandatory) throw Error("需要手动授权本次发送。");
        return false;
      }
    };
  }
  function stitch() {
    if (!state.ai) return;
    const other = el("select");
    const choices = state.rooms.filter(r => r.group !== room.group);
    for (const r of choices) {
      const option = el("option", "", `${r.name} · 扫描组 ${groupNo(r)}`);
      option.value = r.id;
      other.append(option);
    }
    if (!choices.length) return;
    const consent = permission("只发送连接口候选摘要（类型、尺寸、对齐角度误差）供模型核对，不发送照片或库存。");
    const impact = note("");
    other.onchange = () => {
      consent.reset();
      const target = byId(choices, other.value);
      const names = choices.filter(r => r.group === target.group).map(r => r.name);
      impact.textContent = `通过校验后会直接移动整个扫描组（${names.join("、")}）并归档该组原方案。此操作无法在网页中拆分。`;
    };
    other.onchange();
    editor("拼接扫描组", [el("p", "", `保持「${room.name}」所在组不动。请选择与它有共用门洞或开口的房间。`),
      label("相邻房间", other), impact, consent.view], "授权并拼接", () =>
      save("stitch", { baseId: room.id, otherId: other.value, consent: consent.allowed() }, "扫描组已拼接"));
  }

  function labelInputs(row, isFurniture, requiredName = true) {
    const name = field(row.name, "填写名称", requiredName);
    const aliases = field(row.aliases.join("，"), "多个别名用逗号分隔", false);
    aliases.maxLength = 10000;
    const inputs = [label("名称", name), label("别名", aliases)];
    const attributes = field(row.attributes?.join("，"), "材质、颜色等，用逗号分隔", false);
    attributes.maxLength = 10000;
    if (isFurniture) inputs.push(label("属性", attributes));
    const list = (node, original) => node.value === original.join("，") ? original.slice() : terms(node.value);
    function read() {
      const result = { name: required(name), aliases: list(aliases, row.aliases) };
      if (isFurniture) result.attributes = list(attributes, row.attributes);
      return result;
    }
    return { inputs, read };
  }
  function editLabels() {
    if (isExampleMode()) { toast("示例家庭仅供预览与漫游，无法修改"); return; }
    const fields = labelInputs(furniture, true);
    const movable = checkbox(furniture.movable);
    editor("审核家具标签", [...fields.inputs, check(movable, "允许在布局方案中移动这件家具")], "保存标签",
      () => editRoom((_, f) => Object.assign(f, fields.read(), { movable: movable.checked }), "家具标签已更新"));
  }
  function aiButton(title, container) {
    const node = button(title, () => photoReview(container), "quiet");
    node.disabled = !state.ai;
    if (!state.ai) node.title = aiOff;
    return node;
  }
  function editFurnitureModel() {
    if (isExampleMode()) { toast("示例家庭仅供预览与漫游，无法修改"); return; }
    const f = furniture;
    const select = el("select");
    const none = el("option", "", "自动 / 程序化示意");
    none.value = "";
    select.append(none);
    for (const [id, title] of assetLabels.entries()) {
      const opt = el("option", "", `${title} (${id})`);
      opt.value = id;
      opt.selected = f.asset === id;
      select.append(opt);
    }
    const yawSelect = el("select");
    const currentDeg = Math.round(((f.assetYaw || 0) * 180 / Math.PI) % 360 + 360) % 360;
    for (const deg of [0, 90, 180, 270]) {
      const opt = el("option", "", `${deg}°`);
      opt.value = String(deg);
      opt.selected = Math.abs(currentDeg - deg) < 45 || (deg === 0 && currentDeg >= 315);
      yawSelect.append(opt);
    }
    editor("更换家具外观模型", [
      label("模型库资产（GLB / USDZ 同步）", select),
      label("模型朝向微调", yawSelect),
      note("切换后在漫游模式中会按扫描包围盒尺寸自动缩放贴合。")
    ], "保存外观", () => editRoom((_, item) => {
      if (select.value) {
        item.asset = select.value;
        item.assetYaw = Number(yawSelect.value) * Math.PI / 180;
      } else {
        delete item.asset;
        delete item.assetYaw;
      }
    }, "家具外观已更新"));
  }
  function generate3DDialog() {
    const f = furniture;
    if (!state.gen3d || !f.photo) return;
    const consent = permission("授权将此家具参考照片发送到已配置的 3D 生成服务（" + (state.gen3dProvider || "TRELLIS/Hunyuan3D") + "）生成 PBR 模型（GLB）。");
    editor("图生 3D（PBR 模型）", [
      note("将根据当前家具参考照片生成完整闭环的 3D 网格与 PBR 材质，适合靠墙或难以绕拍的大件家具。"),
      consent.view
    ], "授权并生成", () => save("generate3d", {
      roomId: room.id, furnitureId: f.id, photo: f.photo, consent: consent.allowed()
    }, "3D PBR 模型已生成"));
  }
  function renderLabels(body) {
    const f = furniture;
    const size = [f.size.width, f.size.depth, f.size.height].map(number).join(" × ");
    const sourceBadge = f.model ? "实拍 USDZ" : f.generatedModel ? "AI 3D 模型"
      : f.sampleAsset ? "内置示例模型" : f.asset ? "模型库 PBR" : "程序化示意";
    body.append(div("block stack",
      div("spread", el("h2", "grow", f.name), tool("审核家具标签", "edit", editLabels)),
      div("row wrap", badge(f.movable ? "可移动" : "固定", f.movable ? "" : "neutral"),
        badge(categories.get(f.category) || f.category, "neutral"),
        badge(sourceBadge, f.model || f.generatedModel || f.asset || f.sampleAsset ? "" : "neutral")),
      meta(`宽 × 深 × 高 · ${size} m`),
      div("stack tight", el("h4", "", "别名"), el("p", "", f.aliases.join("、") || "未设置")),
      div("stack tight", el("h4", "", "属性"), el("p", "", f.attributes.join("、") || "未设置")),
      button("审核标签", editLabels, "primary", "edit")));
    const gen3dBtn = !isExampleMode() ? button("图生 3D（PBR）", generate3DDialog, "quiet") : null;
    if (gen3dBtn && (!state.gen3d || !f.photo)) {
      gen3dBtn.disabled = true;
      gen3dBtn.title = !state.gen3d ? "未配置 IROOM_3D_BASE 服务" : "请先拍摄或增强提取家具照片";
    }
    const media = div("block stack", el("h3", "", "外观与重建"),
      f.generatedModel ? download(f.generatedModel, "AI 生成 PBR 模型 · GLB", "glb") : null,
      f.model ? download(f.model, "实拍重建模型 · USDZ", "usdz") : null,
      f.sampleAsset ? note("漫游中展示内置家具模型。")
        : f.asset ? note(`漫游中展示模型库资产：${assetLabels.get(f.asset) || f.asset}。`)
        : (!f.model && !f.generatedModel ? note("暂无高清模型。可在房间设置一键美化匹配模型库，或使用 iPhone 绕拍重建。") : null),
      !isExampleMode() ? button("更换模型库外观", editFurnitureModel, "quiet") : null,
      gen3dBtn,
      f.photo ? download(f.photo, "家具照片 · JPEG", "jpg") : null,
      aiButton("单张照片识别标签"),
      meta(state.ai ? "识别前需单次授权，候选标签需人工确认。" : aiOff));
    body.append(media, div("block stack", button(`${f.containers.length} 个容器 · ${itemCount(f)} 件物品`, () => {
      tab = "库存";
      render();
    }, "wide", "box")));
  }

  function editContainer(container) {
    if (isExampleMode()) { toast("示例家庭仅供预览与漫游，无法修改"); return; }
    const name = field(container?.name, "例如：第二层抽屉");
    editor(container ? "编辑容器" : "新增容器", [label("容器名称", name)], "保存", () =>
      editRoom((_, f) => {
        if (container) byId(f.containers, container.id).name = required(name);
        else f.containers.push({ id: newId(), name: required(name), items: [] });
      }, "容器已保存"));
  }
  function deleteContainer(container) {
    if (isExampleMode()) { toast("示例家庭仅供预览与漫游，无法修改"); return; }
    confirmAction("删除容器？", `将删除「${container.name}」及其中 ${container.items.length} 件物品，无法撤销。`, "确认删除",
      () => editRoom((_, f) => {
        f.containers = f.containers.filter(c => c.id !== container.id);
      }, "容器已删除"), true);
  }
  function editItem(container, item) {
    if (isExampleMode()) { toast("示例家庭仅供预览与漫游，无法修改"); return; }
    const fields = labelInputs(item || { name: "", aliases: [] }, false);
    const destination = el("select");
    for (const c of furniture.containers) {
      const option = el("option", "", c.name);
      option.value = c.id;
      option.selected = c === container;
      destination.append(option);
    }
    editor(item ? "编辑物品" : "新增物品", [label("放入容器", destination), ...fields.inputs],
      "保存物品", () => editRoom((_, f) => {
        const from = byId(f.containers, container.id);
        const to = byId(f.containers, destination.value);
        const values = fields.read();
        if (item && from === to) Object.assign(byId(from.items, item.id), values);
        else {
          if (item) from.items = from.items.filter(i => i.id !== item.id);
          to.items.push({ ...(item || { id: newId() }), ...values });
        }
      }, "物品已保存"));
  }
  function deleteItem(container, item) {
    if (isExampleMode()) { toast("示例家庭仅供预览与漫游，无法修改"); return; }
    confirmAction("删除物品？", `将从「${container.name}」删除「${item.name}」，无法撤销。`, "确认删除",
      () => editRoom((_, f) => {
        const c = byId(f.containers, container.id);
        c.items = c.items.filter(i => i.id !== item.id);
      }, "物品已删除"), true);
  }
  function renderStock(body) {
    body.append(div("block stack", el("h3", "", furniture.name),
      meta(`${furniture.containers.length} 个容器 · ${itemCount(furniture)} 件物品`),
      button("新增容器", () => editContainer(), "primary", "plus")));
    if (!furniture.containers.length) body.append(div("block", note("先添加抽屉、隔层等容器，再录入其中的物品。")));
    let found;
    for (const c of furniture.containers) {
      const card = div("card stack tight",
        div("spread", el("h4", "grow", `${c.name} · ${c.items.length}`),
          tool("编辑容器", "edit", () => editContainer(c)),
          tool("删除容器", "trash", () => deleteContainer(c), "danger")));
      for (const item of c.items) {
        const info = div("stack tight grow", el("strong", "", item.name));
        if (item.aliases.length) info.append(meta(item.aliases.join("、")));
        if (item.confirmedAt) info.append(meta("确认于 " + new Date(item.confirmedAt).toLocaleDateString("zh-CN")));
        if (item.confidence != null) info.append(meta(`识别置信度 ${Math.round(item.confidence * 100)}%`));
        if (item.photo) info.append(download(item.photo, "物品照片", "jpg"));
        const row = div("row item", info, tool("编辑物品", "edit", () => editItem(c, item)),
          tool("删除物品", "trash", () => deleteItem(c, item), "danger"));
        if (item.id === hitId) {
          row.classList.add("found");
          found = row;
        }
        card.append(row);
      }
      card.append(div("spread wrap", button("新增物品", () => editItem(c), "quiet", "plus"), aiButton("照片识别", c)));
      body.append(div("block", card));
    }
    if (found) body.scrollTop = found.getBoundingClientRect().top - body.getBoundingClientRect().top - 80;
  }

  function clearPhoto() {
    if (photoURL) URL.revokeObjectURL(photoURL);
    photoURL = null;
  }
  function photoReview(container) {
    if (!state.ai) return;
    const existing = !container && furniture.photo;
    const file = el("input");
    file.type = "file";
    file.accept = "image/jpeg";
    file.required = !existing;
    const image = el("img", "thumb");
    image.hidden = true;
    image.alt = "待识别的照片";
    const consent = permission("仅发送下方这一张完整照片用于识别，可能包含隐私信息。新照片会先上传并存储在本地服务；取消录入不会删除已上传附件。");
    function showPhoto(blob) {
      clearPhoto();
      photoURL = URL.createObjectURL(blob);
      image.src = photoURL;
      image.hidden = false;
    }
    const load = async () => {
      consent.reset();
      image.hidden = true;
      if (file.files.length) showPhoto(file.files[0]);
      else if (existing) showPhoto(await api("media/" + encodeURIComponent(existing), undefined, true));
    };
    file.onchange = () => perform(load);
    editor(container ? `识别物品 · ${container.name}` : "识别家具标签",
      [label(existing ? "更换照片（可选，JPEG ≤ 10 MB）" : "选择一张 JPEG 照片（≤ 10 MB）", file), image, consent.view],
      "发送并识别", async () => {
        const allowed = consent.allowed();
        const chosen = file.files[0];
        if (chosen && (chosen.type !== "image/jpeg" || chosen.size > 10 * 1024 * 1024)) throw Error("请选择 10 MB 以内的 JPEG 照片。");
        if (image.hidden || (!chosen && !existing)) throw Error("请先选择照片。");
        const photo = chosen ? (await api("media?ext=jpg", chosen)).id : existing;
        const { candidates } = await api("recognize", { photo, kind: container ? "items" : "furniture", consent: allowed });
        reviewCandidates(container, photo, candidates);
      });
    if (existing) perform(load);
  }
  function reviewCandidates(container, photo, candidates) {
    if (!candidates.length) {
      dialog("没有识别结果", note("请尝试其他角度的清晰照片，或手工填写标签。"));
      return;
    }
    const rows = candidates.map(row => {
      const selected = checkbox();
      const fields = labelInputs(row, !container, false);
      const card = div("card stack", check(selected, `录入此候选 · 置信度 ${Math.round(row.confidence * 100)}%`), ...fields.inputs);
      return { card, selected, read: fields.read, confidence: row.confidence };
    });
    editor("审核识别结果", [note(container ? "勾选要新增的物品，可修改名称和别名。所选物品将关联本次照片。" :
      "请核对后勾选。保存会替换家具的名称、别名、属性和照片，不改变实拍模型。"), ...rows.map(row => row.card)],
    "确认录入", () => editRoom((_, f) => {
      const chosen = rows.filter(row => row.selected.checked);
      if (!chosen.length) throw Error("请勾选要录入的候选。");
      if (!container) {
        if (chosen.length !== 1) throw Error("只能选择一个家具候选。");
        Object.assign(f, chosen[0].read(), { photo });
      } else {
        const c = byId(f.containers, container.id);
        for (const row of chosen) c.items.push({ id: newId(), ...row.read(), photo, confidence: row.confidence });
      }
    }, "已录入所选候选"));
  }

  function suggest() {
    if (isExampleMode()) { toast("示例家庭仅供预览与漫游，无法修改"); return; }
    const goal = field("腾出活动空间", "例如：书桌靠窗");
    const consent = permission("仅有多个候选时，发送目标、方案标题和移动家具的类别、位置与朝向给模型排序。不发送照片或库存。", false);
    goal.oninput = consent.reset;
    editor("生成布局建议", [label("希望怎样调整？", goal),
      meta("默认使用本地规则，生成 1–3 个候选方案。保存后可比较，不会直接调整当前布局。"), consent.view],
    "生成建议", () => save("suggest", { roomId: room.id, goal: required(goal), consent: consent.allowed() }, "已生成建议，请比较后再应用"));
  }
  function manualLayout() {
    if (isExampleMode()) { toast("示例家庭仅供预览与漫游，无法修改"); return; }
    const target = el("select");
    const title = field("手调布局");
    for (const f of room.furniture.filter(f => f.movable)) {
      const option = el("option", "", f.name);
      option.value = f.id;
      option.selected = f === furniture;
      target.append(option);
    }
    const [x, z, yaw] = ["0", "0", "0"].map(value => {
      const input = field(value);
      input.type = "number";
      input.step = "any";
      return input;
    });
    editor("手调方案", [label("方案名称", title), label("可移动家具", target),
      note("以当前布局为起点。俯视图中向右为 +X，向下为 +Z，逆时针为正角度。保存时会校验边界、碰撞和通行条件。"),
      div("row", label("X 偏移 / m", x), label("Z 偏移 / m", z), label("旋转 / °", yaw))], "保存方案", () => {
      if (![x, z, yaw].some(node => Number(node.value))) throw Error("请先输入偏移或旋转角度。");
      const pose = { ...byId(room.furniture, target.value).pose };
      pose.x += Number(x.value);
      pose.z += Number(z.value);
      pose.yaw += Number(yaw.value) * Math.PI / 180;
      return save("layout", { roomId: room.id, title: required(title), poses: { [target.value]: pose } }, "已保存手调方案");
    });
  }
  function previewLayout(plan) {
    preview = plan;
    showChange = true;
    scene.fit();
    render();
    $("stage").scrollIntoView({ block: "nearest" });
  }
  function layoutCard(plan) {
    const card = div("card stack" + (preview === plan ? " active" : ""), el("h4", "", plan.title));
    if (plan.archived || plan.applied) {
      card.append(meta(`${plan.applied ? "曾应用" : "已归档"} · ${Object.keys(plan.poses).length} 件家具`));
      return card;
    }
    for (const [id, pose] of Object.entries(plan.poses)) {
      const f = byId(room.furniture, id);
      if (!f) continue;
      const d = Math.hypot(pose.x - f.pose.x, pose.z - f.pose.z);
      const turn = pose.yaw - f.pose.yaw;
      const degrees = Math.atan2(Math.sin(turn), Math.cos(turn)) * 180 / Math.PI;
      card.append(meta(`${f.name} · 移动 ${number(d)} m · 旋转 ${number(degrees)}°`));
    }
    const archive = () => confirmAction("归档方案？", `「${plan.title}」归档后将仅保留历史记录，不能再次应用。`,
      "确认归档", () => save("archive", { layoutId: plan.id }, "方案已归档"));
    const apply = () => confirmAction("应用新布局？",
      `将「${plan.title}」设为「${room.name}」的当前布局。此房间原方案将归档，并另存应用前的布局。`,
      "确认应用", () => save("apply", { layoutId: plan.id }, "已应用布局"));
    card.append(div("spread wrap", button("归档", archive, "quiet"),
      preview === plan ? button("退出比较", () => previewLayout(null)) : button("比较", () => previewLayout(plan)),
      preview === plan ? button("应用", apply, "primary") : null));
    return card;
  }
  function renderLayouts(body) {
    const plans = state.layouts.filter(p => p.roomId === room.id);
    const ready = plans.filter(p => !p.archived && !p.applied);
    const history = plans.filter(p => p.archived || p.applied);
    const options = div("block stack", el("h3", "", `调整布局 · ${room.name}`));
    if (room.furniture.some(f => f.movable)) {
      options.append(div("row", button("生成建议", suggest, "primary grow"), button("手调方案", manualLayout)),
        meta("只调整可移动家具，容器和物品随家具移动。"));
    } else options.append(note("没有可移动家具。可在「标签」中审核家具的可移动状态。"));
    const list = div("block stack", el("h4", "", `待选方案 · ${ready.length}`));
    if (!ready.length) list.append(meta("暂无方案。生成建议或保存手调方案后可在这里比较。"));
    if (preview) list.append(layoutCard(preview));
    for (const plan of ready) if (preview !== plan) list.append(layoutCard(plan));
    body.append(options, list);
    if (history.length) {
      const details = el("details", "block", el("summary", "", `历史记录 · ${history.length}`),
        div("stack tight pad", ...history.map(layoutCard)));
      body.append(details);
    }
  }
})();
