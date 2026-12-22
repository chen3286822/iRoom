let outcome = "incomplete";
const get = id => document.getElementById(id);
const modal = get("modal"), pane = get("inspector");
function assert(test, msg) {
  if (!test) throw Error([msg, modal.textContent, pane.textContent, get("toast").textContent].join("\n"));
}
function all(root, tag) {
  return root.children.filter(n => n instanceof Element).flatMap(n => [
    ...(n.tag === tag ? [n] : []), ...all(n, tag)
  ]);
}
function control(root, name) {
  const b = all(root, "button").find(n => n.title === name || n.textContent === name);
  assert(b, "Missing control " + name);
  return b;
}
function click(root, name) {
  const b = control(root, name);
  assert(!b.disabled, name + " disabled");
  b.onclick({ currentTarget: b });
}
async function wait() {
  for (let i = 0; i < 18; i++) await Promise.resolve();
  assert(!modal.inert, "Request incomplete");
}
async function submit(root = modal) {
  const form = root === modal ? all(root, "form")[0] : root;
  form.onsubmit({ preventDefault() {} });
  await wait();
}
const input = i => all(modal, "input")[i];

async function test() {
  const rect = footprint({ x: 3, z: 2, yaw: Math.PI / 2 }, { width: 2, depth: 1 });
  assert(rect[0].x === 2.5 && rect[0].z === 3, "Yaw convention");
  assert(contains(rect.map(p => [p.x, p.z]), 3, 2), "Hit testing");
  get("code").value = "bad";
  await submit(get("pair"));
  assert(get("pair-error").textContent && get("desk").hidden, "Pairing error");
  get("code").value = "testOnly";
  await submit(get("pair"));
  assert(!get("desk").hidden && get("ai").textContent.includes("示例预览"), "Initial example home shown when empty");
  rpc("seed");
  get("refresh").onclick();
  await wait();
  assert(!get("ai").textContent.includes("示例预览"), "Example auto-hidden once own home exists");
  assert(labels.includes("书桌") && !labels.includes("卧室"), "Separate groups");
  click(get("view-options"), "俯视");
  await wait();
  const pointer = { clientX: 320, clientY: 315, pointerId: 1, button: 0 };
  get("scene").onpointerdown(pointer);
  get("scene").onpointerup(pointer);
  assert(pane.textContent.includes("椅子"), "Canvas selection");
  get("query").value = "护照在哪";
  await submit(get("search"));
  all(modal, "button").find(b => b.textContent.includes("书房 / 收纳柜 / 第二层抽屉 / 护照")).onclick();
  assert(pane.textContent.includes("护照"), "Search and locate");
  click(pane, "编辑物品");
  input(0).value = "旅行护照";
  input(1).value = "证件，证件, Passport；证书";
  await submit();
  assert(pane.textContent.includes("证件、Passport、证书"), "Alias handling");
  click(pane, "新增容器");
  input(0).value = "底层";
  await submit();
  click(pane, "编辑容器");
  input(0).value = "顶层";
  await submit();
  click(pane, "新增物品");
  input(0).value = "钥匙";
  await submit();
  assert(pane.textContent.includes("钥匙") && pane.textContent.includes("顶层"), "Stock");
  click(pane, "删除物品");
  await submit();
  click(pane, "删除容器");
  await submit();
  assert(!pane.textContent.includes("顶层") && pane.textContent.includes("底层"), "Delete");
  click(pane, "照片识别");
  input(0).files = [new Blob()];
  input(0).onchange();
  await wait();
  const beforePhoto = calls.length;
  await submit();
  assert(calls.length === beforePhoto, "No photo upload without consent");
  input(1).checked = true;
  await submit();
  assert(calls.at(-1)[0] === "/api/recognize" && calls.at(-1)[1].consent, "Single photo consent");
  await submit();
  assert(calls.at(-1)[0] === "/api/recognize", "No automatic acceptance of candidates");
  input(0).checked = true;
  input(1).value = "阅读灯";
  await submit();
  assert(pane.textContent.includes("阅读灯"), "Review candidates");
  click(pane, "物品照片");
  await wait();
  assert(document.download.endsWith(".jpg"), "Authenticated download");
  click(pane, "标签");
  click(pane, "审核标签");
  input(0).value = "<我的柜子>";
  input(2).value = "原木、白色";
  await submit();
  assert(pane.textContent.includes("<我的柜子>"), "Furniture edit");
  click(pane, "审核标签");
  rpc("concurrent");
  await submit();
  assert(modal.textContent.includes("空间数据已更新"), "Revision conflict");
  await submit();
  click(pane, "布局");
  click(pane, "手调方案");
  input(1).value = "0.25";
  await submit();
  assert(pane.textContent.includes("移动 0.25 m"), "Manual layout");
  click(pane, "生成建议");
  input(0).value = "书桌靠窗";
  await submit();
  assert(calls.at(-1)[1].consent === false, "Local-only by default");
  click(get("compare"), "当前布局");
  click(get("compare"), "方案预览");
  click(pane, "归档");
  await submit();
  click(pane, "生成建议");
  input(0).value = "书桌靠窗";
  input(1).checked = true;
  await submit();
  assert(calls.at(-1)[1].consent === true, "Optional ranking");
  click(pane, "应用");
  await submit();
  assert(pane.textContent.includes("应用前的布局"), "Apply");
  click(get("stage-head"), "拼接");
  const before = calls.length;
  await submit();
  assert(calls.length === before, "Stitch rejected without consent");
  input(0).checked = true;
  await submit();
  assert(labels.includes("卧室"), "Combined group view");
  rpc("aiOff");
  get("refresh").onclick();
  await wait();
  click(pane, "标签");
  assert(control(pane, "单张照片识别标签").disabled, "Disabled AI");
  get("logout").onclick();
  assert(get("desk").hidden && !pane.textContent, "Disconnect");
}
test().then(() => { outcome = "ok"; }, e => { outcome = `${e}\n${e.stack}`; });
