// Minimal DOM surface for events and assertions; no browser or network APIs are loaded.
const window = { devicePixelRatio: 2 };
const ids = new Map(), calls = [], labels = [];
const document = {
  getElementById(id) {
    if (!ids.has(id)) ids.set(id, new Element(id));
    return ids.get(id);
  },
  createElement: tag => new Element(tag),
  createElementNS: (_, tag) => new Element(tag)
};
const context = new Proxy({
  measureText: t => ({ width: t.length * 12 }),
  fillText: t => labels.push(t),
  clearRect: () => { labels.length = 0; },
  moveTo: (x, y) => { if (!Number.isFinite(x + y)) throw Error("Invalid projection"); }
}, { get: (obj, key) => obj[key] || (() => {}) });
class Element {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.clientWidth = 640;
    this.clientHeight = 480;
    this.classList = { add: name => { this.className += " " + name; } };
    this.value = "";
  }
  get childNodes() { return this.children; }
  get textContent() { return this.children.map(n => n instanceof Element ? n.textContent : n).join(""); }
  set textContent(text) { this.replaceChildren(text); }
  append(...nodes) {
    for (const n of nodes) {
      if (this.tag === "select" && (!this.value || n.selected)) this.value = n.value;
      this.children.push(n);
    }
  }
  prepend(n) { this.children.unshift(n); }
  replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
  querySelectorAll() { return []; }
  getBoundingClientRect() { return { top: 0, left: 0 }; }
  addEventListener(type, run) { this["on" + type] = run; }
  setAttribute(name, value) { this[name] = value; }
  getContext() { return context; }
  setPointerCapture() {}
  showModal() { this.open = true; }
  close() { this.open = false; }
  scrollIntoView() {}
  click() { document.download = this.download; }
  remove() {}
}
document.body = new Element("body");
class ResizeObserver { observe() {} }
class Blob { constructor() { this.type = "image/jpeg"; this.size = 1024; } }
const URL = { createObjectURL: () => "blob:test", revokeObjectURL() {} };
const crypto = { getRandomValues: bytes => bytes.map(() => Math.random() * 256) };
function requestAnimationFrame(fn) { Promise.resolve().then(fn); return 1; }
function setTimeout() {}
function clearTimeout() {}
function rpc(query) { return JSON.parse(exchange(JSON.stringify(query))); }
async function fetch(url, options) {
  calls.push([url, typeof options.body === "string" && JSON.parse(options.body)]);
  const { status, data } = rpc([url, options]);
  return { status, ok: status === 200, json: async () => data, blob: async () => new Blob() };
}
