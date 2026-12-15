/* lang.js — 中英文切换运行库（hub 与各章共享拷贝件：各处内容必须字节一致）。
 * 规范见仓库根 ENGLISH_VERSION.md §1、§3.3。
 *
 * 语言在脚本加载时同步解析：
 *   嵌入 hub：URL ?lang= → localStorage["hub.lang.v1"] → zh；不提供切换，跟随 hub。
 *   独立启动：URL ?lang= → localStorage["lang.{toolkit}.v1"] → 健康检查的 default_lang → zh。
 *   hub 页面（未配置 toolkit）：URL ?lang= → localStorage["hub.lang.v1"] → hub-info 的 default_lang → zh。
 * URL 指定或异步取到的默认语言只在页面自己持有语言时记住；嵌入态从不写 hub 的键。
 *
 * 用法：先加载词典（lang/*.js 挂到 window.UI_TEXT），再加载本文件：
 *   <script src="lang.js" data-toolkit="hallucination" data-health="api/health"></script>
 * hub 页面不配 toolkit，用 data-hub-info="/api/hub-info"。本文件加载即渲染 data-text 静态文案。 */
"use strict";

var Lang = (function () {
  const ALLOWED = ["zh", "en"];
  const HUB_LANG_KEY = "hub.lang.v1";
  const HUB_COMMON_KEY = "hub.common.v1";
  const HEADER = "X-TrustLLM-Lang";
  const STYLE = [
    ".lang-toggle{display:inline-flex;align-items:center;gap:8px;border:1px solid #b3b2a6;background:transparent;",
    "border-radius:10px;padding:5px 12px;font-size:12px;line-height:1.2;transition:background .18s ease,border-color .18s ease}",
    ".lang-toggle:hover{background:rgba(51,54,48,.06);border-color:#333630}",
    ".lang-opt{appearance:none;-webkit-appearance:none;border:0;background:none;margin:0;padding:0 0 1px;font:inherit;",
    "color:var(--ink-soft,#5b635f);cursor:pointer}",
    ".lang-opt:hover{color:var(--accent-ink,#245b43)}",
    ".lang-opt.on{color:var(--ink,#17211f);font-weight:650;border-bottom:1.5px solid var(--accent-ink,#245b43)}",
    ".lang-sep{color:var(--border,#d8dfd9)}",
  ].join("\n");

  function readConfig() {
    const node = document.currentScript || document.querySelector('script[src*="lang.js"]');
    const data = (node && node.dataset) || {};
    return { toolkit: data.toolkit || "", health: data.health || "", hubInfo: data.hubInfo || "" };
  }

  const cfg = readConfig();
  let embedded = false;
  let current = "zh";

  const valid = (value) => (ALLOWED.includes(value) ? value : "");
  const prefKey = () => (cfg.toolkit ? `lang.${cfg.toolkit}.v1` : HUB_LANG_KEY);
  const sessionKey = () => `lang.${cfg.toolkit || "hub"}.resolved.v1`;
  const urlLang = () => valid(new URLSearchParams(location.search).get("lang"));

  function read(key, store) {
    try { return (store || localStorage).getItem(key); } catch (err) { return null; }
  }
  function write(key, value, store) {
    try { (store || localStorage).setItem(key, value); return true; } catch (err) { return false; }
  }

  /* Hub may embed a chapter before the user saves any model/environment settings.
     Its same-origin iframe identity is sufficient; shared settings remain a legacy fallback. */
  function detectEmbedded() {
    if (window.parent === window) return false;
    try {
      return window.frameElement?.id === "chapter-iframe" || !!read(HUB_COMMON_KEY);
    } catch (err) { return false; }
  }

  function resolve() {
    embedded = detectEmbedded();
    const fromUrl = urlLang();
    if (fromUrl) {
      if (!embedded) write(prefKey(), fromUrl);
      return fromUrl;
    }
    if (embedded) return valid(read(HUB_LANG_KEY)) || "zh";
    return valid(read(prefKey())) || valid(read(sessionKey(), sessionStorage)) || "zh";
  }

  /* 页面自己持有语言、又没有任何偏好时，向健康检查（章节）或 hub-info（hub）取部署默认值。
     取到非中文的默认值后记住（仅本会话）并刷新一次；本函数只在加载时调用一次，不会循环。 */
  function applyDefaultLang() {
    if (embedded || urlLang() || read(sessionKey(), sessionStorage)) return Promise.resolve(current);
    if (cfg.toolkit && read(prefKey())) return Promise.resolve(current);
    const url = cfg.toolkit ? cfg.health : cfg.hubInfo;
    if (!url || typeof fetch !== "function") return Promise.resolve(current);
    return fetch(url, { cache: "no-store" })
      .then((response) => (response.ok ? response.json() : null))
      .then((data) => {
        const fallback = valid(data && data.default_lang);
        if (fallback) write(sessionKey(), fallback, sessionStorage);
        if (fallback && fallback !== current) location.reload();
        return current;
      })
      .catch(() => current);
  }

  /* ---- 文案 ---- */
  function t(key) {
    const dict = (window.UI_TEXT || {})[current];
    if (dict && Object.prototype.hasOwnProperty.call(dict, key)) return dict[key];
    const zh = window.UI_TEXT && window.UI_TEXT.zh;
    if (zh && Object.prototype.hasOwnProperty.call(zh, key)) return zh[key];  // 英文缺键回退中文
    return key;
  }
  function tf(key, params) {
    let text = t(key);
    for (const [name, value] of Object.entries(params || {})) {
      text = text.split(`{${name}}`).join(String(value));
    }
    return text;
  }

  /* 静态文案：data-text（文本或 data-text-mode="html"）、data-text-title、data-text-placeholder、
     data-text-aria-label；<title> 用 data-text 时按纯文本写入。 */
  function applyStaticText() {
    document.documentElement.lang = current === "en" ? "en" : "zh-CN";
    const keyOf = (node, name) => node.getAttribute(name);
    document.querySelectorAll("[data-text]").forEach((node) => {
      const text = t(keyOf(node, "data-text"));
      if (node.tagName === "TITLE" || node.getAttribute("data-text-mode") !== "html") node.textContent = text;
      else node.innerHTML = text;
    });
    document.querySelectorAll("[data-text-title]").forEach((node) => { node.title = t(keyOf(node, "data-text-title")); });
    document.querySelectorAll("[data-text-placeholder]").forEach((node) => { node.placeholder = t(keyOf(node, "data-text-placeholder")); });
    document.querySelectorAll("[data-text-aria-label]").forEach((node) => { node.setAttribute("aria-label", t(keyOf(node, "data-text-aria-label"))); });
  }

  /* ---- 请求：自动带当前语言（请求头，见 ENGLISH_VERSION.md §3.1） ---- */
  function apiFetch(url, options) {
    const merged = Object.assign({}, options || {});
    if (typeof Headers === "function") {
      const headers = new Headers((options && options.headers) || {});
      if (!headers.has(HEADER)) headers.set(HEADER, current);
      merged.headers = headers;
    } else {
      merged.headers = Object.assign({}, (options && options.headers) || {}, { [HEADER]: current });
    }
    return fetch(url, merged);
  }

  /* ---- 切换按钮：「中文 | EN」；嵌入 hub 时不渲染（由 hub 顶栏提供） ---- */
  function option(code, label) {
    const node = document.createElement("button");
    node.type = "button";
    node.className = "lang-opt" + (current === code ? " on" : "");
    node.setAttribute("aria-pressed", String(current === code));
    node.textContent = label;
    node.addEventListener("click", () => { if (current !== code) setLang(code); });
    return node;
  }
  function renderLangToggle(mount) {
    if (embedded) return null;
    const node = typeof mount === "string" ? document.getElementById(mount) : mount;
    if (!node) return null;
    if (!document.getElementById("lang-style")) {
      const style = document.createElement("style");
      style.id = "lang-style";
      style.textContent = STYLE;
      (document.head || document.documentElement).appendChild(style);
    }
    node.id = "lang-toggle";
    node.className = ("lang-toggle " + node.className).trim();
    node.setAttribute("role", "group");
    node.setAttribute("aria-label", t("lang.toggle.label"));
    const sep = document.createElement("span");
    sep.className = "lang-sep";
    sep.textContent = "|";
    node.replaceChildren(option("zh", "中文"), sep, option("en", "EN"));
    return node;
  }

  function setLang(next) {
    if (embedded) return;
    const value = valid(next) || "zh";
    write(prefKey(), value);
    const url = new URL(location.href);
    if (url.searchParams.has("lang")) {
      url.searchParams.set("lang", value);
      location.href = url.href;
    } else {
      location.reload();
    }
  }

  /* ---- 内容包：浏览器侧内容统一放在 content/{lang}/ 下（ENGLISH_VERSION.md §4.1） ---- */
  function contentUrl(name) {
    return `content/${current}/${name}`;
  }

  /* 按语言加后缀的文件名：CHANGELOG.md → CHANGELOG.en.md。中文是基准语言，不加后缀；
     各章据此读取当前语言的更新日志，取不到时自行回退中文文件。 */
  function localizedFile(name) {
    return current === "zh" ? name : name.replace(/(\.[^./]+)$/, `.${current}$1`);
  }

  current = resolve();
  /* 本文件通常在 <head> 加载：文档仍在解析时等 DOM 就绪再渲染静态文案。 */
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", applyStaticText);
  else applyStaticText();
  const ready = applyDefaultLang();

  /* 测试或特殊页面可用 configure() 改配置后重新同步解析（不触发健康检查）。 */
  return {
    configure(options) {
      Object.assign(cfg, options || {});
      current = resolve();
      embedded = detectEmbedded();
      applyStaticText();
      return current;
    },
    lang: () => current,
    embedded: () => embedded,
    toolkit: () => cfg.toolkit,
    contentUrl,
    localizedFile,
    t,
    tf,
    setLang,
    applyStaticText,
    apiFetch,
    renderLangToggle,
    ready,
  };
})();

/* hub 与各章页面沿用的全局写法 */
function lang() { return Lang.lang(); }
function setLang(next) { return Lang.setLang(next); }
function t(key) { return Lang.t(key); }
function tf(key, params) { return Lang.tf(key, params); }
function applyStaticText() { return Lang.applyStaticText(); }
function apiFetch(url, options) { return Lang.apiFetch(url, options); }
function embedded() { return Lang.embedded(); }
function renderLangToggle(mount) { return Lang.renderLangToggle(mount); }
function contentUrl(name) { return Lang.contentUrl(name); }
function localizedFile(name) { return Lang.localizedFile(name); }
