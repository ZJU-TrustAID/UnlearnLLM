/* update.js — 版本角标与更新提醒（各章节前端独立运行，与 hub 解耦）。
 * 远端唯一事实源是仓库根 versions.json（main 分支）：官网版本代理优先（官网服务器代拉并统计拉取次数），
 * 不可达时回退 raw.githubusercontent / jsdelivr 直连；CHANGELOG 与 Releases 链接始终直连 GitHub。
 * 无网络时静默降级为普通版本角标，点角标可手动重查。
 * 测试钩子：localStorage["update.test.local"] / ["update.test.remote"] 可分别强制本地 / 远端版本号。
 * 样式（.tupd-*）见同目录 styles.css。
 * 文案走 lang.js 的词典（lang/shared.js 提供 update.* 的中英文；弹窗标题用各章词典的 app.header_title）：
 * 页面需先加载 lang.js；未加载时原样显示键名。英文界面读 CHANGELOG.en.md，没有时回退中文文件。 */
"use strict";

(function () {
  // ↓ 本章差异点：组件键（versions.json 的键）、CHANGELOG 路径、本地版本接口。
  const COMPONENT = "unlearning";
  const CHANGELOG_PATH = "CHANGELOG.md";
  const VERSION_API = "api/health";
  const VERSION_KEY = "version";

  const REPO = "ZJU-TrustAID/UnlearnLLM";
  const UPDATE_SITE = "https://trustllm.trustaid.net";
  const TIMEOUT_MS = 5000;
  const GITHUB_SOURCES = (path) => [
    `https://raw.githubusercontent.com/${REPO}/main/${path}`,
    `https://cdn.jsdelivr.net/gh/${REPO}@main/${path}`,
  ];
  // 版本号优先走官网代理（官网按组件与本地版本统计拉取次数）；官网不可达时检查失败，不绕过官网。
  const VERSION_SOURCES = () => [
    `${UPDATE_SITE}/api/toolkit/versions/?c=${COMPONENT}&i=${encodeURIComponent(installId())}` +
      (localVersion ? `&v=${encodeURIComponent(localVersion)}` : ""),
  ];

  let localVersion = "";
  let latest = null;
  let pill = null;

  /* 文案与请求：lang.js 未加载时原样返回键名、直接用 fetch。 */
  function tr(key, params) {
    if (typeof t !== "function") return key;
    return params ? tf(key, params) : t(key);
  }
  const request = (url, options) => (typeof apiFetch === "function" ? apiFetch(url, options) : fetch(url, options));

  /* 当前语言的更新日志：文件名后缀由 lang.js 统一处理（CHANGELOG.en.md）；取不到时回退中文文件。 */
  function changelogPaths() {
    const localized = typeof localizedFile === "function" ? localizedFile(CHANGELOG_PATH) : CHANGELOG_PATH;
    return localized === CHANGELOG_PATH ? [CHANGELOG_PATH] : [localized, CHANGELOG_PATH];
  }

  // 匿名安装 ID：cookie 在同一主机的不同端口间共享，localStorage 仅作回退；
  // 只用于官网去重计数，不包含设备信息。清除 cookie 会生成新 ID。
  function installId() {
    const name = "trustllm_install_id";
    const saved = document.cookie.split("; ").find((row) => row.startsWith(`${name}=`));
    let value = saved ? decodeURIComponent(saved.slice(name.length + 1)) : localStorage.getItem("trustllm.install_id");
    if (!value || !/^[A-Za-z0-9][A-Za-z0-9_.:-]{7,127}$/.test(value)) {
      value = (crypto.randomUUID && crypto.randomUUID()) || `tk-${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
    }
    localStorage.setItem("trustllm.install_id", value);
    if (!saved) document.cookie = `${name}=${encodeURIComponent(value)}; path=/; max-age=31536000; SameSite=Lax`;
    return value;
  }

  const esc = (value) => String(value).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  function compareVersions(a, b) {
    const parse = (v) => String(v).replace(/^v/i, "").split(".").map((n) => parseInt(n, 10) || 0);
    const left = parse(a);
    const right = parse(b);
    for (let i = 0; i < Math.max(left.length, right.length); i += 1) {
      const diff = (left[i] || 0) - (right[i] || 0);
      if (diff) return diff;
    }
    return 0;
  }

  function hasUpdate() {
    if (!latest || !localVersion) return false;
    if (compareVersions(latest, localVersion) <= 0) return false;
    const ignored = localStorage.getItem(`update.ignored.${COMPONENT}`);
    if (ignored && compareVersions(latest, ignored) <= 0) return false;
    return true;
  }

  async function fetchWithTimeout(url, timeoutMs) {
    const response = await fetch(url, { cache: "no-store", signal: AbortSignal.timeout(timeoutMs) });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response;
  }

  async function fetchLatestVersion() {
    const forced = localStorage.getItem("update.test.remote");
    if (forced) return forced;
    for (const url of VERSION_SOURCES()) {
      try {
        const data = await (await fetchWithTimeout(url, TIMEOUT_MS)).json();
        if (data && typeof data[COMPONENT] === "string" && data[COMPONENT]) return data[COMPONENT];
      } catch (err) { /* 尝试下一个镜像 */ }
    }
    return null;
  }

  async function fetchChangelog() {
    for (const path of changelogPaths()) {
      for (const url of GITHUB_SOURCES(path)) {
        try {
          return await (await fetchWithTimeout(url, TIMEOUT_MS * 2)).text();
        } catch (err) { /* 尝试下一个镜像 */ }
      }
    }
    throw new Error("unreachable");
  }

  async function oneClickUpdate(node) {
    const old = node.textContent;
    node.disabled = true;
    node.textContent = tr("update.updating");
    try {
      const response = await request("api/update", {
        method: "POST",
        cache: "no-store",
        headers: { "content-type": "application/json", "X-TrustLLM-Update": "1" },
        body: JSON.stringify({ install_id: installId() }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok || !data.ok) throw new Error(data.message || data.error || `HTTP ${response.status}`);
      if (data.updated) {
        toast(tr("update.done_restart"));
        waitForRestart();
      } else {
        toast(tr("update.latest"));
        node.disabled = false;
        node.textContent = old;
      }
    } catch (err) {
      toast(tr("update.failed", { message: err.message }));
      node.disabled = false;
      node.textContent = old;
    }
  }

  async function waitForRestart() {
    await new Promise((resolve) => setTimeout(resolve, 2000));
    for (let attempt = 0; attempt < 45; attempt += 1) {
      try {
        const response = await fetch(VERSION_API, { cache: "no-store" });
        if (response.ok) {
          location.reload();
          return;
        }
      } catch (err) { /* 服务仍在重启 */ }
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }
    toast(tr("update.not_reloaded"));
  }

  function toast(message) {
    document.querySelectorAll(".tupd-toast").forEach((node) => node.remove());
    const node = document.createElement("div");
    node.className = "tupd-toast";
    node.textContent = message;
    document.body.append(node);
    setTimeout(() => node.remove(), 2600);
  }

  function renderPill() {
    const outOfDate = hasUpdate();
    pill.className = "tupd-pill" + (outOfDate ? " tupd-pill-update" : "");
    pill.textContent = outOfDate ? tr("update.pill.new", { latest }) : `v${localVersion}`;
    pill.title = outOfDate ? tr("update.pill.title_new") : tr("update.pill.title_check");
  }

  async function checkUpdate() {
    latest = await fetchLatestVersion();
    renderPill();
    return latest;
  }

  async function onPillClick() {
    if (hasUpdate()) {
      openModal();
      return;
    }
    toast(tr("update.checking"));
    const found = await checkUpdate();
    if (found && hasUpdate()) openModal();
    else if (found) toast(tr("update.latest"));
    else toast(tr("update.check_failed"));
  }

  /* 极简安全渲染：先整体转义，再仅识别标题 / 列表 / 加粗 / 行内代码 / 链接。 */
  function inlineMd(text) {
    return esc(text)
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  }

  function mdToHtmlLight(markdown) {
    const lines = String(markdown).replace(/\r\n/g, "\n").split("\n");
    const html = [];
    let inList = false;
    const closeList = () => { if (inList) { html.push("</ul>"); inList = false; } };
    for (const line of lines) {
      const heading = line.match(/^(#{1,4})\s+(.*)$/);
      if (heading) {
        closeList();
        html.push(`<div class="tupd-h">${inlineMd(heading[2])}</div>`);
        continue;
      }
      const bullet = line.match(/^\s*[-*]\s+(.*)$/);
      if (bullet) {
        if (!inList) { html.push("<ul>"); inList = true; }
        html.push(`<li>${inlineMd(bullet[1])}</li>`);
        continue;
      }
      closeList();
      if (line.trim() === "") continue;
      html.push(`<p>${inlineMd(line.trim())}</p>`);
    }
    closeList();
    return html.join("\n");
  }

  function button(label, onClick) {
    const node = document.createElement("button");
    node.type = "button";
    node.className = "tupd-btn";
    node.textContent = label;
    node.addEventListener("click", onClick);
    return node;
  }

  function openModal() {
    document.querySelectorAll(".tupd-mask").forEach((node) => node.remove());
    const mask = document.createElement("div");
    mask.className = "tupd-mask";
    mask.addEventListener("click", (event) => { if (event.target === mask) mask.remove(); });

    const head = document.createElement("div");
    head.className = "tupd-head";
    const title = document.createElement("h3");
    title.textContent = tr("update.modal.title", { label: tr("app.header_title") });
    const closeX = document.createElement("button");
    closeX.type = "button";
    closeX.className = "tupd-close";
    closeX.textContent = "×";
    closeX.addEventListener("click", () => mask.remove());
    head.append(title, closeX);

    const body = document.createElement("div");
    body.className = "tupd-body";
    const line = document.createElement("p");
    line.innerHTML = tr("update.modal.line", { local: esc(localVersion), latest: esc(latest) });
    const hint = document.createElement("p");
    hint.className = "tupd-muted";
    hint.innerHTML = tr("update.modal.hint");
    const log = document.createElement("div");
    log.className = "tupd-log tupd-muted";
    log.textContent = tr("update.modal.loading");
    body.append(line, hint, log);

    const foot = document.createElement("div");
    foot.className = "tupd-foot";
    const github = document.createElement("a");
    github.className = "tupd-btn";
    github.href = `https://github.com/${REPO}/releases`;
    github.target = "_blank";
    github.rel = "noopener";
    github.textContent = "GitHub Releases ↗";
    foot.append(
      github,
      button(tr("update.btn.one_click"), (event) => oneClickUpdate(event.currentTarget)),
      button(tr("update.btn.ignore"), () => {
        localStorage.setItem(`update.ignored.${COMPONENT}`, latest);
        renderPill();
        mask.remove();
        toast(tr("update.ignored"));
      }),
      button(tr("update.btn.close"), () => mask.remove()),
    );

    const modal = document.createElement("div");
    modal.className = "tupd-modal";
    modal.addEventListener("click", (event) => event.stopPropagation());
    modal.append(head, body, foot);
    mask.append(modal);
    document.body.append(mask);

    fetchChangelog().then((text) => {
      log.className = "tupd-log";
      log.innerHTML = mdToHtmlLight(text);
    }).catch(() => {
      log.textContent = tr("update.modal.load_failed");
    });
  }

  async function init() {
    try {
      const data = await (await request(VERSION_API, { cache: "no-store" })).json();
      localVersion = String((data && data[VERSION_KEY]) || "");
    } catch (err) {
      localVersion = "";
    }
    // 测试钩子：强制本地版本号（须放在 API 取值之后才能生效于离线场景）。
    const forcedLocal = localStorage.getItem("update.test.local");
    if (forcedLocal) localVersion = forcedLocal;
    // 后端未上报版本（重启前的旧版后端进程）时不渲染角标，避免出现残缺的「v」。
    if (!localVersion) return;

    pill = document.createElement("button");
    pill.type = "button";
    pill.addEventListener("click", onPillClick);
    renderPill();
    document.body.append(pill);
    checkUpdate();
  }

  init();
})();
