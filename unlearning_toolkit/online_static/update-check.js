/* Version checks use the official proxy. Source updates remain a separate feature. */
(() => {
  const en = () => document.documentElement.lang.startsWith("en");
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


  const button = document.createElement("button");
  button.type = "button";
  button.className = "text-button";
  button.style.cssText = "position:fixed;right:16px;bottom:12px;z-index:30;background:white;padding:8px";
  document.body.append(button);
  async function check() {
    button.disabled = true;
    button.textContent = en() ? "Checking version…" : "正在检查版本…";
    try {
      const health = await fetch("api/health", {cache:"no-store"}).then(r => r.json());
      const query = new URLSearchParams({c:"unlearning", v:health.version, i:installId()});
      const response = await fetch(`https://trustllm.trustaid.net/api/toolkit/versions/?${query}`, {
        cache:"no-store", signal:AbortSignal.timeout(15000),
      });
      if (!response.ok) throw new Error("Version check failed");
      const data = await response.json();
      if (!data.unlearning) throw new Error("Missing version");
      const local = String(health.version).split(".").map(Number);
      const remote = String(data.unlearning).split(".").map(Number);
      let newer = false;
      for (let i=0;i<Math.max(local.length,remote.length);i++) {
        if ((remote[i]||0) !== (local[i]||0)) { newer=(remote[i]||0)>(local[i]||0); break; }
      }
      button.textContent = newer ? (en()?`New version v${data.unlearning}`:`发现新版本 v${data.unlearning}`) : `v${health.version}`;
      button.title = en() ? "Click to check again; see the repository README for updating" : "点击重新检查；更新方法见本章仓库 README";
    } catch {
      button.textContent = en() ? "Version check failed · retry" : "版本检查失败 · 点击重试";
    } finally { button.disabled = false; }
  }
  button.addEventListener("click", check);
  check();
})();
