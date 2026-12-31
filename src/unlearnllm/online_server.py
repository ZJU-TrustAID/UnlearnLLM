"""Local online training console for Unlearning Toolkit."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import uuid
from urllib.parse import parse_qs, urlsplit

import yaml

from . import release_metadata
from . import __version__
from .lang import tr, request_lang, request_context, current_lang, lang_env, env_lang
from .config import load_experiment
from .device_inventory import check_selection, inventory
from .paths import PACKAGE_ROOT, PROJECT_ROOT as ROOT, SOURCE_ROOT
from .training_config import build_training_config, model_checks, require_local_model
from .docs_server import build_catalog, source_files, STATIC_ROOT as DOCS_STATIC


STATIC = PACKAGE_ROOT / "online_static"
UPDATE_SCRIPT = ROOT / "scripts" / "one_click_update.py"
REPORT_URL = "https://trustllm.trustaid.net/api/toolkit/updates/"


def _run_one_click_update(install_id: str) -> dict:
    if not UPDATE_SCRIPT.is_file():
        return {"ok": False, "error": "UPDATER_MISSING", "message": "缺少 scripts/one_click_update.py"}
    env = dict(os.environ)
    env.setdefault("TRUSTLLM_UPDATE_REPORT_URL", REPORT_URL)
    try:
        proc = subprocess.run(
            [sys.executable, str(UPDATE_SCRIPT), "--component", "unlearning", "--install-id", install_id],
            cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=2100,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "UPDATE_TIMEOUT", "message": "一键更新超时，请检查网络后重试"}
    except OSError as exc:
        return {"ok": False, "error": "UPDATER_FAILED", "message": f"无法启动更新脚本: {exc}"}
    try:
        result = json.loads((proc.stdout or "").strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"ok": False, "error": "UPDATER_OUTPUT", "message": (proc.stderr or proc.stdout or "更新脚本没有返回结果").strip()[-400:]}
    return result if isinstance(result, dict) else {"ok": False, "error": "UPDATER_OUTPUT", "message": "更新脚本返回格式错误"}


def _schedule_restart() -> None:
    if os.environ.get("TRUSTLLM_UPDATE_NO_RESTART"):
        return
    time.sleep(1.0)
    os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])




class TrainingManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.job = None
        self.process = None
        self.logs: list[str] = []
        self.log_base = 0

    def _read(self, process, log_path: Path):
        with log_path.open("a", encoding="utf-8") as handle:
            for line in process.stdout:
                line = line.rstrip("\n")
                with self.lock:
                    self.logs.append(line)
                    if len(self.logs) > 10000:
                        self.log_base += len(self.logs) - 10000
                        self.logs = self.logs[-10000:]
                handle.write(line + "\n")
                handle.flush()
        code = process.wait()
        from .unlearner import Unlearner
        Unlearner._stop(process)
        with self.lock:
            if self.job and self.process is process:
                stopped = self.job.get("status") == "stopping"
                self.job.update(status="stopped" if stopped else "succeeded" if code == 0 else "failed",
                                return_code=code, finished_at=time.time())
                self.process = None

    def validate(self, payload):
        job_id = "validate"
        config = build_training_config(payload, job_id)
        path = ROOT / ".runs" / job_id / "training.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
        from .validation import validate_experiment

        spec = load_experiment(path)
        validate_experiment(spec, check_data=False)
        check_selection(config['model']['visible_devices'])
        checks = model_checks(spec.raw['model'])
        return {"valid": all(check['ok'] for check in checks), "checks": checks, "config_path": str(path)}

    def start(self, payload):
        with self.lock:
            if self.job and self.job.get("status") in {"running", "stopping"}:
                raise ValueError(tr("training.already_running"))
        job_id = uuid.uuid4().hex[:10]
        config = build_training_config(payload, job_id)
        require_local_model(config['model'])
        run_dir = ROOT / ".runs" / job_id
        run_dir.mkdir(parents=True, exist_ok=True)
        config_path = run_dir / "training.yaml"
        config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
        spec = load_experiment(config_path)
        from .validation import validate_experiment

        validate_experiment(spec, check_data=False)
        check_selection(config['model']['visible_devices'])
        gpu_ids = [str(item) for item in config["model"].get("visible_devices", [])]
        env = {**os.environ, **lang_env()}
        env["PYTHONUNBUFFERED"] = "1"
        env["UNLEARNING_ONLINE_PROGRESS"] = "1"
        env["PYTHONPATH"] = str(SOURCE_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        if gpu_ids:
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
        command = [sys.executable, "-u", "-m", "unlearnllm.cli", "train", "--web-job", "--config", str(config_path)]
        with self.lock:
            if self.job and self.job.get("status") in {"running", "stopping"}:
                raise ValueError(tr("training.already_running"))
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
            self.log_base = 0
            self.logs = [f"$ CUDA_VISIBLE_DEVICES={','.join(gpu_ids) or '<default>'} {' '.join(command)}"]
            self.process = process
            self.job = {"id": job_id, "lang": current_lang(), "status": "running", "pid": process.pid, "gpus": gpu_ids, "config_path": str(config_path), "run_dir": str(run_dir), "output_dir": str(spec.output_dir), "return_code": None, "started_at": time.time()}
            started = dict(self.job)
        threading.Thread(target=self._read, args=(process, run_dir / "train.log"), daemon=True).start()
        return started

    def stop(self, job_id=None):
        with self.lock:
            if job_id is not None and (not self.job or self.job["id"] != job_id):
                raise ValueError(tr("training.job_changed"))
            process = self.process
            if process and process.poll() is None and self.job:
                self.job["status"] = "stopping"
        if process is not None:
            from .unlearner import Unlearner
            Unlearner._stop(process)
        return self.status(job_id)

    def status(self, job_id=None):
        with self.lock:
            if job_id is not None and (not self.job or self.job["id"] != job_id):
                return {"status": "idle"}
            return dict(self.job or {"status": "idle"})

    def get_logs(self, offset: int, job_id=None):
        with self.lock:
            if job_id is not None and (not self.job or self.job["id"] != job_id):
                return {"job_id": None, "offset": 0, "next_offset": 0, "lines": []}
            start = max(offset, self.log_base)
            return {"job_id": (self.job or {}).get("id"), "lang": (self.job or {}).get("lang", current_lang()), "offset": start,
                    "next_offset": self.log_base + len(self.logs),
                    "lines": self.logs[max(0, start-self.log_base):]}


MANAGER = TrainingManager()


class Handler(BaseHTTPRequestHandler):
    def send_json(self, value, status=200):
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _payload(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length < 0 or length > 1048576:
            raise ValueError("request.body_size")
        payload = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(payload, dict):
            raise ValueError("request.object")
        return payload

    def do_GET(self):  # noqa: N802
        if release_metadata.handle_metadata(self):
            return
        with request_context(request_lang(urlsplit(self.path).query, self.headers)):
            self._get()

    def _get(self):
        url = urlsplit(self.path)
        path = url.path
        query = parse_qs(url.query, keep_blank_values=True)
        if path in {"/api/health", "/guide/api/health"}:
            self.send_json({"status": "ok", "service": "unlearning-online", "version": __version__, "languages": ["zh", "en"], "default_lang": env_lang(), "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")})
            return
        if path == "/guide/api/docs":
            self.send_json(build_catalog())
            return
        if path == "/guide/api/source":
            filename = query.get("file", [""])[0]
            source = source_files().get(filename)
            if source is None:
                self.send_json({"error": tr("request.unknown_source")}, 404)
                return
            body = source.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/train/status":
            self.send_json(MANAGER.status(query.get("job_id", [None])[0]))
            return
        if path == "/api/models/local":
            from .model_paths import default_models_root
            model_root = default_models_root(ROOT)
            folders = [folder for folder in sorted(model_root.iterdir()) if folder.is_dir() and not folder.name.startswith('.')] if model_root.is_dir() else []
            folders = [candidate for folder in folders for candidate in
                       ([folder] if (folder/'config.json').is_file() else sorted(folder.iterdir()))]
            entries = [{"name": folder.name, "path": str(folder.resolve())}
                       for folder in folders
                       if folder.is_dir() and (folder / "config.json").is_file()]
            self.send_json(entries)
            return
        if path == "/api/train/logs":
            try:
                offset = int(query.get("offset", [0])[0])
                if offset < 0:
                    raise ValueError()
            except ValueError:
                self.send_json({"error": tr("request.invalid_offset")}, 400)
                return
            self.send_json(MANAGER.get_logs(offset, query.get("job_id", [None])[0]))
            return
        if path == "/api/gpus":
            devices = inventory()
            self.send_json(devices if 'inventory' in query else devices['gpus'])
            return
        static = {"/": "index.html", "/index.html": "index.html", "/app.js": "app.js", "/styles.css": "styles.css", "/update.css": "update.css", "/update-check.js": "update-check.js", "/update.js": "update.js"}
        guide = {"/guide/": "index.html", "/guide/index.html": "index.html", "/guide/guide.css": "guide.css"}
        # Both the console and guide consume the same packaged language files.
        language_assets = ("lang.js", "lang/zh.js", "lang/en.js", "lang/shared.js", "page-lang.js")
        for asset in language_assets:
            static["/" + asset] = asset
            static["/guide/" + asset] = asset
        filename = static.get(path) or guide.get(path)
        if filename:
            body = ((DOCS_STATIC if path in guide else STATIC) / filename).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8" if filename.endswith("html") else "text/javascript; charset=utf-8" if filename.endswith("js") else "text/css; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_json({"error": tr("request.not_found")}, 404)

    def do_POST(self):  # noqa: N802
        payload = None
        error = None
        try:
            payload = self._payload()
        except (ValueError, json.JSONDecodeError) as exc:
            error = exc
        with request_context(request_lang(urlsplit(self.path).query, self.headers, payload)):
            if error is not None:
                message = tr("request.invalid_json") if isinstance(error, json.JSONDecodeError) else tr(str(error))
                self.send_json({"error": message}, 400)
                return
            self._post(payload)

    def _post(self, payload):
        path = urlsplit(self.path).path
        try:
            if path == "/api/update":
                if self.headers.get("X-TrustLLM-Update") != "1":
                    self.send_json({"error": "请从工具包页面发起更新"}, 403)
                    return
                if not release_metadata.update_origin_ok(self.headers.get("Origin"), self.headers.get("Host")):
                    self.send_json({"error": "不接受跨站更新请求"}, 403)
                    return
                if MANAGER.status().get("status") in {"running", "stopping"}:
                    self.send_json({"error": "TRAINING_RUNNING", "message": "训练任务运行中，结束后再更新"}, 409)
                    return
                result = _run_one_click_update(str(payload.get("install_id") or ""))
                if not result.get("ok"):
                    status = 409 if result.get("error") in {
                        "WORKTREE_DIRTY", "UPDATE_IN_PROGRESS", "WRONG_BRANCH", "WRONG_REMOTE",
                        "NOT_A_GIT_CHECKOUT", "NOT_FAST_FORWARD",
                    } else 500
                    self.send_json(result, status)
                    return
                self.send_json({**result, "restart_required": bool(result.get("updated"))})
                if result.get("updated"):
                    threading.Thread(target=_schedule_restart, daemon=True).start()
            elif path == "/api/train/paths":
                config = build_training_config(payload, "preview")
                from .training_config import hub_snapshot
                self.send_json({"output_dir": config["output"]["root"],
                                "hub_config":hub_snapshot(payload, config)})
            elif path == "/api/train/validate":
                self.send_json(MANAGER.validate(payload))
            elif path == "/api/train/start":
                self.send_json(MANAGER.start(payload))
            elif path == "/api/train/stop":
                self.send_json(MANAGER.stop(payload.get("job_id") or ""))
            else:
                self.send_json({"error": tr("request.not_found")}, 404)
        except Exception as exc:
            self.send_json({"error": str(exc)}, 400)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Unlearning Toolkit online training server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args(argv)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Unlearning online trainer: http://{args.host}:{args.port}", flush=True)
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            MANAGER.stop()
        finally:
            server.server_close()
            signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":  # pragma: no cover
    main()
