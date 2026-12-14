#!/usr/bin/env python3
"""One-click source update for the standalone UnlearnLLM checkout.

Run it from the repository root as described in the README; no web endpoint
triggers it yet. It pulls this chapter repository with --ff-only, compares the
package version before and after, and reports the changed component to the
TrustLLM website. The website never runs git; it only records the update.

The script is intentionally conservative: it refuses dirty worktrees, non-main
branches, non-official remotes and concurrent updates. It never stashes,
resets, rebases or force-pulls.
"""
from __future__ import annotations

import argparse
import ast
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
DEFAULT_REPORT_URL = "https://trustllm.trustaid.net/api/toolkit/updates/"
DEFAULT_BRANCH = "main"
DEFAULT_REMOTE_MARK = "ZJU-TrustAID/UnlearnLLM"
INSTALL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{7,127}$")
VERSION = re.compile(r"^[a-zA-Z0-9.+_-]{1,16}$")

GIT_ENV = {
    **os.environ,
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_ASKPASS": "/bin/true",
    "GIT_OPTIONAL_LOCKS": "0",
    "LC_ALL": "C",
}


class UpdateError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def emit(payload: dict[str, Any], code: int = 0) -> int:
    print(json.dumps(payload, ensure_ascii=False))
    return code


def git(root: Path, *args: str, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=str(root),
            env=GIT_ENV,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise UpdateError("GIT_NOT_INSTALLED", "未找到 git，可执行一键更新的机器必须安装 git") from exc
    except subprocess.TimeoutExpired as exc:
        raise UpdateError("GIT_TIMEOUT", "git 操作超时；请检查网络或远程仓库后重试") from exc


def read_versions(root: Path) -> dict[str, str]:
    path = root / "versions.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UpdateError("VERSIONS_UNREADABLE", f"读取 versions.json 失败: {exc}") from exc
    if not isinstance(data, dict):
        raise UpdateError("VERSIONS_UNREADABLE", "versions.json 必须是对象")
    return {str(k): str(v) for k, v in data.items() if isinstance(v, str) and VERSION.fullmatch(str(v))}

def version_key(value: str) -> tuple[int, ...]:
    parts: list[int] = []
    for part in re.split(r"[-+]", value.lstrip("vV"))[0].split("."):
        match = re.match(r"(\d+)", part)
        parts.append(int(match.group(1)) if match else 0)
    return tuple(parts)


def changed_components(before: dict[str, str], after: dict[str, str]) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    for component in sorted(set(before) | set(after)):
        old = before.get(component, "")
        new = after.get(component, "")
        if old and new and old != new and version_key(new) > version_key(old):
            result.append({"component": component, "from_version": old, "to_version": new})
    return result


def report(url: str, install_id: str, changes: list[dict[str, str]]) -> dict[str, Any]:
    if not url or not install_id or not changes:
        return {"ok": False, "skipped": True}
    body = json.dumps({"install_id": install_id, "components": changes}, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "content-type": "application/json",
            "user-agent": "TrustLLM-OneClickUpdater/1",
            "cache-control": "no-store",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=8) as response:
            return {"ok": 200 <= response.status < 300, "status": response.status}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"ok": False, "error": str(exc)[:200]}



def install_dependencies(root: Path, git_dir: Path) -> None:
    """Install into the running service's Python environment; retain a diagnostic log."""
    log_path = git_dir / "trustllm-update-dependencies.log"
    target = str(root) + "[" + os.environ.get("HUB_EXTRAS", "model,train,test") + "]"
    command = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-e", target]
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n--- Installing updated dependencies ---\n")
        log.flush()
        try:
            process = subprocess.Popen(command, cwd=root, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait(timeout=1800)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise UpdateError("DEPENDENCY_INSTALL_TIMEOUT",
                                  f"依赖安装超过 30 分钟；未自动重启，请检查 {log_path} 后再次点击更新")
        except OSError as exc:
            raise UpdateError("DEPENDENCY_INSTALL_FAILED", f"无法安装依赖: {exc}；日志: {log_path}") from exc
    if code:
        raise UpdateError("DEPENDENCY_INSTALL_FAILED",
                          f"依赖安装失败（退出码 {code}）；代码可能已更新，未自动重启。"
                          f"请检查 {log_path} 后再次点击更新以重试安装")

def run(component: str, install_id: str, report_url: str) -> dict[str, Any]:
    chapter_root = HERE.parent.parent.resolve()
    root_probe = git(chapter_root, "rev-parse", "--show-toplevel")
    if root_probe.returncode != 0:
        raise UpdateError("NOT_A_GIT_CHECKOUT", "当前目录不是 git 源码仓库，无法一键更新")
    root = Path(root_probe.stdout.strip()).resolve()
    if root != chapter_root:
        raise UpdateError("NOT_A_GIT_CHECKOUT", "本章节尚未作为独立 git 仓库安装，无法更新本章")

    branch_probe = git(root, "rev-parse", "--abbrev-ref", "HEAD")
    branch = branch_probe.stdout.strip() if branch_probe.returncode == 0 else ""
    expected_branch = os.environ.get("TRUSTLLM_UPDATE_BRANCH", DEFAULT_BRANCH)
    if branch != expected_branch:
        raise UpdateError("WRONG_BRANCH", f"当前分支 {branch or 'unknown'} 不是 {expected_branch}，已拒绝更新")

    remote_mark = os.environ.get("TRUSTLLM_UPDATE_REMOTE", DEFAULT_REMOTE_MARK)
    remote_probe = git(root, "remote", "get-url", "origin")
    remote = remote_probe.stdout.strip() if remote_probe.returncode == 0 else ""
    if remote_mark == DEFAULT_REMOTE_MARK:
        allowed = {f"https://github.com/{remote_mark}", f"https://github.com/{remote_mark}.git",
                   f"git@github.com:{remote_mark}.git", f"ssh://git@github.com/{remote_mark}.git"}
    else:
        allowed = {remote_mark}
    if remote_mark and remote not in allowed:
        raise UpdateError("WRONG_REMOTE", "origin 不是 UnlearnLLM 仓库，已拒绝更新")

    status = git(root, "status", "--porcelain", "--untracked-files=no")
    if status.returncode != 0:
        raise UpdateError("GIT_STATUS_FAILED", "无法检查工作区状态，已拒绝更新")
    if status.stdout.strip():
        raise UpdateError("WORKTREE_DIRTY", "仓库有未提交的本地修改；请先提交或处理后再更新（一键更新不会丢弃你的修改）")

    git_dir_probe = git(root, "rev-parse", "--git-dir")
    git_dir = Path(git_dir_probe.stdout.strip()) if git_dir_probe.returncode == 0 else root / ".git"
    if not git_dir.is_absolute():
        git_dir = root / git_dir
    lock_path = git_dir / "trustllm-one-click-update.lock"
    lock_file = None
    try:
        lock_file = lock_path.open("w", encoding="utf-8")
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise UpdateError("UPDATE_IN_PROGRESS", "已有另一个更新正在进行，请稍后重试") from exc

        before = read_versions(root)
        head_before = git(root, "rev-parse", "HEAD").stdout.strip()
        installed_head = git_dir / "trustllm-dependencies-head"
        # Record the current baseline before merging so an interrupted/failed install
        # is retried even when the next fetch has no new commits.
        if not installed_head.exists():
            installed_head.write_text(head_before, encoding="utf-8")

        fetch = git(root, "fetch", "--prune", "origin", timeout=120)
        if fetch.returncode != 0:
            raise UpdateError("FETCH_FAILED", (fetch.stderr or fetch.stdout or "git fetch 失败").strip()[-400:])

        merge = git(root, "merge", "--ff-only", f"origin/{expected_branch}", timeout=120)
        if merge.returncode != 0:
            detail = (merge.stderr or merge.stdout or "git merge --ff-only 失败").strip()[-400:]
            raise UpdateError("NOT_FAST_FORWARD", detail)

        after = read_versions(root)
        head_after = git(root, "rev-parse", "HEAD").stdout.strip()
        changes = changed_components(before, after)
        pending_report = git_dir / "trustllm-update-report.json"
        pending = json.loads(pending_report.read_text(encoding="utf-8")) if pending_report.exists() else []
        combined = {entry["component"]: entry for entry in pending}
        for change in changes:
            previous = combined.get(change["component"])
            if previous:
                change["from_version"] = previous["from_version"]
            combined[change["component"]] = change
        changes = list(combined.values())
        if changes:
            # Keep the version transition across dependency-install/report failures.
            pending_report.write_text(json.dumps(changes), encoding="utf-8")
        updated = bool(head_before and head_after and head_before != head_after)
        dependencies_installed = installed_head.read_text(encoding="utf-8").strip() != head_after
        if dependencies_installed:
            install_dependencies(root, git_dir)
            installed_head.write_text(head_after, encoding="utf-8")
        # A successful retry must also trigger the service restart.
        updated = updated or dependencies_installed

        report_result = report(report_url, install_id, changes)
        if report_result.get("ok") and pending_report.exists():
            pending_report.unlink()
        return {
            "ok": True,
            "updated": updated,
            "dependencies_installed": dependencies_installed,
            "component": component,
            "changed": changes,
            "versions": after,
            "report": report_result,
        }
    finally:
        if lock_file is not None:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            finally:
                lock_file.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="TrustLLM toolkit one-click updater")
    parser.add_argument("--component", default="toolkit", help="触发更新的组件名，仅用于结果标记")
    parser.add_argument("--install-id", default="", help="匿名安装 ID；用于官网去重计数")
    parser.add_argument("--report-url", default=os.environ.get("TRUSTLLM_UPDATE_REPORT_URL", DEFAULT_REPORT_URL))
    args = parser.parse_args()
    install_id = args.install_id if INSTALL_ID.fullmatch(args.install_id) else ""
    try:
        result = run(args.component, install_id, args.report_url)
        return emit(result)
    except UpdateError as exc:
        return emit({"ok": False, "error": exc.code, "message": str(exc)}, 2)
    except Exception as exc:  # pragma: no cover - defensive boundary
        return emit({"ok": False, "error": "UPDATE_FAILED", "message": f"{type(exc).__name__}: {exc}"}, 2)


if __name__ == "__main__":
    raise SystemExit(main())
