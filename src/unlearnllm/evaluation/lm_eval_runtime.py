"""Isolated runtime management for lm-evaluation-harness."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import venv

from .base import EvaluationError


def runtime_python(root: str | Path) -> Path:
    root = Path(root)
    return root / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def ensure_lm_eval(root: str | Path, *, source: str | None = None, package: str = "lm-eval") -> Path:
    python = runtime_python(root)
    root = Path(root)
    if not python.exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        venv.EnvBuilder(with_pip=True, clear=False).create(root)
    check = subprocess.run(
        [str(python), "-c", "import lm_eval"],
        capture_output=True,
        text=True,
    )
    if check.returncode != 0:
        requirement = ["-e", source] if source else [package]
        result = subprocess.run(
            [str(python), "-m", "pip", "install", *requirement],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise EvaluationError(
                "Unable to install lm-evaluation-harness in the isolated runtime:\n"
                + (result.stderr or result.stdout)
            )
    version = subprocess.run(
        [str(python), "-c", "import importlib.metadata as m; print(m.version('lm-eval'))"],
        capture_output=True,
        text=True,
    )
    (root / "installed.txt").write_text(version.stdout, encoding="utf-8")
    return python


def run_lm_eval(
    python: str | Path,
    *,
    model_path: str,
    tasks: list[str],
    output_dir: str | Path,
    batch_size: int = 1,
    model_args: str | None = None,
) -> list[str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    args = model_args or f"pretrained={model_path},trust_remote_code=True"
    command = [
        str(python),
        "-m",
        "lm_eval",
        "--model",
        "hf",
        "--model_args",
        args,
        "--tasks",
        ",".join(tasks),
        "--batch_size",
        str(batch_size),
        "--output_path",
        str(output_dir),
    ]
    (output_dir / "command.txt").write_text(" ".join(command) + "\n", encoding="utf-8")
    result = subprocess.run(command, capture_output=True, text=True)
    (output_dir / "stdout.log").write_text(result.stdout, encoding="utf-8")
    (output_dir / "stderr.log").write_text(result.stderr, encoding="utf-8")
    if result.returncode != 0:
        raise EvaluationError(result.stderr or result.stdout or "lm_eval failed")
    return [str(path) for path in output_dir.rglob("*.json")]
