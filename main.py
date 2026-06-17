from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _maybe_reexec_into_project_venv(project_root: Path) -> None:
    venv_python = project_root / ".venv" / "Scripts" / "python.exe"
    if not venv_python.exists():
        return

    current_python = Path(sys.executable).resolve()
    target_python = venv_python.resolve()
    if current_python == target_python:
        return
    if os.environ.get("AWTAPM_SKIP_REEXEC") == "1":
        return

    env = os.environ.copy()
    env["AWTAPM_SKIP_REEXEC"] = "1"
    completed = subprocess.run([str(target_python), str(project_root / "main.py"), *sys.argv[1:]], env=env)
    raise SystemExit(completed.returncode)


def _bootstrap_src_path(project_root: Path) -> None:
    src_path = project_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))


def main() -> None:
    project_root = Path(__file__).resolve().parent
    _maybe_reexec_into_project_venv(project_root)
    _bootstrap_src_path(project_root)

    from awtapm.cli.main import main as cli_main

    cli_main()


if __name__ == "__main__":
    main()
