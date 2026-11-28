"""Goal 6 Portability tests: repo-root execution, POSIX absolute paths, and zero Windows assumptions."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "starter_kit"))

import harness  # noqa: E402


def test_evaluate_runs_from_repo_root_with_relative_seller():
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "starter_kit" / "evaluate.py"),
            "--seller",
            "src/seller.py",
            "--no-baseline",
            "--n",
            "12",
            "--seed",
            "0",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "SCORE" in proc.stdout
    assert "policy violations   0" in proc.stdout


def test_evaluate_runs_from_external_working_directory():
    # Simulate running from outside the repository root (parent directory)
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "starter_kit" / "evaluate.py"),
            "--seller",
            f"{ROOT.name}/src/seller.py",
            "--no-baseline",
            "--n",
            "9",
            "--seed",
            "1",
        ],
        cwd=str(ROOT.parent),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "policy violations   0" in proc.stdout


def test_load_class_posix_absolute_path_logic_and_no_windows_assumptions():
    # Verify POSIX partition(":") behavior (Linux absolute path has no drive colon)
    posix_abs = "/opt/project-medium/src/seller.py"
    path_part, _, name_part = posix_abs.partition(":")
    assert path_part == posix_abs and name_part == ""

    # On non-Windows OS, direct absolute path load_class works directly
    seller_abs = str((ROOT / "src" / "seller.py").resolve())
    if os.name != "nt":
        cls = harness.load_class(seller_abs, "Seller")
        assert cls.__name__ == "Seller"

    # Scan src/ to confirm zero Windows-only constructs
    src_files = list((ROOT / "src").rglob("*.py"))
    assert src_files
    for py_file in src_files:
        text = py_file.read_text(encoding="utf-8")
        assert "win32" not in text
        assert ".exe" not in text
        assert "\\\\.\\" not in text
