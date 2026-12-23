"""Cross-platform validation script for lint, format, type checking, and tests."""

from __future__ import annotations

import subprocess
import sys


def main() -> int:
    """Run all validation steps sequentially, stopping on the first failure."""
    commands: list[tuple[str, list[str]]] = [
        ("ruff check", [sys.executable, "-m", "ruff", "check", "."]),
        ("ruff format --check", [sys.executable, "-m", "ruff", "format", "--check", "."]),
        ("mypy src", [sys.executable, "-m", "mypy", "src"]),
        ("pytest", [sys.executable, "-m", "pytest"]),
    ]

    for label, cmd in commands:
        print(f"==> Running {label}...", flush=True)
        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            print(f"FAILED: {label} (exit code {result.returncode})", flush=True)
            return result.returncode

    print("All checks passed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
