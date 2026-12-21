#!/usr/bin/env python3
"""Build macOS executables that run each model in-process under its own name."""

import subprocess
import sys
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    if sys.platform != "darwin":
        raise SystemExit("Named launchers currently support macOS only")
    target = ROOT / "models/decisions/bin"
    target.mkdir(parents=True, exist_ok=True)
    library = (
        Path(sysconfig.get_config_var("PYTHONFRAMEWORKPREFIX"))
        / "Python.framework/Versions"
        / sysconfig.get_config_var("VERSION")
        / "Python"
    )
    if not library.is_file():
        raise SystemExit(f"Python shared library not found: {library}")
    for name in ["laya", "needle"]:
        subprocess.run(
            [
                "xcrun",
                "clang",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                str(ROOT / "decisions/python_launcher.c"),
                "-o",
                str(target / (name + ".part")),
            ],
            check=True,
        )
        (target / (name + ".part")).replace(target / name)
    (target / "python-library.txt").write_text(str(library) + "\n")
    print(f"Built laya and needle: {target}")


if __name__ == "__main__":
    main()
