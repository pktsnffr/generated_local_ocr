#!/usr/bin/env python3
"""Create the local Python environment and launch the desktop application."""
from pathlib import Path
import argparse
import os
import subprocess
import sys
import venv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-launch", action="store_true")
    args = parser.parse_args()
    if sys.version_info < (3, 12):
        raise SystemExit("Python 3.12 or newer is required.")
    try:
        import tkinter  # noqa: F401
    except ImportError:
        raise SystemExit("Tkinter is missing. On Ubuntu/Debian: sudo apt install python3-tk python3-venv")
    root = Path(__file__).resolve().parent
    directory = root / ".venv"
    if not directory.exists():
        venv.EnvBuilder(with_pip=True).create(directory)
    python = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run([str(python), "-m", "pip", "install", "-e", str(root)], check=True)
    if not args.no_launch:
        subprocess.run([str(python), "-m", "localocr"], cwd=root, check=True)


if __name__ == "__main__":
    main()
