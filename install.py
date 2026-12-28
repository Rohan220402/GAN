#!/usr/bin/env python3
"""Sets up the /art skill. Run it once after cloning:  python install.py

Makes .venv in this folder, installs the Python packages there, and adds /art to Claude Code for every
folder on this computer. The installed command only points back here, so `git pull` updates it.

    python install.py --here-only    don't touch ~/.claude; /art then works only when Claude Code is opened in this folder
    python install.py --remove       take /art out of ~/.claude again
"""
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STUB = Path.home() / ".claude" / "skills" / "art" / "SKILL.md"
MARK = "installed by the GAN repository"


def python():
    return ROOT / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def stub():
    source = (ROOT / ".claude" / "skills" / "art" / "SKILL.md").read_text("utf-8")
    front = source.split("---")[1]
    return f"""---{front}---
<!-- {MARK} -->
The skill lives in `{ROOT}`. Read `{ROOT / '.claude' / 'skills' / 'art' / 'SKILL.md'}` now and follow it.
Every path in it is relative to `{ROOT}`. The request is: $ARGUMENTS
"""


def ours():
    return STUB.exists() and MARK in STUB.read_text("utf-8")


def main():
    if "--remove" in sys.argv:
        if ours():
            STUB.unlink()
            print("Removed /art from", STUB.parent.parent)
        else:
            print("Nothing to remove.")
        return
    if sys.version_info < (3, 12):
        sys.exit("Python 3.12 or newer is needed.")
    if not python().exists():
        print("Making .venv")
        venv.create(ROOT / ".venv", with_pip=True)
    subprocess.run([python(), "-m", "pip", "install", "-q", "-r", ROOT / "requirements.txt"], check=True)
    if "--here-only" not in sys.argv:
        if STUB.exists() and not ours():
            sys.exit(f"You already have another skill called art at {STUB}. Move it, or use --here-only.")
        STUB.parent.mkdir(parents=True, exist_ok=True)
        STUB.write_text(stub(), "utf-8")
        print("Added /art to Claude Code. Restart Claude Code if it is open.")
    sys.exit(subprocess.run([python(), ROOT / "art.py", "check"]).returncode)


if __name__ == "__main__":
    main()
