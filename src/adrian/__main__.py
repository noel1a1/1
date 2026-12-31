"""Starts the ADRIAN screen: python -m adrian"""

import subprocess
import sys

from adrian.settings import ROOT

OPTIONS = {
    "server.address": "localhost",  # reachable from this computer only
    "server.maxUploadSize": "15",
    "client.toolbarMode": "minimal",
}


def main() -> int:
    flags = [part for name, value in OPTIONS.items() for part in (f"--{name}", value)]
    app = str(ROOT / "app" / "streamlit_app.py")
    command = [sys.executable, "-m", "streamlit", "run", app, *flags, *sys.argv[1:]]
    return subprocess.call(command, cwd=ROOT)  # noqa: S603


if __name__ == "__main__":
    raise SystemExit(main())
