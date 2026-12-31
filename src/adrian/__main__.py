"""Starts ADRIAN.

python -m adrian           the web service and one worker, for one computer
python -m adrian web       only the web service
python -m adrian worker    only a worker
python -m adrian backup FILE     save the database
python -m adrian restore FILE    bring it back into an empty place, with payouts stopped
"""

import logging
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path

log = logging.getLogger("adrian")


def web() -> None:
    import uvicorn

    from adrian.bootstrap import open_api

    host, port = (
        os.environ.get("ADRIAN_HOST", "127.0.0.1"),
        int(os.environ.get("ADRIAN_PORT", 8000)),
    )
    print(f"ADRIAN is at http://localhost:{port}")
    uvicorn.run(open_api(), host=host, port=port, log_level="warning")


def worker() -> None:
    from adrian.bootstrap import build_all, open_offices
    from adrian.service.worker import Worker
    from adrian.settings import database_url
    from adrian.storage.tables import connect

    offices = open_offices(connect(database_url()))
    stop = threading.Event()
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: stop.set())  # finish the claim in hand, then leave
    ready = Worker(next(iter(offices.values())).jobs, build_all(offices))
    print("The worker is ready.", flush=True)
    ready.run_forever(stop)


def keep_running(command: list[str], stop: threading.Event, pause: float = 5) -> None:
    """Start the command again whenever it dies, until told to stop."""
    while not stop.is_set():
        helper = subprocess.Popen(command)  # noqa: S603
        while helper.poll() is None and not stop.wait(0.5):
            pass
        if stop.is_set():
            helper.terminate()
            helper.wait(30)
        else:
            log.error("The worker stopped with code %s. Starting it again.", helper.returncode)
            stop.wait(pause)


def both() -> None:
    stop, command = threading.Event(), [sys.executable, "-m", "adrian", "worker"]
    keeper = threading.Thread(target=keep_running, args=(command, stop))
    keeper.start()
    try:
        web()
    finally:
        stop.set()
        keeper.join()


def copy(what: str, file: Path) -> int:
    from adrian.settings import database_url
    from adrian.storage.backup import BackupError, restore, save

    try:
        if what == "backup":
            save(database_url(), file)
            print(f"Saved to {file}.")
        else:
            restore(file, database_url())
            print("Restored. Automatic payouts are stopped until a manager starts them.")
    except BackupError as error:
        print(f"Not done: {error}")
        return 1
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    for noisy in ("httpx", "httpcore", "RapidOCR", "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what in ("backup", "restore") and len(sys.argv) == 3:
        return copy(what, Path(sys.argv[2]))
    if what not in ("", "web", "worker"):
        print(__doc__)
        return 2
    {"": both, "web": web, "worker": worker}[what]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
