"""Image Upscaler: a local browser app that upscales a picture on this PC's GPU or on fal.ai."""

from __future__ import annotations

import argparse
import shutil
import socket
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

HOST = "127.0.0.1"
DEFAULT_PORT = 8765


def main() -> None:
    """Start the app on this machine only and open it in the browser. The fal key is read from 1Password when
    it can be; without it the fal engine is off and the local engine still works."""
    args = _parse_args()
    if args.fetch_models:
        from .local_models import fetch_models

        fetch_models()
        return
    running = f"http://{HOST}:{args.port}/"
    if _is_already_running(running):
        # A second launch (say, the desktop shortcut clicked again) just reopens the page.
        print(f"Image Upscaler is already running at {running}")
        if not args.no_browser:
            _open_browser(running)
        return
    import uvicorn

    from .app import create_app
    from .fal_key import FalKeyError, op_ref, read_fal_key

    key: str | None = None
    if args.no_fal:
        print("fal engine: off (--no-fal).")
    else:
        print(f"Reading the fal key from {op_ref()} …")
        try:
            key = read_fal_key()
            print("fal engine: on.")
        except FalKeyError as exc:
            print(f"fal engine: off. {exc}", file=sys.stderr)
    port = _free_port(args.port)
    url = f"http://{HOST}:{port}/"
    print(f"Image Upscaler is running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(1.0, _open_browser, args=(url,)).start()
    uvicorn.run(create_app(key), host=HOST, port=port, log_level="warning")


def _parse_args() -> argparse.Namespace:
    """The command line: port, browser, fal on or off, and the one-off model download."""
    parser = argparse.ArgumentParser(prog="image-upscaler", description=__doc__)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port to use (default {DEFAULT_PORT})")
    parser.add_argument("--no-browser", action="store_true", help="don't open the browser")
    parser.add_argument("--no-fal", action="store_true", help="don't read the fal key; local engine only")
    parser.add_argument("--fetch-models", action="store_true", help="download the local models, then exit")
    return parser.parse_args()


def _is_already_running(url: str) -> bool:
    """True when this app (not some other program) already answers at `url`."""
    import httpx

    try:
        answer = httpx.get(f"{url}api/config", timeout=1.0)
        return answer.status_code == 200 and "engines" in answer.json()
    except (httpx.HTTPError, ValueError):
        return False


def _free_port(preferred: int) -> int:
    """`preferred` when it is free on this machine, else any free port."""
    with socket.socket() as sock:
        try:
            sock.bind((HOST, preferred))
            return preferred
        except OSError:
            sock.bind((HOST, 0))
            return sock.getsockname()[1]


def _open_browser(url: str) -> None:
    """Open the URL in the Windows browser when running in WSL, else the system browser."""
    if _is_wsl():
        for opener in (["wslview", url], ["explorer.exe", url]):
            if shutil.which(opener[0]):
                subprocess.run(opener, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
    webbrowser.open(url)


def _is_wsl() -> bool:
    """True inside Windows Subsystem for Linux."""
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False
