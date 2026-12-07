"""Launch the full desktop UI and FastAPI gateway from a source checkout."""

import asyncio
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser

import uvicorn


LOOPBACK = "127.0.0.1"


def open_desktop_window(url, data_dir):
    profile = Path(data_dir) / "app_profile"
    profile.mkdir(parents=True, exist_ok=True)
    for vendor, executable in (
        ("Microsoft/Edge/Application", "msedge.exe"),
        ("Google/Chrome/Application", "chrome.exe"),
    ):
        for variable in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
            root = os.environ.get(variable)
            if not root:
                continue
            browser = Path(root) / vendor / executable
            if browser.is_file():
                try:
                    return subprocess.Popen(
                        [
                            str(browser), f"--user-data-dir={profile}",
                            "--no-first-run", "--no-default-browser-check",
                            "--disable-background-mode", f"--app={url}",
                            "--window-size=1460,940",
                        ],
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                except OSError:
                    continue
    webbrowser.open(url)
    return None


def is_aeromesh_gateway(url):
    # Only reuse a listener that serves the full AeroMESH gateway contract.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url + "/openapi.json", timeout=2) as response:
            schema = json.load(response)
        paths = schema["paths"]
        return schema["info"]["title"] == "AeroMesh Intelligence Engine Gateway" and all(
            method in paths.get(path, {}) for method, path in (
                ("get", "/api/server/config"),
                ("get", "/api/cluster/models/sync/jobs"),
                ("post", "/api/cluster/fit/plan"),
            )
        )
    except (OSError, KeyError, TypeError, ValueError):
        return False


async def serve_desktop(gateway, listener, url):
    server = uvicorn.Server(uvicorn.Config(gateway.app, timeout_graceful_shutdown=5))
    serving = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        while not server.started and not serving.done():
            await asyncio.sleep(0.05)
        if not server.started:
            await serving
            return 1

        print(f"AeroMESH Desktop is available at {url}", flush=True)
        opened_at = time.monotonic()
        browser = open_desktop_window(url, gateway.get_data_dir())
        if browser is not None:
            while not serving.done() and browser.poll() is None:
                await asyncio.sleep(0.25)
            # Edge and Chrome may hand off the window to an existing browser.
            if not serving.done() and time.monotonic() - opened_at >= 3:
                server.should_exit = True
        await serving
        return 0
    finally:
        server.should_exit = True
        await asyncio.gather(serving, return_exceptions=True)
        await asyncio.to_thread(gateway.node_manager.stop)


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    os.environ["AEROMESH_UI_HOST"] = LOOPBACK
    import app as gateway

    port = gateway.AEROMESH_UI_PORT
    if not 1 <= port <= 65535:
        print("AEROMESH_UI_PORT must be between 1 and 65535.", file=sys.stderr)
        return 1
    url = f"http://{LOOPBACK}:{port}"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        if os.name == "nt":
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind((LOOPBACK, port))
        except OSError as exc:
            if is_aeromesh_gateway(url):
                open_desktop_window(url, gateway.get_data_dir())
                return 0
            print(f"Cannot start the desktop gateway on {url}: {exc}", file=sys.stderr)
            return 1
        gateway._ensure_api_key()
        gateway._ensure_worker_secret()
        return asyncio.run(serve_desktop(gateway, listener, url))


if __name__ == "__main__":
    raise SystemExit(main())
