#!/usr/bin/env python3
"""Remote Kaggle Jupyter kernel runner backed by httpx, websocket-client, and Typer."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
import tarfile
import threading
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Annotated

import httpx
import typer
import websocket

REPO_ROOT = Path(__file__).resolve().parent.parent
URL_TXT = REPO_ROOT / "url.txt"
HOME_PROXY = Path.home() / ".config" / "kaggle_proxy_url"
LOCAL_PROXY = Path(__file__).resolve().parent / ".kaggle_proxy_url"
PROXY_FILE = HOME_PROXY if HOME_PROXY.exists() else LOCAL_PROXY
KAGGLE_ORIGIN = "https://kkb-production.jupyter-proxy.kaggle.net"
DEFAULT_KEEPALIVE_INTERVAL_SEC = 900  # 15 minutes

app = typer.Typer(help="Execute code and sync files with a remote Kaggle Jupyter proxy.")


def load_proxy_url() -> str:
    if env_url := os.environ.get("KAGGLE_PROXY_URL"):
        return env_url.replace(":443/", "/")
    for path in (URL_TXT, HOME_PROXY, LOCAL_PROXY):
        if path.is_file() and (text := path.read_text(encoding="utf-8").strip()):
            return text.replace(":443/", "/")
    return f"{KAGGLE_ORIGIN}/proxy"


PROXY_URL = load_proxy_url()


def check_and_update_proxy(headers: httpx.Headers) -> None:
    global PROXY_URL
    combined = f"{headers.get('set-cookie', '')} {headers.get('report-uri', '')}"
    if match := re.search(r"(/k/\d+/[A-Za-z0-9_\-\.]+/proxy)", combined):
        new_url = f"{KAGGLE_ORIGIN}{match.group(1)}"
        if new_url != PROXY_URL:
            print(f"[PROXY AUTO-HEAL] Updating PROXY_URL -> {new_url}", flush=True)
            PROXY_URL = new_url
            for target in (PROXY_FILE, URL_TXT):
                if target == PROXY_FILE or target.exists():
                    try:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_text(new_url + "\n", encoding="utf-8")
                    except OSError:
                        pass


def ping_proxy_http(timeout: float = 15.0) -> tuple[int, int]:
    """Ping Kaggle proxy HTTP endpoints to refresh cookies and keep the session alive."""
    with make_client(timeout=timeout) as client:
        resp_s = client.get(f"{PROXY_URL}/api/sessions")
        resp_k = client.get(f"{PROXY_URL}/api/kernels")
        sessions = resp_s.json() if resp_s.is_success else []
        kernels = resp_k.json() if resp_k.is_success else []
        return resp_s.status_code, max(len(sessions) if isinstance(sessions, list) else 0, len(kernels) if isinstance(kernels, list) else 0)


def start_background_keepalive(interval_sec: int = DEFAULT_KEEPALIVE_INTERVAL_SEC) -> tuple[threading.Event, threading.Thread]:
    """Run a background HTTP ping loop every interval_sec while long commands execute."""
    stop_event = threading.Event()

    def loop() -> None:
        while not stop_event.wait(max(30, interval_sec)):
            now_str = time.strftime("%Y-%m-%d %H:%M:%S")
            try:
                status_code, count = ping_proxy_http()
                print(f"\n[KEEPALIVE {now_str}] HTTP ping OK ({status_code}), active={count}", flush=True)
            except Exception as exc:
                print(f"\n[KEEPALIVE {now_str}] HTTP ping warning: {exc}", flush=True)

    thread = threading.Thread(target=loop, name="kaggle-keepalive", daemon=True)
    thread.start()
    return stop_event, thread


def make_client(timeout: float = 30.0) -> httpx.Client:
    return httpx.Client(timeout=timeout, event_hooks={"response": [lambda r: check_and_update_proxy(r.headers)]})


def get_kernel_id() -> str:
    if explicit_id := os.environ.get("KAGGLE_KERNEL_ID"):
        return explicit_id
    with make_client(timeout=15.0) as client:
        for _ in range(2):
            resp_s = client.get(f"{PROXY_URL}/api/sessions")
            if resp_s.is_success:
                sessions = resp_s.json()
                for s in sessions:
                    if "krist" in s.get("path", "").lower() and s.get("kernel", {}).get("id"):
                        return str(s["kernel"]["id"])
                if sessions and sessions[0].get("kernel", {}).get("id"):
                    return str(sessions[0]["kernel"]["id"])
            resp_k = client.get(f"{PROXY_URL}/api/kernels")
            if resp_k.is_success:
                kernels = resp_k.json()
                if not kernels:
                    raise RuntimeError("No running kernels found on Kaggle session.")
                chosen = (
                    next((k for k in kernels if k.get("execution_state") == "idle"), None)
                    or next((k for k in kernels if k.get("connections", 0) > 0), None)
                    or kernels[0]
                )
                return str(chosen["id"])
    raise RuntimeError("Failed to obtain kernel_id after proxy refresh")


def execute_code(
    code: str,
    timeout: float = 1800.0,
    print_stream: bool = True,
    max_retries: int = 3,
    keepalive_interval_sec: int = DEFAULT_KEEPALIVE_INTERVAL_SEC,
) -> str:
    kernel_id = get_kernel_id()
    ws_url = re.sub(r"^https?://", "wss://", PROXY_URL) + f"/api/kernels/{kernel_id}/channels"
    ws: websocket.WebSocket | None = None
    for attempt in range(1, max_retries + 1):
        try:
            ws = websocket.create_connection(ws_url, timeout=15.0, origin=KAGGLE_ORIGIN)
            break
        except Exception:
            if attempt == max_retries:
                raise
            time.sleep(1.5 * attempt)
    assert ws is not None

    msg_id = str(uuid.uuid4())
    ws.send(
        json.dumps(
            {
                "header": {"msg_id": msg_id, "username": "antigravity", "session": str(uuid.uuid4()), "msg_type": "execute_request", "version": "5.3"},
                "parent_header": {},
                "metadata": {},
                "content": {"code": code, "silent": False, "store_history": True, "user_expressions": {}, "allow_stdin": False, "stop_on_error": True},
                "channel": "shell",
            }
        )
    )

    stop_keepalive, _ = start_background_keepalive(keepalive_interval_sec) if keepalive_interval_sec > 0 else (None, None)
    output_chunks: list[str] = []
    start_time = time.time()
    last_ws_ping = start_time
    ws.settimeout(5.0)
    try:
        while time.time() - start_time < timeout:
            now = time.time()
            if now - last_ws_ping >= 60.0:
                try:
                    ws.ping()
                except Exception:
                    pass
                last_ws_ping = now
            try:
                raw = ws.recv()
            except websocket.WebSocketTimeoutException:
                continue
            except Exception as exc:
                output_chunks.append(f"\n[WebSocket Error: {exc}]\n")
                break
            if not raw:
                continue
            msg = json.loads(raw)
            if msg.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            msg_type = msg.get("header", {}).get("msg_type")
            if msg_type == "stream":
                text = msg["content"]["text"]
                output_chunks.append(text)
                if print_stream:
                    sys.stdout.write(text)
                    sys.stdout.flush()
            elif msg_type == "error":
                err_text = "\n".join(msg["content"]["traceback"]) + "\n"
                output_chunks.append(err_text)
                if print_stream:
                    sys.stderr.write(err_text)
                    sys.stderr.flush()
            elif msg_type == "execute_result":
                res_text = f"{msg['content']['data'].get('text/plain', '')}\n"
                output_chunks.append(res_text)
                if print_stream:
                    sys.stdout.write(res_text)
                    sys.stdout.flush()
            elif msg_type == "status" and msg["content"].get("execution_state") == "idle":
                break
    finally:
        if stop_keepalive is not None:
            stop_keepalive.set()
        ws.close()
    return "".join(output_chunks)


def push_file(local_path: str, remote_rel_path: str | None = None) -> None:
    src = Path(local_path)
    remote = remote_rel_path or src.name
    if src.suffix == ".ipynb":
        payload = {"type": "notebook", "format": "json", "content": json.loads(src.read_text(encoding="utf-8"))}
    else:
        try:
            payload = {"type": "file", "format": "text", "content": src.read_text(encoding="utf-8")}
        except UnicodeDecodeError:
            payload = {"type": "file", "format": "base64", "content": base64.b64encode(src.read_bytes()).decode("ascii")}
    with make_client() as client:
        resp = client.put(f"{PROXY_URL}/api/contents/{urllib.parse.quote(remote)}", json=payload)
    tag = "[PUSH SUCCESS]" if resp.status_code in (200, 201) else f"[PUSH STATUS {resp.status_code}]"
    print(f"{tag} {local_path} -> {remote}")


def pull_file(remote_rel_path: str, local_path: str | None = None) -> None:
    dst = Path(local_path or Path(remote_rel_path).name)
    with make_client() as client:
        resp = client.get(f"{PROXY_URL}/api/contents/{urllib.parse.quote(remote_rel_path)}", params={"content": 1})
    if resp.status_code != 200:
        print(f"[PULL STATUS {resp.status_code}] {remote_rel_path}")
        return
    res = resp.json()
    content, fmt = res.get("content", ""), res.get("format", "")
    if fmt == "base64" and isinstance(content, str):
        dst.write_bytes(base64.b64decode(content))
    else:
        dst.write_text(json.dumps(content, indent=1) if isinstance(content, dict) else str(content), encoding="utf-8")
    print(f"[PULL SUCCESS] {remote_rel_path} -> {dst}")


def push_via_exec(local_path: str, remote_path: str | None = None) -> None:
    src = Path(local_path)
    remote = remote_path or src.name
    b64 = base64.b64encode(src.read_bytes()).decode("ascii")
    chunk_size = 2_000_000
    execute_code(f"open({remote!r}, 'wb').close()")
    for idx in range(0, len(b64), chunk_size):
        chunk = b64[idx : idx + chunk_size]
        execute_code(f"import base64\nwith open({remote!r}, 'ab') as f: f.write(base64.b64decode({chunk!r}))\n")
    print(f"[PUSH SUCCESS] {remote} written via websocket ({len(b64)} b64 chars)")


def push_repo_tarball(remote_dir: str = "/kaggle/working/FennecSeg") -> None:
    """Package clean repository files into an in-memory tar.gz and unpack on Kaggle."""
    include_paths = ("fennecseg", "training", "scripts", "configs", "pyproject.toml", "requirements.txt", "README.md")
    skip_names = {"__pycache__", ".kaggle_proxy_url", "url.txt", ".DS_Store"}

    buf = io.BytesIO()
    file_count = 0
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in include_paths:
            full = REPO_ROOT / rel
            if not full.exists():
                continue
            if full.is_file():
                tar.add(full, arcname=rel)
                file_count += 1
                continue
            for item in sorted(full.rglob("*")):
                if any(part in skip_names for part in item.parts) or item.suffix == ".pyc":
                    continue
                if item.is_file():
                    tar.add(item, arcname=str(item.relative_to(REPO_ROOT)))
                    file_count += 1

    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    remote_tar = f"{remote_dir.rstrip('/')}/.fennecseg_sync.tar.gz"
    execute_code(f"import os\nos.makedirs({remote_dir!r}, exist_ok=True)\nopen({remote_tar!r}, 'wb').close()", print_stream=False)
    for idx in range(0, len(b64), 1_500_000):
        chunk = b64[idx : idx + 1_500_000]
        execute_code(
            f"import base64\nwith open({remote_tar!r}, 'ab') as f: f.write(base64.b64decode({chunk!r}))\n",
            print_stream=False,
        )
    execute_code(
        f"import os, tarfile\n"
        f"os.makedirs({remote_dir!r}, exist_ok=True)\n"
        f"with tarfile.open({remote_tar!r}, 'r:gz') as tf: tf.extractall({remote_dir!r})\n"
        f"os.remove({remote_tar!r})\n"
        f"print('[SYNC OK]', {remote_dir!r}, sorted(os.listdir({remote_dir!r})))\n"
    )
    print(f"[PUSH-REPO] Synced {file_count} files ({len(buf.getvalue()) / 1024:.1f} KB) -> {remote_dir}")


def send_kernel_heartbeat(tail_log: str | None = None, pid_file: str | None = None) -> str:
    """Execute a lightweight kernel heartbeat that keeps Kaggle active and optionally reports GPU/log status."""
    lines = [
        "import os, subprocess, time",
        "print(f'[HEARTBEAT] remote_utc={time.strftime(\"%Y-%m-%dT%H:%M:%SZ\", time.gmtime())}')",
        "try:",
        "    out = subprocess.check_output(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used,memory.total', '--format=csv,noheader'], text=True).strip()",
        "    print('[GPU]', ' | '.join(out.splitlines()))",
        "except Exception as exc:",
        "    print('[GPU] unavailable:', exc)",
    ]
    if pid_file:
        lines.extend(
            [
                f"pf = {pid_file!r}",
                "if os.path.isfile(pf):",
                "    pid = int(open(pf).read().strip())",
                "    alive = os.path.exists(f'/proc/{pid}')",
                "    print(f'[PROC] pid={pid} alive={alive}')",
            ]
        )
    if tail_log:
        lines.extend(
            [
                f"lf = {tail_log!r}",
                "if os.path.isfile(lf):",
                "    tail = open(lf, encoding='utf-8', errors='replace').read().splitlines()[-6:]",
                "    print('[LOG TAIL]\\n' + '\\n'.join(tail))",
            ]
        )
    return execute_code("\n".join(lines) + "\n", timeout=60.0, print_stream=True, keepalive_interval_sec=0)


@app.command("connect")
def cmd_connect(url: Annotated[str, typer.Argument(help="Kaggle Jupyter proxy URL.")]) -> None:
    cleaned = url.replace(":443/", "/")
    PROXY_FILE.parent.mkdir(parents=True, exist_ok=True)
    PROXY_FILE.write_text(cleaned + "\n", encoding="utf-8")
    print(f"[CONNECTED] Saved Kaggle proxy URL to {PROXY_FILE}\nURL: {cleaned}")


@app.command("ping")
@app.command("keepalive")
def cmd_keepalive(
    interval_sec: Annotated[int, typer.Argument(help="Ping interval in seconds (default 900s = 15 minutes).")] = DEFAULT_KEEPALIVE_INTERVAL_SEC,
    exec_heartbeat: Annotated[bool, typer.Option("--exec-heartbeat/--http-only", help="Also run a lightweight kernel heartbeat to reset Kaggle idle timer.")] = True,
    tail_log: Annotated[str | None, typer.Option("--tail-log", help="Optional remote log file to tail on every heartbeat.")] = None,
    pid_file: Annotated[str | None, typer.Option("--pid-file", help="Optional remote PID file to check on every heartbeat.")] = None,
    max_pings: Annotated[int | None, typer.Option("--max-pings", help="Optional cap on number of pings (default: run forever).")] = None,
) -> None:
    print(
        f"[KEEPALIVE] Starting 15-min ping loop every {interval_sec}s ({interval_sec / 60:.1f}m), "
        f"exec_heartbeat={exec_heartbeat}...",
        flush=True,
    )
    count = 0
    while max_pings is None or count < max_pings:
        count += 1
        now_str = time.strftime("%Y-%m-%d %H:%M:%S")
        try:
            status_code, active = ping_proxy_http(timeout=15.0)
            print(f"[{now_str}] Ping #{count} HTTP OK ({status_code}) - active={active}", flush=True)
            if exec_heartbeat:
                send_kernel_heartbeat(tail_log=tail_log, pid_file=pid_file)
        except Exception as exc:
            print(f"[{now_str}] Ping #{count} warning: {exc}", flush=True)
        if max_pings is not None and count >= max_pings:
            break
        time.sleep(interval_sec)


@app.command("exec")
def cmd_exec(
    code: Annotated[list[str], typer.Argument(help="Python code to run on remote kernel.")],
    timeout: Annotated[float, typer.Option("--timeout", help="Maximum execution wait seconds.")] = 1800.0,
) -> None:
    execute_code(" ".join(code), timeout=timeout)


@app.command("push")
def cmd_push(local: str, remote: Annotated[str | None, typer.Argument()] = None) -> None:
    push_via_exec(local, remote)


@app.command("push-repo")
def cmd_push_repo(
    remote_dir: Annotated[str, typer.Option("--remote-dir", help="Target directory on Kaggle.")] = "/kaggle/working/FennecSeg",
) -> None:
    push_repo_tarball(remote_dir=remote_dir)


@app.command("pull")
def cmd_pull(remote: str, local: Annotated[str | None, typer.Argument()] = None) -> None:
    pull_file(remote, local)


@app.command("status")
def cmd_status() -> None:
    send_kernel_heartbeat()


if __name__ == "__main__":
    app()
