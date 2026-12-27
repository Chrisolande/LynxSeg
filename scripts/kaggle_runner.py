#!/usr/bin/env python3
"""Remote Kaggle Jupyter kernel runner backed by httpx, websocket-client, and Typer."""

from __future__ import annotations

import base64
import json
import os
import re
import sys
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
PROXY_FILE = HOME_PROXY if HOME_PROXY.exists() else Path(__file__).resolve().parent / ".kaggle_proxy_url"
KAGGLE_ORIGIN = "https://kkb-production.jupyter-proxy.kaggle.net"

app = typer.Typer(help="Execute code and sync files with a remote Kaggle Jupyter proxy.")


def load_proxy_url() -> str:
    if env_url := os.environ.get("KAGGLE_PROXY_URL"):
        return env_url.replace(":443/", "/")
    for path in (URL_TXT, PROXY_FILE):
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
            print(f"[PROXY AUTO-HEAL] Updating PROXY_URL -> {new_url}")
            PROXY_URL = new_url
            try:
                URL_TXT.write_text(new_url + "\n", encoding="utf-8")
            except OSError:
                pass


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


def execute_code(code: str, timeout: float = 1800.0, print_stream: bool = True, max_retries: int = 3) -> str:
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

    output_chunks: list[str] = []
    start_time = time.time()
    ws.settimeout(5.0)
    try:
        while time.time() - start_time < timeout:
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


@app.command("connect")
def cmd_connect(url: Annotated[str, typer.Argument(help="Kaggle Jupyter proxy URL.")]) -> None:
    cleaned = url.replace(":443/", "/")
    PROXY_FILE.parent.mkdir(parents=True, exist_ok=True)
    PROXY_FILE.write_text(cleaned + "\n", encoding="utf-8")
    print(f"[CONNECTED] Saved Kaggle proxy URL to {PROXY_FILE}\nURL: {cleaned}")


@app.command("ping")
@app.command("keepalive")
def cmd_keepalive(interval_sec: Annotated[int, typer.Argument()] = 600) -> None:
    print(f"[KEEPALIVE] Starting ping loop every {interval_sec}s (~{interval_sec // 60}m)...", flush=True)
    with make_client(timeout=15.0) as client:
        while True:
            now_str = time.strftime("%Y-%m-%d %H:%M:%S")
            try:
                resp = client.get(f"{PROXY_URL}/api/sessions")
                data = resp.json()
                print(f"[{now_str}] Ping OK ({resp.status_code}) - Active sessions: {len(data) if isinstance(data, list) else 0}", flush=True)
            except Exception as exc:
                print(f"[{now_str}] Ping warning: {exc}", flush=True)
            time.sleep(interval_sec)


@app.command("exec")
def cmd_exec(code: Annotated[list[str], typer.Argument(help="Python code to run on remote kernel.")]) -> None:
    execute_code(" ".join(code))


@app.command("push")
def cmd_push(local: str, remote: Annotated[str | None, typer.Argument()] = None) -> None:
    push_via_exec(local, remote)


@app.command("pull")
def cmd_pull(remote: str, local: Annotated[str | None, typer.Argument()] = None) -> None:
    pull_file(remote, local)


@app.command("status")
def cmd_status() -> None:
    execute_code("import sys, os\nprint('Python:', sys.version.split()[0])\nprint('Working Dir:', os.listdir('.'))")


if __name__ == "__main__":
    app()
