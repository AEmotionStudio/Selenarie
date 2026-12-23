"""Run one workflow on the project's own headless ComfyUI. Shared by the stages that use it.

The ComfyUI checkout and its Python environment live in ``stages/comfy``
(``scripts/setup-comfy.sh``). A stage starts the server on a free local port
for the length of its job, submits one workflow, and stops the server again so
GPU and system memory are fully released afterwards.

Needs ``aiohttp`` for live progress (it is one of ComfyUI's own requirements).
"""

from __future__ import annotations

import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from stagelib import Stage

STAGE_DIR = Path(__file__).resolve().parent / "comfy"
COMFY_DIR = STAGE_DIR / "ComfyUI"
MODEL_PATHS = STAGE_DIR / "extra_model_paths.yaml"


def find_model_path(folder: str, name: str) -> Path | None:
    """Where a model file is, in the first of the ComfyUI model folders that has it, or None."""
    for base in re.findall(r"^\s*base_path:\s*(.+?)\s*$", MODEL_PATHS.read_text(), flags=re.M):
        for path in sorted((Path(base) / folder).rglob(name)) if (Path(base) / folder).is_dir() else ():
            if path.is_file():
                return path
    return None


def find_model(folder: str, name: str) -> str | None:
    """Name ComfyUI knows a model file by (it may sit in a subfolder), or None when it is missing."""
    path = find_model_path(folder, name)
    if path is None:
        return None
    return str(path.relative_to(next(parent for parent in path.parents if parent.name == folder)))


def need_model(stage_name: str, folder: str, name: str, source: str) -> str:
    """Like find_model, but stops the stage with a plain message when the file is missing."""
    found = find_model(folder, name)
    if found is None:
        raise SystemExit(
            f"{stage_name}: {name} was not found in any {folder} folder. It is part of {source}; "
            "run `scripts/studio.sh models` to download it."
        )
    return found


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http(method: str, url: str, body: dict | None = None, timeout: float = 30.0) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read() or b"{}")


def describe_errors(payload: dict) -> str:
    lines = []
    error = payload.get("error")
    if error:
        lines.append(f"{error.get('type')}: {error.get('message')} {error.get('details', '')}".strip())
    for node_id, info in (payload.get("node_errors") or {}).items():
        for e in info.get("errors", []):
            lines.append(f"  node {node_id} ({info.get('class_type')}): {e.get('message')} {e.get('details', '')}".strip())
    return "\n".join(lines) or json.dumps(payload)[:2000]


class Comfy:
    """A private ComfyUI server with its own input, output, temp and user folders under ``work``."""

    def __init__(self, stage: Stage, work: Path, log_path: Path, python: str | None = None,
                 model_paths: Path | None = None, extra_args: list[str] | None = None) -> None:
        """``python`` is ComfyUI's own interpreter when the caller runs in another environment;
        ``model_paths`` replaces the project's model paths file, for a caller that adds folders to it;
        ``extra_args`` are further ComfyUI options."""
        if not (COMFY_DIR / "main.py").is_file():
            raise SystemExit(f"{stage.name}: ComfyUI is not installed; run scripts/setup-comfy.sh")
        self.stage = stage
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.dirs = {name: work / name for name in ("input", "output", "temp", "user")}
        for d in self.dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        self.log = open(log_path, "wb")
        self.process = subprocess.Popen(
            [
                python or sys.executable, str(COMFY_DIR / "main.py"),
                "--listen", "127.0.0.1", "--port", str(self.port), "--disable-auto-launch",
                "--extra-model-paths-config", str(model_paths or MODEL_PATHS),
                "--input-directory", str(self.dirs["input"]),
                "--output-directory", str(self.dirs["output"]),
                "--temp-directory", str(self.dirs["temp"]),
                "--user-directory", str(self.dirs["user"]),
                "--database-url", "sqlite:///:memory:",
                *(extra_args or []),
            ],
            cwd=COMFY_DIR, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True,
        )

    def wait_ready(self, seconds: float = 180.0) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise SystemExit(f"{self.stage.name}: ComfyUI exited during start-up (code {self.process.returncode}); see comfy.log")
            try:
                http("GET", f"{self.base}/system_stats", timeout=3.0)
                return
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                time.sleep(1.0)
        raise SystemExit(f"{self.stage.name}: ComfyUI did not start in time; see comfy.log")

    def stop(self) -> None:
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
                self.process.wait(timeout=20)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        self.log.close()

    def run(self, workflow: dict, labels: dict[str, str], weights: dict[str, float], timeout_minutes: int,
            expected_seconds: float = 120.0, part: tuple[float, float] = (0.0, 1.0)) -> dict:
        """Submit a workflow and wait for it, reporting live progress. Returns its history entry.

        ``part`` is the stretch of the stage's progress this workflow stands for, when it is one of several."""
        stage = self.stage
        client_id = uuid.uuid4().hex
        watcher = ProgressWatcher(stage, self.base, client_id, workflow, labels, weights, part)
        watcher.start()
        watcher.connected.wait(timeout=10)
        try:
            try:
                submitted = http("POST", f"{self.base}/prompt", {"prompt": workflow, "client_id": client_id})
            except urllib.error.HTTPError as error:
                raise SystemExit(f"{stage.name}: ComfyUI rejected the workflow:\n" + describe_errors(json.loads(error.read() or b"{}")))
            if submitted.get("node_errors"):
                raise SystemExit(f"{stage.name}: ComfyUI rejected the workflow:\n" + describe_errors(submitted))
            prompt_id = submitted["prompt_id"]

            started = time.monotonic()
            deadline = started + 60 * timeout_minutes
            last_report = 0.0
            while True:
                if self.process.poll() is not None:
                    raise SystemExit(f"{stage.name}: ComfyUI stopped unexpectedly (code {self.process.returncode}); see comfy.log")
                try:
                    entry = http("GET", f"{self.base}/history/{prompt_id}").get(prompt_id)
                except (urllib.error.URLError, ConnectionError, TimeoutError):
                    entry = None  # busy with a long step; the time limit below still holds
                if entry:
                    status = entry.get("status", {})
                    if status.get("status_str") == "error" or not status.get("completed", True):
                        messages = [m for m in status.get("messages", []) if m and m[0] == "execution_error"]
                        info = messages[-1][1] if messages else {}
                        print(json.dumps(info or status, indent=2)[:6000], file=sys.stderr, flush=True)
                        reason = str(info.get("exception_message") or "see comfy.log").strip().splitlines()[0][:300]
                        if "out of memory" in reason.lower():
                            reason = "the graphics card ran out of memory. Was another program using it?"
                        raise SystemExit(f"{stage.name}: the {info.get('node_type', 'workflow')} step failed: {reason}")
                    return entry
                now = time.monotonic()
                if now > deadline:
                    raise SystemExit(f"{stage.name}: gave up after {timeout_minutes} minutes")
                if not watcher.is_alive() and now - last_report >= 15:
                    last_report = now
                    # Fallback when the live connection is lost: elapsed time against a rough expectation.
                    stage.progress("work", part[0] + (part[1] - part[0]) * min(0.9, 0.05 + (now - started) / expected_seconds), f"Working ({int(now - started)} s)")
                time.sleep(2.0)
        finally:
            watcher.stopped.set()


class ProgressWatcher(threading.Thread):
    """Follows ComfyUI's websocket and reports which node is running and how far along it is."""

    def __init__(self, stage: Stage, base: str, client_id: str, workflow: dict,
                 labels: dict[str, str], weights: dict[str, float], part: tuple[float, float] = (0.0, 1.0)) -> None:
        super().__init__(daemon=True)
        self.part = part
        self.stage = stage
        self.url = base.replace("http://", "ws://") + f"/ws?clientId={client_id}"
        self.labels = labels
        self.samplers = {n for n, spec in workflow.items()
                         if spec["class_type"] in ("KSampler", "KSamplerAdvanced", "SamplerCustomAdvanced")}
        self.weights = {}
        for node_id, spec in workflow.items():
            if node_id in weights:  # a weight for this one node, ahead of its type's
                self.weights[node_id] = weights[node_id]
            elif node_id in self.samplers:
                self.weights[node_id] = 3.0 * int(spec["inputs"].get("steps", 8))
            else:
                self.weights[node_id] = weights.get(spec["class_type"], 0.5)
        self.total = sum(self.weights.values()) or 1.0
        self.done: set[str] = set()
        self.current: str | None = None
        self.label = "Starting"
        self.connected = threading.Event()
        self.stopped = threading.Event()
        self._last: tuple[int, str] | None = None

    def run(self) -> None:
        import asyncio

        import aiohttp

        async def listen() -> None:
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(self.url, max_msg_size=0, heartbeat=30) as socket_:
                    self.connected.set()
                    async for message in socket_:
                        if self.stopped.is_set():
                            break
                        if message.type == aiohttp.WSMsgType.TEXT:
                            self.handle(json.loads(message.data))

        try:
            asyncio.run(listen())
        except Exception as error:  # progress is a nicety; never fail the stage over it
            if not self.stopped.is_set():
                self.stage.log(f"live progress stopped: {error}")

    def handle(self, event: dict) -> None:
        kind, data = event.get("type"), event.get("data") or {}
        part = 0.0
        if kind == "execution_cached":
            self.done.update(data.get("nodes") or [])
        elif kind == "executing":
            if self.current:
                self.done.add(self.current)
            self.current = data.get("node")
            if self.current in self.labels:
                self.label = self.labels[self.current]
        elif kind == "progress" and data.get("max"):
            part = min(1.0, data["value"] / data["max"])
            if data.get("node") in self.samplers and data["node"] in self.labels:
                self.label = f"{self.labels[data['node']]}: step {data['value']}/{data['max']}"
        else:
            return
        finished = sum(self.weights.get(n, 0.0) for n in self.done)
        running = self.weights.get(self.current or "", 0.0) * part
        fraction = self.part[0] + (self.part[1] - self.part[0]) * (0.05 + 0.9 * min(1.0, (finished + running) / self.total))
        key = (int(fraction * 100), self.label)
        if key != self._last:
            self._last = key
            self.stage.progress("work", round(fraction, 3), self.label)


def newest(folder: Path, prefix: str, suffix: str) -> Path | None:
    matches = sorted(folder.rglob(f"{prefix}*{suffix}"), key=lambda q: q.stat().st_mtime)
    return matches[-1] if matches else None
