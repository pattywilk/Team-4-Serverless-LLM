# src/vllm/adapter_server.py
"""
vLLM Worker Adapter

A thin FastAPI layer that (optionally) launches a local vLLM OpenAI-compatible
server and exposes simple health/utility endpoints for the worker process.

Features
- Env-configured (container-friendly) setup.
- Optional child process management for vLLM (spawn/monitor/terminate).
- Health endpoints used by coordinators/sidecars.
- Simple "load_model" warm-up endpoint (drives a trivial completion).
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import List, Optional

import requests
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# -----------------------------------------------------------------------------
# Configurations 
# -----------------------------------------------------------------------------
VLLM_MODEL = os.getenv("VLLM_MODEL", "facebook/opt-125m")
VLLM_HOST = os.getenv("VLLM_HOST", "0.0.0.0")
VLLM_PORT = int(os.getenv("VLLM_PORT", "8000"))

VLLM_TENSOR_PARALLEL = int(os.getenv("VLLM_TENSOR_PARALLEL", "1"))
VLLM_GPU_MEM_UTIL = os.getenv("VLLM_GPU_MEM_UTIL", "0.9")
VLLM_TRUST_REMOTE_CODE = os.getenv("VLLM_TRUST_REMOTE_CODE", "true").lower() == "true"
VLLM_EXTRA_ARGS = os.getenv("VLLM_EXTRA_ARGS", "[]")  # JSON list of extra args
try:
    VLLM_EXTRA_ARGS_LIST: List[str] = json.loads(VLLM_EXTRA_ARGS)
    if not isinstance(VLLM_EXTRA_ARGS_LIST, list):
        raise ValueError("VLLM_EXTRA_ARGS must be a JSON list of strings.")
except Exception:
    VLLM_EXTRA_ARGS_LIST = []

ADAPTER_HOST = os.getenv("ADAPTER_HOST", "0.0.0.0")
ADAPTER_PORT = int(os.getenv("ADAPTER_PORT", "8343"))
EXTERNAL_VLLM = os.getenv("VLLM_EXTERNAL_SERVER", "false").lower() == "true"

_PREWARM_RAW = os.getenv("VLLM_PREWARM_PROMPTS", '["Hello"]')
try:
    PREWARM_PROMPTS: List[str] = json.loads(_PREWARM_RAW)
    if not isinstance(PREWARM_PROMPTS, list):
        raise ValueError
except Exception:
    PREWARM_PROMPTS = ["Hello"]

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_FORMAT = os.getenv(
    "LOG_FORMAT",
    "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


logging.basicConfig(level=getattr(logging, LOG_LEVEL, logging.INFO),
                    format=LOG_FORMAT,
                    stream=sys.stdout)
logger = logging.getLogger("vllm-adapter")


VLLM_BASE = f"http://{'127.0.0.1' if VLLM_HOST == '0.0.0.0' else VLLM_HOST}:{VLLM_PORT}"
_VLLM_PROC: Optional[subprocess.Popen[str]] = None
_SPAWN_LOCK = threading.Lock()

app = FastAPI(title="vLLM Worker Adapter", version="1.0.0")


def _is_listening(host: str, port: int, timeout: float = 0.3) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _spawn_vllm_if_needed() -> None:
    """Launch a local vLLM server unless EXTERNAL_VLLM=true."""
    global _VLLM_PROC
    if EXTERNAL_VLLM:
        logger.info("EXTERNAL_VLLM=true; not spawning local vLLM process.")
        return

    with _SPAWN_LOCK:
        if _VLLM_PROC and _VLLM_PROC.poll() is None:
            logger.debug("vLLM process already running.")
            return

        cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--host", VLLM_HOST,
            "--port", str(VLLM_PORT),
            "--model", VLLM_MODEL,
            "--tensor-parallel-size", str(VLLM_TENSOR_PARALLEL),
            "--gpu-memory-utilization", str(VLLM_GPU_MEM_UTIL),
        ]
        if VLLM_TRUST_REMOTE_CODE:
            cmd.append("--trust-remote-code")
        if VLLM_EXTRA_ARGS_LIST:
            cmd.extend(VLLM_EXTRA_ARGS_LIST)

        logger.info("Starting vLLM process: %s", " ".join(cmd))
        _VLLM_PROC = subprocess.Popen(
            cmd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=os.environ.copy(),
            bufsize=1,
        )

        # Pipe child logs to adapter logger
        def _pipe_stdout() -> None:
            assert _VLLM_PROC is not None and _VLLM_PROC.stdout is not None
            for line in _VLLM_PROC.stdout:
                logger.info("[vllm] %s", line.rstrip())

        threading.Thread(target=_pipe_stdout, daemon=True).start()


def _wait_until_vllm_ready(timeout_sec: int = 180) -> bool:
    """Wait for TCP + /v1/models to respond OK."""
    # Wait for socket
    deadline = time.time() + timeout_sec
    target_host = "127.0.0.1" if VLLM_HOST == "0.0.0.0" else VLLM_HOST
    while time.time() < deadline:
        if _is_listening(target_host, VLLM_PORT):
            break
        time.sleep(0.25)
    else:
        logger.error("Timed out waiting for vLLM TCP port %s:%s", target_host, VLLM_PORT)
        return False

    # Wait for HTTP readiness
    url = f"{VLLM_BASE}/v1/models"
    while time.time() < deadline:
        try:
            r = requests.get(url, timeout=1.5)
            if r.status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(0.5)

    logger.error("Timed out waiting for vLLM HTTP readiness at %s", url)
    return False


def _prewarm_once() -> None:
    """Send a tiny completion to bring the model online."""
    if not PREWARM_PROMPTS:
        return

    url = f"{VLLM_BASE}/v1/chat/completions"
    payload = {
        "model": VLLM_MODEL,
        "messages": [{"role": "user", "content": PREWARM_PROMPTS[0]}],
        "max_tokens": 1,
        "temperature": 0.0,
    }
    try:
        requests.post(url, json=payload, timeout=15)
        logger.info("Prewarm request sent.")
    except requests.RequestException as e:
        logger.warning("Prewarm failed: %s", e)


def _graceful_shutdown(*_args) -> None:
    """Terminate child vLLM process if we spawned it."""
    global _VLLM_PROC
    if _VLLM_PROC and _VLLM_PROC.poll() is None:
        try:
            logger.info("Terminating vLLM process...")
            _VLLM_PROC.terminate()
            try:
                _VLLM_PROC.wait(timeout=8)
            except subprocess.TimeoutExpired:
                logger.warning("vLLM did not exit in time; killing...")
                _VLLM_PROC.kill()
        except Exception as e:
            logger.warning("Error during vLLM shutdown: %s", e)


atexit.register(_graceful_shutdown)
signal.signal(signal.SIGTERM, _graceful_shutdown)
signal.signal(signal.SIGINT, _graceful_shutdown)


class LoadReq(BaseModel):
    model: Optional[str] = None
    prompt: str = "Hello"
    max_tokens: int = 1


@app.get("/healthz")
def healthz():
    """Adapter + vLLM health."""
    detail = {"adapter": "ok", "vllm": "down"}
    try:
        r = requests.get(f"{VLLM_BASE}/v1/models", timeout=1.5)
        detail["vllm"] = "ok" if r.status_code == 200 else f"http_{r.status_code}"
        if r.status_code != 200:
            raise HTTPException(status_code=503, detail=detail)
        return detail
    except requests.RequestException as e:
        detail["vllm"] = f"error:{e.__class__.__name__}"
        raise HTTPException(status_code=503, detail=detail)


@app.get("/vllm/health")
def vllm_health():
    """Direct pass-through check against vLLM /v1/models."""
    try:
        r = requests.get(f"{VLLM_BASE}/v1/models", timeout=1.5)
        body = None
        try:
            body = r.json() if r.ok else None
        except Exception:
            body = None
        return {"ok": r.ok, "status": r.status_code, "body": body}
    except requests.RequestException as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.post("/load_model")
def load_model(req: LoadReq):
    """
    Send a trivial completion to ensure the target model is loaded ("warmed").
    This does not persist any state in the adapter; it drives vLLM to load.
    """
    target = req.model or VLLM_MODEL
    url = f"{VLLM_BASE}/v1/chat/completions"
    payload = {
        "model": target,
        "messages": [{"role": "user", "content": req.prompt}],
        "max_tokens": max(1, int(req.max_tokens)),
        "temperature": 0.0,
    }
    try:
        r = requests.post(url, json=payload, timeout=30)
        if r.ok:
            return {"loaded": True, "model": target}
        raise HTTPException(status_code=502, detail={"upstream_status": r.status_code, "body": r.text})
    except requests.RequestException as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/state")
def state():
    """Minimal adapter state snapshot (useful for debugging)."""
    spawned = _VLLM_PROC is not None and _VLLM_PROC.poll() is None
    return {
        "adapter": {
            "host": ADAPTER_HOST,
            "port": ADAPTER_PORT,
            "log_level": LOG_LEVEL,
        },
        "vllm": {
            "external": EXTERNAL_VLLM,
            "spawned": spawned,
            "base_url": VLLM_BASE,
            "model": VLLM_MODEL,
            "tensor_parallel": VLLM_TENSOR_PARALLEL,
            "gpu_mem_util": VLLM_GPU_MEM_UTIL,
            "trust_remote_code": VLLM_TRUST_REMOTE_CODE,
            "extra_args": VLLM_EXTRA_ARGS_LIST,
        },
    }


def main() -> None:
    if not EXTERNAL_VLLM:
        _spawn_vllm_if_needed()
        if not _wait_until_vllm_ready(timeout_sec=180):
            logger.error("vLLM did not become healthy; exiting.")
            sys.exit(1)
        _prewarm_once()
    else:
        # If external, still verify we can reach it (best-effort).
        if not _wait_until_vllm_ready(timeout_sec=15):
            logger.warning("External vLLM not responding yet; continuing anyway.")

    logger.info("Adapter listening on %s:%d (model=%s)", ADAPTER_HOST, ADAPTER_PORT, VLLM_MODEL)
    uvicorn.run(app, host=ADAPTER_HOST, port=ADAPTER_PORT)


if __name__ == "__main__":
    main()
