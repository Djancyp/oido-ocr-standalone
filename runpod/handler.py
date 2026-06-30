"""RunPod serverless (queue) handler for oido-ocr.

oido-ocr is a plain HTTP server, not a RunPod worker, so this wraps it: on cold
start it launches the oido-ocr binary, waits for the model to finish loading
(/healthz only answers once it's ready), then proxies each job to POST /v1/ocr.

Job input (one of image/pdf/file required):
  {"input": {
     "image":   "<base64>",        # image bytes (png/jpg/...)
     "pdf":     "<base64>",        # OR pdf bytes
     "file":    "<base64>",        # OR generic bytes (server sniffs type)
     "filename":"page.png",        # optional, helps format detection
     "prompt":  "Extract all text" # optional
  }}

Returns: {"text": "<ocr text>", "raw": <full OpenAI-shaped response>}
"""

import base64
import os
import subprocess
import time

import requests
import runpod

OCR_ADDR = os.getenv("ADDR", ":8080").lstrip(":")
BASE_URL = f"http://127.0.0.1:{OCR_ADDR.split(':')[-1]}"
HEALTH_URL = f"{BASE_URL}/healthz"
OCR_URL = f"{BASE_URL}/v1/ocr"

# First boot downloads llama.cpp libs + the GGUF model; allow generous time.
BOOT_TIMEOUT = int(os.getenv("OCR_BOOT_TIMEOUT", "1800"))  # seconds
REQ_TIMEOUT = int(os.getenv("OCR_REQ_TIMEOUT", "1800"))


def _start_server() -> subprocess.Popen:
    """Launch oido-ocr once and block until /healthz reports ready."""
    proc = subprocess.Popen(["oido-ocr"])  # config via env (KRONK_MODEL, etc.)
    deadline = time.time() + BOOT_TIMEOUT
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"oido-ocr exited during boot (code {proc.returncode})")
        try:
            if requests.get(HEALTH_URL, timeout=5).status_code == 200:
                print("oido-ocr ready", flush=True)
                return proc
        except requests.RequestException:
            pass
        time.sleep(2)
    raise RuntimeError("oido-ocr did not become ready within OCR_BOOT_TIMEOUT")


# Boot once per worker (module import happens once before jobs are served).
_server = _start_server()


def _decode(inp: dict) -> tuple[bytes, str]:
    """Return (bytes, filename) from the job input."""
    if inp.get("pdf"):
        return base64.b64decode(inp["pdf"]), inp.get("filename", "input.pdf")
    if inp.get("image"):
        return base64.b64decode(inp["image"]), inp.get("filename", "input.png")
    if inp.get("file"):
        return base64.b64decode(inp["file"]), inp.get("filename", "input")
    raise ValueError('input must include one of "image", "pdf", or "file" (base64)')


def handler(job: dict) -> dict:
    inp = job.get("input") or {}
    try:
        data, filename = _decode(inp)
    except (ValueError, base64.binascii.Error) as e:
        return {"error": f"bad input: {e}"}

    files = {"file": (filename, data)}
    form = {}
    if inp.get("prompt"):
        form["prompt"] = inp["prompt"]

    try:
        resp = requests.post(OCR_URL, files=files, data=form, timeout=REQ_TIMEOUT)
    except requests.RequestException as e:
        return {"error": f"ocr request failed: {e}"}

    if resp.status_code != 200:
        return {"error": f"ocr HTTP {resp.status_code}: {resp.text[:500]}"}

    try:
        body = resp.json()
        text = body["choices"][0]["message"]["content"]
        return {"text": text, "raw": body}
    except (ValueError, KeyError, IndexError):
        # Non-JSON or unexpected shape — return raw text.
        return {"text": resp.text}


runpod.serverless.start({"handler": handler})
