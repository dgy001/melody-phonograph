from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import logging
import shutil
import subprocess
import threading
import time
import uuid
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from engine import ROOT, INSTRUMENTS, decode_audio, transcribe, instrument_asset

app = FastAPI(title="旋律留声", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=ROOT/"static"), name="static")
RUNTIME = ROOT/"runtime"
RUNTIME.mkdir(exist_ok=True)
pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="melody")
jobs: dict[str, dict] = {}
lock = threading.RLock()
MAX_BYTES = 60*1024*1024


@app.middleware("http")
async def local_only(request: Request, call_next):
    # The service binds only to loopback. Reject browser cross-origin writes too.
    origin = request.headers.get("origin")
    host = request.headers.get("host", "")
    if request.method not in {"GET", "HEAD"} and origin and origin not in {f"http://{host}", f"https://{host}"}:
        from fastapi.responses import JSONResponse
        return JSONResponse({"detail": "请在本机页面操作。"}, status_code=403)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


def clean_old_jobs():
    now = time.time()
    with lock:
        expired = [i for i,j in jobs.items() if now-j["created"] > 7200 and j["status"] in {"done", "error"}]
        for i in expired:
            jobs.pop(i)
            shutil.rmtree(RUNTIME/i, ignore_errors=True)
    # Recover disk space from previous server runs, preserving recent outputs.
    for directory in RUNTIME.iterdir():
        if directory.is_dir() and directory.name not in jobs and now-directory.stat().st_mtime > 7200:
            shutil.rmtree(directory, ignore_errors=True)


def run_job(job_id: str):
    directory = RUNTIME/job_id
    def progress(value, message):
        with lock:
            jobs[job_id].update(progress=value, message=message)
    try:
        with lock:
            jobs[job_id]["status"] = "processing"
        progress(.06, "正在读取音频…")
        y = decode_audio(directory/"input.audio")
        result = transcribe(y, directory, progress=progress)
        # Keep the comparison recording at normal playback bandwidth and retain
        # stereo; the 16 kHz mono signal is used only for pitch analysis.
        subprocess.run([
            "ffmpeg", "-v", "error", "-nostdin", "-y", "-protocol_whitelist", "file,pipe",
            "-i", str(directory/"input.audio"), "-vn", "-t", "180", "-ar", "44100",
            "-ac", "2", "-c:a", "pcm_s16le", str(directory/"source.wav")
        ], check=True, capture_output=True, timeout=45)
        with lock:
            jobs[job_id].update(status="done", progress=1., message="转换完成", result=result)
        (directory/"result.json").write_text(json.dumps(result, ensure_ascii=False))
    except ValueError as exc:
        with lock:
            jobs[job_id].update(status="error", message=str(exc))
    except Exception:
        logging.exception("Transcription failed for %s", job_id)
        with lock:
            jobs[job_id].update(status="error", message="这次转换没有完成，请重试或换一段录音。")


@app.get("/")
def index():
    return FileResponse(ROOT/"static/index.html")


@app.get("/api/health")
def health():
    return {"ok": True, "app": "melody-midi", "max_seconds": 180}


@app.post("/api/transcribe")
async def create_job(file: UploadFile = File(...)):
    clean_old_jobs()
    with lock:
        if sum(j["status"] in {"queued", "processing"} for j in jobs.values()) >= 3:
            raise HTTPException(429, "正在处理录音，请稍后再试。")
        job_id = uuid.uuid4().hex
        name = Path(file.filename or "录音").name
        jobs[job_id] = {"id":job_id, "name":name, "status":"queued", "progress":0., "message":"等待转换…", "created":time.time()}
    directory = RUNTIME/job_id
    directory.mkdir()
    size = 0
    try:
        with (directory/"input.audio").open("wb") as target:
            while chunk := await file.read(1024*1024):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, "文件超过 60 MB，请先截取需要的片段。")
                target.write(chunk)
        if not size:
            raise HTTPException(400, "这个文件是空的，请重新选择。")
    except Exception:
        with lock: jobs.pop(job_id, None)
        shutil.rmtree(directory, ignore_errors=True)
        raise
    finally:
        await file.close()
    pool.submit(run_job, job_id)
    return {"id":job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with lock:
        if job_id not in jobs:
            raise HTTPException(404, "这段录音已过期，请重新导入。")
        return dict(jobs[job_id])


@app.get("/api/jobs/{job_id}/{asset}")
def asset(job_id: str, asset: str, instrument: Literal["piano", "guitar", "violin"] = "piano"):
    allowed = {"source.wav", "preview.wav", "notes-preview.wav", "melody.mid", "notes.mid"}
    with lock:
        job = jobs.get(job_id)
        if not job or job["status"] != "done" or asset not in allowed:
            raise HTTPException(404, "文件还没有准备好。")
        filename = Path(job["name"]).stem[:80] or "melody"
    media_type = "audio/midi" if asset.endswith(".mid") else "audio/wav"
    download = f"{filename}{'-notes' if asset == 'notes.mid' else ''}-{INSTRUMENTS[instrument][1]}.mid" if asset.endswith(".mid") else None
    return FileResponse(RUNTIME/job_id/instrument_asset(asset, instrument), media_type=media_type, filename=download)


@app.get("/api/demo")
def demo():
    return FileResponse(ROOT/"static/demo.wav", media_type="audio/wav")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")
