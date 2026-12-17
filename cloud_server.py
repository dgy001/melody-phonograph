"""HTTPS subpath adapter for the restored app; transcription stays unchanged."""
from pathlib import Path
import os
import shutil

from fastapi.responses import HTMLResponse, JSONResponse, Response
import app as melody

ROOT = Path(__file__).resolve().parent
BASE = os.environ.get("MELODY_BASE_PATH", "/melody").rstrip("/")
melody.RUNTIME = Path(os.environ.get("MELODY_RUNTIME", ROOT / "runtime"))
melody.RUNTIME.mkdir(parents=True, exist_ok=True)
application = melody.app

PAGE = (ROOT / "static/index.html").read_text().replace(
    '"/static/', f'"{BASE}/static/'
).replace(
    "?v=instruments-3", "?v=cloud-20261024-1"
).replace(
    "声音只在本机处理", "音频上传至服务器处理 · 转换后请及时保存 MIDI"
)
SCRIPT = (ROOT / "static/app.js").read_text().replace(
    "/api/", f"{BASE}/api/"
).replace(
    "/static/", f"{BASE}/static/"
).replace(
    "本机服务没有响应，请重新打开启动文件。", "服务暂时没有响应，请稍后重试。"
).replace(
    "本机服务没有连接上，请重新打开「启动旋律留声.command」。",
    "网络连接中断，请检查网络后重试。"
)


@application.middleware("http")
async def cloud_delivery(request, call_next):
    if request.method in {"GET", "HEAD"} and request.url.path == "/":
        return HTMLResponse(PAGE, headers={"Cache-Control": "no-store"})
    if request.method in {"GET", "HEAD"} and request.url.path == "/static/app.js":
        return Response(SCRIPT, media_type="application/javascript", headers={"Cache-Control": "no-cache"})
    if request.method == "POST" and request.url.path == "/api/transcribe":
        melody.clean_old_jobs()
        with melody.lock:
            active = sum(job["status"] in {"queued", "processing"} for job in melody.jobs.values())
        # Reserve room for the original and all six full-quality WAV renders.
        if shutil.disk_usage(melody.RUNTIME).free < (384 + 320 * (active + 1)) * 1024**2:
            return JSONResponse({"detail": "服务器存储空间暂时不足，请稍后重试。"}, status_code=503)
    return await call_next(request)
