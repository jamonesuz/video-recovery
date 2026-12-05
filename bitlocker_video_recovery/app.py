from __future__ import annotations

import os
import sys
BASE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
import shutil
import tempfile
import uuid
from typing import List, Optional

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from recovery_engine import (
    CodecProfile,
    RecoveryConfig,
    analyze_reference_file,
    recover_video_file,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
WORK_DIR = os.path.join(tempfile.gettempdir(), "bitlocker_video_recovery_sessions")
os.makedirs(WORK_DIR, exist_ok=True)

app = FastAPI(title="BitLocker Video Recovery Studio", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class AnalyzePathRequest(BaseModel):
    file_path: str


class RecoverBatchRequest(BaseModel):
    reference_path: str
    damaged_paths: List[str]
    output_dir: Optional[str] = None
    block_size: int = 65536
    entropy_threshold: float = 7.92
    profile: str = "auto"


@app.get("/", response_class=HTMLResponse)
def index():
    index_path = os.path.join(STATIC_DIR, "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.post("/api/analyze-reference-path")
def api_analyze_reference_path(req: AnalyzePathRequest):
    try:
        analysis = analyze_reference_file(req.file_path.strip())
        return {"ok": True, "analysis": analysis.to_dict()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/upload-reference")
async def api_upload_reference(file: UploadFile = File(...)):
    session_dir = os.path.join(WORK_DIR, f"ref_{uuid.uuid4().hex[:8]}")
    os.makedirs(session_dir, exist_ok=True)
    safe_name = os.path.basename(file.filename or "reference.mov")
    dest = os.path.join(session_dir, safe_name)
    with open(dest, "wb") as out:
        shutil.copyfileobj(file.file, out)
    try:
        analysis = analyze_reference_file(dest)
        return {"ok": True, "analysis": analysis.to_dict()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/upload-damaged")
async def api_upload_damaged(files: List[UploadFile] = File(...)):
    session_dir = os.path.join(WORK_DIR, f"dmg_{uuid.uuid4().hex[:8]}")
    os.makedirs(session_dir, exist_ok=True)
    saved = []
    for f in files:
        safe_name = os.path.basename(f.filename or "damaged.bin")
        dest = os.path.join(session_dir, safe_name)
        with open(dest, "wb") as out:
            shutil.copyfileobj(f.file, out)
        saved.append({"name": safe_name, "path": dest, "size": os.path.getsize(dest)})
    return {"ok": True, "files": saved}


@app.post("/api/recover")
def api_recover(req: RecoverBatchRequest):
    if not req.damaged_paths:
        raise HTTPException(status_code=400, detail="Не указаны повреждённые файлы.")

    try:
        ref_analysis = analyze_reference_file(req.reference_path.strip())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Ошибка анализа референса: {exc}")

    out_dir = (
        req.output_dir.strip()
        if req.output_dir and req.output_dir.strip()
        else os.path.join(WORK_DIR, f"out_{uuid.uuid4().hex[:8]}")
    )
    os.makedirs(out_dir, exist_ok=True)

    try:
        profile_enum = CodecProfile(req.profile.lower())
    except ValueError:
        profile_enum = CodecProfile.AUTO

    cfg = RecoveryConfig(
        block_size=req.block_size,
        entropy_threshold=req.entropy_threshold,
        profile=profile_enum,
    )

    results = []
    for dpath in req.damaged_paths:
        res = recover_video_file(dpath.strip(), ref_analysis, out_dir, cfg)
        results.append(res.to_dict())

    return {
        "ok": True,
        "reference": ref_analysis.to_dict(),
        "output_dir": out_dir,
        "results": results,
    }


@app.get("/api/download")
def api_download(path: str):
    abs_path = os.path.abspath(path)
    if not os.path.isfile(abs_path):
        raise HTTPException(status_code=404, detail="Файл не найден.")
    return FileResponse(
        abs_path,
        filename=os.path.basename(abs_path),
        media_type="application/octet-stream",
    )


if __name__ == "__main__":
    import threading
    import webbrowser

    threading.Timer(1.2, lambda: webbrowser.open("http://127.0.0.1:8000")).start()
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)
