# this is the file we're supposed to run this file always like the main.py and it is the server that opens up the model and loads it on the device then loads the server for you
import re
import tempfile
import threading
import uuid
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import AI
import Optimizer

VERSION = "0.1.0"
HOST, PORT = "127.0.0.1", 8765   # localhost only: nothing outside this computer can reach it
ROOT = Path(__file__).parent

ai = AI.Transcriber()
app = FastAPI(title="Stack-Clips", version=VERSION)


@app.get("/api/status")
def status():
    rt = ai.runtime
    return {"ready": ai.ready, "version": VERSION, "device": rt.label if rt else None,
            "model": AI.MODEL_ID, "info": Optimizer.model_info()}


@app.post("/api/transcribe")
def transcribe(file: UploadFile = File(...), language: str = Form("auto"),
               denoise: bool = Form(True), fillers: bool = Form(True), silence: bool = Form(True)):
    job_id = uuid.uuid4().hex
    suffix = Path(file.filename or "audio").suffix or ".bin"
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / f"upload{suffix}"
        src.write_bytes(file.file.read())
        try:
            return ai.transcribe(src, job_id, language, denoise, fillers, silence)
        except RuntimeError as e:
            raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/audio/{job_id}")
def audio(job_id: str):
    path = AI.OUTPUT_DIR / f"{job_id}.wav"
    if not re.fullmatch(r"[0-9a-f]{32}", job_id) or not path.exists():
        raise HTTPException(status_code=404, detail="Audio not found.")
    return FileResponse(path, media_type="audio/wav", filename="stack-clips-clean.wav")


app.mount("/", StaticFiles(directory=ROOT / "Static", html=True), name="static")


if __name__ == "__main__":
    ai.load()   # load the model on this device first, then start the server
    threading.Timer(1.0, lambda: webbrowser.open(f"http://{HOST}:{PORT}")).start()
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
