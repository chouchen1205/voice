"""聲紋核身 API（純後端）。

啟動：
    uvicorn app:app --host 0.0.0.0 --port 8000

啟動後可用以下方式測試：
    - 互動式文件（可直接上傳音檔測試）： http://localhost:8000/docs
    - curl：見 README
"""
import os
import tempfile
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse

import config
import audio_utils
from models import SpeakerVerifier, GenderDetector

STATE = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("正在載入聲紋模型（第一次會下載權重，請稍候）...")
    STATE["verifier"] = SpeakerVerifier()
    STATE["gender"] = GenderDetector()
    print("模型就緒，API 啟動完成。")
    yield
    STATE.clear()


app = FastAPI(
    title="聲紋核身 API",
    description="兩個端點：/api/verify 比對兩段音檔是否同一人；/api/gender 判讀性別。",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def health():
    """健康檢查。回傳模型是否已就緒。"""
    return {
        "service": "voiceprint-api",
        "status": "ready" if STATE.get("verifier") else "loading",
        "endpoints": ["/api/verify", "/api/gender"],
        "docs": "/docs",
    }


async def _save_upload(upload: UploadFile) -> str:
    suffix = os.path.splitext(upload.filename or "")[1] or ".bin"
    fd, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as f:
        f.write(await upload.read())
    return path


def _load_clean(path: str):
    """解碼 + 去靜音 + 檢查。回傳 (波形, 秒數) 或丟出帶中文訊息的錯誤。"""
    wav, sr = audio_utils.decode_to_array(path)
    trimmed, dur, ok, reason = audio_utils.trim_and_check(wav, sr)
    if not ok:
        raise ValueError(reason)
    return trimmed, dur


@app.post("/api/verify")
async def verify(file_a: UploadFile = File(...), file_b: UploadFile = File(...)):
    """比對兩段音檔是否為同一人。輸入兩個音檔，回傳相似度分數與三檔判定。"""
    paths = []
    try:
        pa = await _save_upload(file_a); paths.append(pa)
        pb = await _save_upload(file_b); paths.append(pb)

        wav_a, dur_a = _load_clean(pa)
        wav_b, dur_b = _load_clean(pb)

        score = STATE["verifier"].score(wav_a, wav_b)
        label, tone = STATE["verifier"].decide(score)

        return {
            "ok": True,
            "score": round(score, 4),
            "label": label,                 # 同一人 / 建議人工複核 / 不同人
            "tone": tone,                   # accept / review / reject
            "accept_threshold": config.VERIFY_ACCEPT_THRESHOLD,
            "reject_threshold": config.VERIFY_REJECT_THRESHOLD,
            "duration_a": round(dur_a, 1),
            "duration_b": round(dur_b, 1),
        }
    except ValueError as e:
        return JSONResponse(status_code=400, content={"ok": False, "error": str(e)})
    except Exception as e:
        return JSONResponse(status_code=500, content={"ok": False, "error": f"處理失敗：{e}"})
    finally:
        for p in paths:
            if os.path.exists(p):
                os.remove(p)


@app.post("/api/gender")
async def gender(file: UploadFile = File(...)):
    """判讀單一音檔為男聲或女聲。"""
    path = None
    try:
        path = await _save_upload(file)
        wav, dur = _load_clean(path)
        result = STATE["gender"].predict(wav, config.TARGET_SR)
        result["ok"] = True
        result["duration"] = round(dur, 1)
        return result
    except ValueError as e:
        return JSONResponse(status_code=400, content={"ok": False, "error": str(e)})
    except Exception as e:
        return JSONResponse(status_code=500, content={"ok": False, "error": f"處理失敗：{e}"})
    finally:
        if path and os.path.exists(path):
            os.remove(path)
