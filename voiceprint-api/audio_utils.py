"""音檔前處理。

兩段上傳/錄音的音檔格式幾乎不會一致（瀏覽器錄音是 webm/opus、上傳可能是
wav/mp3/m4a），所以一律先用 ffmpeg 轉成 16kHz 單聲道 wav 再讀進來，
這是準確率的隱形殺手——格式或取樣率不一致會讓比對結果失真。
"""
import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf
import librosa

import config


def decode_to_array(input_path: str):
    """任意格式 → 16kHz 單聲道 float32 波形。需要系統已安裝 ffmpeg。"""
    fd, tmp_wav = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        cmd = [
            "ffmpeg", "-y", "-i", input_path,
            "-ac", "1", "-ar", str(config.TARGET_SR), "-f", "wav", tmp_wav,
        ]
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError("音檔解碼失敗，請確認檔案是有效音訊、且系統已安裝 ffmpeg。")
        wav, sr = sf.read(tmp_wav, dtype="float32")
    finally:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)

    if wav.ndim > 1:               # 保險：再壓一次成單聲道
        wav = wav.mean(axis=1)
    return wav.astype(np.float32), sr


def trim_and_check(wav: np.ndarray, sr: int):
    """去頭尾靜音，回傳 (處理後波形, 有效秒數, 是否通過檢查, 原因)。"""
    if wav.size == 0:
        return wav, 0.0, False, "音檔是空的"

    trimmed, _ = librosa.effects.trim(wav, top_db=config.SILENCE_TOP_DB)
    if trimmed.size == 0:
        return trimmed, 0.0, False, "整段都是靜音，偵測不到人聲"

    duration = trimmed.size / sr
    rms = float(np.sqrt(np.mean(trimmed ** 2)))

    if duration < config.MIN_SPEECH_SEC:
        return trimmed, duration, False, f"有效人聲只有 {duration:.1f} 秒，至少需要 {config.MIN_SPEECH_SEC:.0f} 秒"
    if rms < 0.005:
        return trimmed, duration, False, "音量太小，請靠近麥克風重錄"

    # 峰值正規化，避免不同錄音音量差距影響比對
    peak = float(np.max(np.abs(trimmed)))
    if peak > 0:
        trimmed = trimmed / peak * 0.95

    return trimmed, duration, True, "ok"
