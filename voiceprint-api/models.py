"""模型封裝。

- SpeakerVerifier：用 SpeechBrain 的預訓練 ECAPA-TDNN 抽聲紋向量、算 cosine。
- GenderDetector：用基頻 F0 中位數判讀性別（輕量、可解釋、不需大模型下載）。
                  要升級成學習式模型（audeering wav2vec2）請見 README 的「升級」段。
"""
import numpy as np
import librosa
import torch

import config


class SpeakerVerifier:
    """1:1 聲紋驗證。第一次初始化會從 HuggingFace 下載模型權重（約 80MB）。"""

    def __init__(self):
        # 延遲匯入，讓沒裝 speechbrain 時其他功能仍可載入
        try:
            from speechbrain.inference.speaker import SpeakerRecognition
        except ImportError:  # 舊版 speechbrain 的路徑
            from speechbrain.pretrained import SpeakerRecognition

        self.model = SpeakerRecognition.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=config.MODEL_CACHE_DIR,
            run_opts={"device": "cpu"},
        )

    def score(self, wav_a: np.ndarray, wav_b: np.ndarray) -> float:
        """回傳兩段聲音的 cosine 相似度（約 -1 ~ 1，越高越像同一人）。"""
        t_a = torch.from_numpy(wav_a).float().unsqueeze(0)  # [1, T]
        t_b = torch.from_numpy(wav_b).float().unsqueeze(0)
        score, _decision = self.model.verify_batch(t_a, t_b)
        return float(score.squeeze())

    def decide(self, score: float):
        """套用三檔門檻。"""
        if score >= config.VERIFY_ACCEPT_THRESHOLD:
            return "同一人", "accept"
        if score < config.VERIFY_REJECT_THRESHOLD:
            return "不同人", "reject"
        return "建議人工複核", "review"


class GenderDetector:
    """以基頻 F0 中位數判讀性別。"""

    def predict(self, wav: np.ndarray, sr: int):
        f0, _voiced_flag, _voiced_prob = librosa.pyin(
            wav, fmin=65, fmax=400, sr=sr
        )
        f0_valid = f0[~np.isnan(f0)]

        if f0_valid.size < 5:
            return {
                "label": "無法判定",
                "tone": "review",
                "median_f0": None,
                "confidence": 0.0,
                "note": "偵測不到穩定的人聲音高，請用更清楚的人聲重試",
            }

        median_f0 = float(np.median(f0_valid))

        if median_f0 >= config.GENDER_FEMALE_MIN_HZ:
            label, tone = "女", "accept"
        elif median_f0 <= config.GENDER_MALE_MAX_HZ:
            label, tone = "男", "accept"
        else:
            label, tone = "難以判定", "review"

        # 簡易信心：距離模糊地帶邊界越遠越有信心
        mid = (config.GENDER_FEMALE_MIN_HZ + config.GENDER_MALE_MAX_HZ) / 2
        half_band = (config.GENDER_FEMALE_MIN_HZ - config.GENDER_MALE_MAX_HZ) / 2
        if half_band > 0:
            confidence = min(1.0, abs(median_f0 - mid) / (half_band * 3))
        else:
            confidence = 0.5

        return {
            "label": label,
            "tone": tone,
            "median_f0": round(median_f0, 1),
            "confidence": round(float(confidence), 2),
            "note": "以基頻音高判讀；二分類在兒童或特殊音色上可能不準",
        }
