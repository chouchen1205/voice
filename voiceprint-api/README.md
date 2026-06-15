# 聲紋核身 API（純後端）

一個 FastAPI 服務，把音檔丟進去取得 JSON 結果。兩個端點：

- `POST /api/verify`：比對**兩段音檔**是否為同一人，回傳相似度分數與三檔判定。
- `POST /api/gender`：判讀**一段音檔**為男聲或女聲。

模型：聲紋用 SpeechBrain ECAPA-TDNN；性別用基頻 F0 音高法（與原專案相同）。

---

## 一、環境需求

- Python 3.10 以上
- **ffmpeg**（音檔解碼用，必裝）
  - Windows：到 ffmpeg.org 下載，解壓後把 `bin` 加進系統 PATH
  - macOS：`brew install ffmpeg`
  - Ubuntu：`sudo apt install ffmpeg`

## 二、安裝與啟動

```bash
cd voiceprint-api
python -m venv venv
# Windows: venv\Scripts\activate
source venv/bin/activate

pip install -r requirements.txt

# 啟動（第一次會自動下載聲紋模型權重約 80MB）
uvicorn app:app --host 0.0.0.0 --port 8000
```

看到「模型就緒，API 啟動完成」就可以打 API 了。

## 三、最快的測試方式：互動式文件

開瀏覽器到 **`http://localhost:8000/docs`**，FastAPI 內建的 Swagger UI 可以直接點 `Try it out`、上傳音檔、看回傳，不用寫任何程式。

## 四、API 規格

### `GET /`　健康檢查
```json
{ "service": "voiceprint-api", "status": "ready", "endpoints": ["/api/verify", "/api/gender"], "docs": "/docs" }
```

### `POST /api/verify`　聲紋核身（1:1）
- 請求：`multipart/form-data`，欄位 `file_a`、`file_b`（各一個音檔）
- 回傳：
```json
{
  "ok": true,
  "score": 0.6231,
  "label": "同一人",          // 同一人 / 建議人工複核 / 不同人
  "tone": "accept",           // accept / review / reject
  "accept_threshold": 0.5,
  "reject_threshold": 0.25,
  "duration_a": 5.2,
  "duration_b": 4.8
}
```

```bash
curl -X POST http://localhost:8000/api/verify \
  -F "file_a=@/path/to/voice1.wav" \
  -F "file_b=@/path/to/voice2.wav"
```

### `POST /api/gender`　性別判讀
- 請求：`multipart/form-data`，欄位 `file`（一個音檔）
- 回傳：
```json
{
  "ok": true,
  "label": "男",              // 男 / 女 / 難以判定 / 無法判定
  "tone": "accept",
  "median_f0": 124.5,
  "confidence": 0.78,
  "note": "...",
  "duration": 4.1
}
```

```bash
curl -X POST http://localhost:8000/api/gender \
  -F "file=@/path/to/voice.wav"
```

### 錯誤回傳
音檔太短、靜音、解碼失敗等會回 HTTP 400／500，格式：
```json
{ "ok": false, "error": "有效人聲只有 1.2 秒，至少需要 3 秒" }
```

支援格式：wav / mp3 / m4a / ogg / webm 等（一律由 ffmpeg 統一轉 16kHz 單聲道）。

---

## ⚠ 兩個要先知道的點

**1. 第一次啟動需要下載模型**
聲紋權重從 HuggingFace 下載。若在公司網路、有 proxy／DLP 可能被擋。
解法：在能上網的環境先跑一次，讓它下載到 `pretrained_models/` 資料夾，再把整包複製到目標機器即可離線使用。

**2. 門檻是通用預設值，不是可上線的核身標準**
核身誤判成本不對稱（放錯冒名者的代價遠大於擋錯本人）。`config.py` 裡是模型通用預設，上線前須用實際客戶錄音校準、並往保守邊（拉高 ACCEPT）調。改門檻只動 `config.py`，不用碰程式。

---

## 五、檔案結構

```
voiceprint-api/
├── app.py            FastAPI 服務、兩個 API 端點
├── models.py         聲紋驗證 + 性別判讀封裝
├── audio_utils.py    音檔解碼／去靜音／長度檢查
├── config.py         所有門檻與參數（校準改這裡）
└── requirements.txt
```

## 六、升級方向（與原專案相同）

| 功能 | 目前 | 升級 |
|------|------|------|
| 聲紋核身 | SpeechBrain ECAPA-TDNN（英文語料） | 3D-Speaker CAM++／ERes2NetV2（中文語料，台灣客戶更準） |
| 性別判讀 | F0 音高法（輕量、可解釋） | audeering wav2vec2（學習式，信心更高） |
