# 朝日・テレ朝NEWS 雙語新聞影片學習器（v5 詞級對軸＋回饋自學版）

NHK ONE 風格的日語新聞影片學習 Web App：全自動抓取 **テレ朝NEWS（電視朝日／朝日系）** 公開 HLS（`.m3u8`）新聞影片，直接於網頁原生 `<video>` 播放器不導外直播，搭配 **Faster-Whisper 詞級時間戳（`word_timestamps=True`）** 與 **閉環回饋自學系統**，越用越準！

## 核心架構（v5）
1. **反幻覺＋詞級精準對軸（`scripts/fetch_videos.py`）**：
   - 使用 `condition_on_previous_text=False`、`word_timestamps=True`、`hallucination_silence_threshold=1.5` 與調校版 VAD（`threshold=0.30`），消除長句切不斷、背景音幻覺迴圈與記者語音被靜音濾除的問題。
   - 依真實單詞時間戳將字幕切分為簡潔的 3–9 秒單句，並具備多層繁體中文翻譯重試與備援，不再出現空白翻譯。
2. **網頁一鍵回報校正＋自動訓練閉環（`scripts/apply_feedback.py` + `.github/workflows/apply-feedback.yml`）**：
   - 影片與逐字稿每句皆提供 **「🛠️ 校正」** 按鈕，可即時微調秒數（單句或整支影片）、修正日文誤字或繁中翻譯並立即本地預覽。
   - 一鍵送出結構化 GitHub Issue（`[字幕回報]`）後，GitHub Actions 會自動：
     - 立即修補線上 `data/videos.json` 並重新標註 `pykakasi` 振假名
     - 自動比對誤字差異並寫入 `data/corrections_glossary.json`（永久強化未來 Whisper 提示詞與日文校正詞庫）
     - 記錄繁中翻譯範例（供 Gemini few-shot 與精確匹配參考）
     - 累積時間偏移統計並自動校準 `data/sync_calibration.json`
3. **每日自動增量更新（`.github/workflows/update-news.yml`）**：
   - 每 6 小時自動擷取最新経済／政治／国際／社会新聞影片（於 Repository Secrets 設定 `GEMINI_API_KEY` 可啟用結合個人詞庫範例的 Gemini 台灣繁中編譯）。
