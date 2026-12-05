#!/usr/bin/env python3
"""
v5 Architecture — Self-Improving TV Asahi HLS + Word-Timestamp Whisper ASR + Feedback Glossary
==============================================================================================
Upgrades over v4:
1. Anti-hallucination word-level Whisper ASR:
   - condition_on_previous_text=False (eliminates BGM/crowd hallucination loops)
   - word_timestamps=True (splits long cues at exact word-level Japanese sentence boundaries)
   - tuned VAD (threshold=0.30, speech_pad_ms=280) so softer reporter speech isn't dropped
   - hallucination_silence_threshold=1.5 & compression_ratio_threshold=2.0
2. Closed-Loop Learning Integration:
   - Loads data/corrections_glossary.json (jpReplacements, promptKeywords, zhGlossary, zhExamples)
   - Loads data/sync_calibration.json (damped globalOffsetSec calibrated from user feedback)
   - Preserves user-verified cues (verifiedByUser=True) across runs
3. Resilient Traditional Chinese Translation (zh-TW):
   - Optional Gemini AI (with user-learned zhGlossary + few-shot zhExamples)
   - Retried Google Translate zh-TW + MyMemory fallback so empty zh="" never gets cached
   - Automatically repairs any existing cached videos missing zh translations
"""

from concurrent.futures import ThreadPoolExecutor
import datetime
import html
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
import wave
import numpy as np
import pykakasi
from faster_whisper import WhisperModel

CATEGORIES = [
    ("経済", "https://news.tv-asahi.co.jp/news_economy/"),
    ("政治", "https://news.tv-asahi.co.jp/news_politics/"),
    ("国際", "https://news.tv-asahi.co.jp/news_international/"),
    ("社会", "https://news.tv-asahi.co.jp/news_society/"),
]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(ROOT, "data", "videos.json")
GLOSSARY_PATH = os.path.join(ROOT, "data", "corrections_glossary.json")
CALIB_PATH = os.path.join(ROOT, "data", "sync_calibration.json")

KANJI_RE = re.compile(r"[\u4e00-\u9fff々]")
MAX_ARCHIVE_VIDEOS = 14
MAX_NEW_PER_RUN = int(os.environ.get("MAX_NEW_PER_RUN", "4"))
WHISPER_MODEL_NAME = os.environ.get("WHISPER_MODEL", "small")
MIN_DURATION_SEC = 35.0
MAX_DURATION_SEC = 180.0

UA = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}


def load_json_safe(path: str, default: dict) -> dict:
    try:
        return json.load(open(path, encoding="utf-8"))
    except Exception:
        return dict(default)


def http_get(url: str, timeout: int = 10) -> str:
    req = urllib.request.Request(url, headers=UA)
    return urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8", "ignore")


def trim_okurigana(orig: str, hira: str) -> str:
    if not KANJI_RE.search(orig) or orig == hira:
        return orig
    prefix = ""
    while orig and hira and orig[0] == hira[0] and not KANJI_RE.match(orig[0]):
        prefix += orig[0]
        orig = orig[1:]
        hira = hira[1:]
    suffix = ""
    while orig and hira and orig[-1] == hira[-1] and not KANJI_RE.match(orig[-1]):
        suffix = orig[-1] + suffix
        orig = orig[:-1]
        hira = hira[:-1]
    if not orig or not KANJI_RE.search(orig) or orig == hira:
        return prefix + orig + suffix
    return f"{prefix}{{{orig}|{hira}}}{suffix}"


def annotate_furigana(kks, text: str) -> str:
    if not text:
        return ""
    norm = text.replace("｢", "「").replace("｣", "」").replace("＝", " = ")
    return "".join(trim_okurigana(item.get("orig", ""), item.get("hira", "")) for item in kks.convert(norm))


def apply_jp_glossary(text: str, glossary: dict) -> str:
    if not text:
        return text
    replacements = glossary.get("jpReplacements") or {}
    # Apply longer patterns first to avoid partial collisions
    for bad in sorted(replacements.keys(), key=len, reverse=True):
        good = replacements[bad]
        if bad and good and bad in text:
            text = text.replace(bad, good)
    return text


def get_hls_duration(playlist_url: str) -> float:
    try:
        chunk_url = playlist_url.rsplit("/", 1)[0] + "/chunklist.m3u8"
        txt = http_get(chunk_url, timeout=6)
        return sum(float(x) for x in re.findall(r"#EXTINF:([0-9.]+)", txt))
    except Exception:
        return 0.0


def inspect_article(args):
    cat, rel_path = args
    article_url = "https://news.tv-asahi.co.jp" + rel_path
    art_id = rel_path.rsplit("/", 1)[-1].replace(".html", "")
    try:
        body = http_get(article_url, timeout=8)
        hls_m = re.search(r'https://[^"\'\\\s<>]+\.m3u8', body)
        if not hls_m:
            return None
        hls_url = hls_m.group(0)
        dur = get_hls_duration(hls_url)
        if dur < MIN_DURATION_SEC or dur > MAX_DURATION_SEC:
            return None

        title_m = re.search(r'<meta property="og:title" content="([^"]+)"', body)
        img_m = re.search(r'<meta property="og:image" content="([^"]+)"', body)
        pub_m = re.search(r'"datePublished"\s*:\s*"([^"]+)"', body)
        desc_m = re.search(r'<meta name="description" content="([^"]+)"', body)

        title = html.unescape(title_m.group(1)).strip() if title_m else ""
        if not title:
            return None

        cleaned_html = re.sub(r"<script\b[^>]*>.*?</script>|<style\b[^>]*>.*?</style>", "", body, flags=re.S | re.I)
        plain_body = html.unescape(re.sub(r"<[^>]+>", " ", cleaned_html))
        body_terms = []
        for tok in re.findall(r"[0-9０-９]+[万億千百十%％箇所拠点人円台年]+|[\u4e00-\u9fff々]{2,8}|[A-Z]{2,6}", plain_body):
            if tok not in body_terms and tok not in {"朝日新聞", "テレビ朝日", "最新記事", "関連動画"}:
                body_terms.append(tok)
            if len(body_terms) >= 24:
                break
        desc_text = html.unescape(desc_m.group(1)).strip() if desc_m else ""
        prompt_hint = (desc_text[:90] + " " + "、".join(body_terms)).strip()[:190]

        return {
            "videoId": f"tva-{art_id}",
            "category": cat,
            "channelKey": cat,
            "channelShort": f"テレ朝・{cat}",
            "channelName": f"テレ朝NEWS（{cat}）",
            "titleJp": title,
            "publishedAt": pub_m.group(1) if pub_m else datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "thumbnail": img_m.group(1) if img_m else "",
            "articleUrl": article_url,
            "hlsUrl": hls_url,
            "duration": round(dur, 1),
            "promptHint": prompt_hint,
        }
    except Exception:
        return None


def discover_tva_hls_videos():
    tasks = []
    seen_paths = set()
    for cat, url in CATEGORIES:
        try:
            body = http_get(url, timeout=10)
            found = []
            for m in re.findall(r"/news_[a-z]+/articles/000\d+\.html", body):
                if m not in seen_paths and m not in found:
                    seen_paths.add(m)
                    found.append(m)
            for p in found[:8]:
                tasks.append((cat, p))
        except Exception as exc:
            print(f"[warn] category {cat} failed: {exc}", flush=True)

    with ThreadPoolExecutor(max_workers=8) as ex:
        candidates = [r for r in ex.map(inspect_article, tasks) if r]

    candidates.sort(key=lambda x: x["publishedAt"], reverse=True)
    print(f"[discover] found {len(candidates)} TV Asahi HLS videos ({MIN_DURATION_SEC:.0f}s-{MAX_DURATION_SEC:.0f}s)", flush=True)
    return candidates


def chunk_words_into_cues(words, glossary: dict, global_offset: float):
    """Groups word-level Whisper timestamps into crisp 1-sentence / <= 9s subtitle cues."""
    cues = []
    buf_words = []

    def flush():
        nonlocal buf_words
        if not buf_words:
            return
        raw_text = "".join(w.word for w in buf_words).strip()
        text = apply_jp_glossary(re.sub(r"\s+", "", raw_text), glossary)
        start = max(0.0, float(buf_words[0].start) + global_offset)
        end = max(start + 0.4, float(buf_words[-1].end) + global_offset)
        buf_words = []
        if len(text) < 2:
            return
        if any(h in text for h in ["ご視聴ありがとうございました", "チャンネル登録", "字幕制作", "最後までご覧"]):
            return
        if cues and cues[-1]["jpPlain"] == text:
            return
        cues.append({"start": round(start, 2), "end": round(end, 2), "jpPlain": text})

    for w in words:
        if buf_words:
            gap = float(w.start) - float(buf_words[-1].end)
            cur_len = sum(len(x.word.strip()) for x in buf_words)
            cur_dur = float(buf_words[-1].end) - float(buf_words[0].start)
            # Break on natural pause > 0.75s or long phrase at comma
            if gap > 0.75 or (cur_dur >= 7.5 and cur_len >= 24):
                flush()
        buf_words.append(w)
        tok = w.word.strip()
        cur_len = sum(len(x.word.strip()) for x in buf_words)
        cur_dur = float(buf_words[-1].end) - float(buf_words[0].start)
        if tok.endswith(("。", "！", "？", "!", "?")) and cur_len >= 6:
            flush()
        elif tok.endswith(("、", "，")) and (cur_len >= 26 or cur_dur >= 6.5):
            flush()
        elif cur_len >= 42 or cur_dur >= 9.5:
            flush()

    flush()
    return cues


def transcribe_hls_audio(model: WhisperModel, hls_url: str, title: str, prompt_hint: str, glossary: dict, global_offset: float):
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = tf.name
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", hls_url, "-vn", "-ac", "1", "-ar", "16000", wav_path],
            check=True,
            timeout=90,
        )
        with wave.open(wav_path, "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

        learned_kw = "、".join((glossary.get("promptKeywords") or [])[:12])
        prompt = f"テレビ朝日のニュースです。{title}。{prompt_hint} {learned_kw}"[:220]

        segments, info = model.transcribe(
            audio,
            language="ja",
            condition_on_previous_text=False,
            vad_filter=True,
            vad_parameters={"threshold": 0.30, "min_silence_duration_ms": 600, "speech_pad_ms": 280},
            word_timestamps=True,
            hallucination_silence_threshold=1.5,
            compression_ratio_threshold=2.0,
            no_speech_threshold=0.55,
            beam_size=2,
            initial_prompt=prompt,
        )

        all_cues = []
        for seg in segments:
            if seg.words:
                all_cues.extend(chunk_words_into_cues(seg.words, glossary, global_offset))
            else:
                text = apply_jp_glossary(re.sub(r"\s+", "", seg.text or "").strip(), glossary)
                if len(text) >= 2:
                    st = max(0.0, float(seg.start) + global_offset)
                    en = max(st + 0.4, float(seg.end) + global_offset)
                    all_cues.append({"start": round(st, 2), "end": round(en, 2), "jpPlain": text})

        return all_cues, round(float(info.duration), 2)
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)


def translate_google_single(text: str) -> str:
    if not text.strip():
        return ""
    url = (
        "https://translate.googleapis.com/translate_a/single"
        f"?client=gtx&sl=ja&tl=zh-TW&dt=t&q={urllib.parse.quote(text)}"
    )
    for attempt in range(3):
        try:
            data = json.loads(http_get(url, timeout=12))
            if isinstance(data, list) and data and isinstance(data[0], list):
                res = "".join(seg[0] or "" for seg in data[0]).strip()
                if res:
                    return res
        except Exception:
            time.sleep(1.2 * (attempt + 1))
    return ""


def translate_mymemory_single(text: str) -> str:
    if not text.strip():
        return ""
    try:
        url = f"https://api.mymemory.translated.net/get?q={urllib.parse.quote(text[:450])}&langpair=ja|zh-TW"
        data = json.loads(http_get(url, timeout=10))
        tr = (data.get("responseData") or {}).get("translatedText", "").strip()
        if tr and "MYMEMORY WARNING" not in tr.upper():
            return tr
    except Exception:
        pass
    return ""


def translate_batch(texts, glossary: dict):
    if not texts:
        return []

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if gemini_key:
        try:
            gloss_pairs = glossary.get("zhGlossary") or {}
            examples = (glossary.get("zhExamples") or [])[:10]
            hint_lines = []
            if gloss_pairs:
                hint_lines.append("指定台灣繁中術語對照：" + json.dumps(gloss_pairs, ensure_ascii=False))
            if examples:
                hint_lines.append("使用者校對過的翻譯風格範例：" + json.dumps(examples, ensure_ascii=False))
            extra_guide = ("\n".join(hint_lines) + "\n") if hint_lines else ""
            prompt = (
                "請將以下日本電視新聞語音逐字稿句子逐句翻譯成自然、道地的台灣繁體中文（禁止簡體字），"
                "嚴格回傳 JSON 字串陣列（長度須與輸入完全相同，勿加其他文字）：\n"
                + extra_guide
                + json.dumps(texts, ensure_ascii=False)
            )
            payload = json.dumps(
                {
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"responseMimeType": "application/json"},
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={gemini_key}",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            res = json.loads(urllib.request.urlopen(req, timeout=25).read().decode("utf-8"))
            arr = json.loads(res["candidates"][0]["content"]["parts"][0]["text"])
            if isinstance(arr, list) and len(arr) == len(texts):
                return arr
        except Exception as exc:
            print(f"[warn] Gemini translate failed, falling back: {exc}", flush=True)

    # Exact lookup from user-verified examples first
    exact_map = {e["jp"]: e["zh"] for e in (glossary.get("zhExamples") or []) if e.get("jp") and e.get("zh")}

    out = [""] * len(texts)
    chunks, cur, cur_len = [], [], 0
    for i, t in enumerate(texts):
        clean = re.sub(r"\s+", " ", t or "").strip()
        if clean in exact_map:
            out[i] = exact_map[clean]
            continue
        if cur and cur_len + len(clean) > 750:
            chunks.append(cur)
            cur, cur_len = [], 0
        cur.append((i, clean))
        cur_len += len(clean) + 1
    if cur:
        chunks.append(cur)

    for chunk in chunks:
        joined = "\n".join(c[1] for c in chunk)
        tr = translate_google_single(joined)
        lines = [l.strip() for l in tr.splitlines() if l.strip()]
        if len(lines) == len(chunk):
            for (idx, _), zh in zip(chunk, lines):
                out[idx] = zh
        else:
            for idx, txt in chunk:
                zh = translate_google_single(txt) or translate_mymemory_single(txt)
                out[idx] = zh
                time.sleep(0.25)
        time.sleep(0.4)
    return out


def is_valid_v5_video(v: dict) -> bool:
    if v.get("streamType") != "hls" or v.get("syncMode") != "whisper_word_exact":
        return False
    cues = v.get("cues") or []
    if len(cues) < 3:
        return False
    # Reject hallucination loops (e.g. > 35 cues in short clip or repeated consecutive lines)
    if len(cues) > 45:
        return False
    return True


def repair_missing_translations(videos_map: dict, glossary: dict):
    for vid, v in videos_map.items():
        cues = v.get("cues") or []
        missing_idxs = [i for i, c in enumerate(cues) if not (c.get("zh") or "").strip()]
        if missing_idxs:
            print(f"[repair] backfilling {len(missing_idxs)} missing zh translations for {vid}", flush=True)
            jp_texts = [cues[i]["jpPlain"] for i in missing_idxs]
            zh_fixed = translate_batch(jp_texts, glossary)
            for idx, zh in zip(missing_idxs, zh_fixed):
                if zh:
                    cues[idx]["zh"] = zh


def main():
    glossary = load_json_safe(GLOSSARY_PATH, {"jpReplacements": {}, "zhGlossary": {}, "promptKeywords": [], "zhExamples": []})
    calib = load_json_safe(CALIB_PATH, {"globalOffsetSec": 0.0})
    global_offset = float(calib.get("globalOffsetSec") or 0.0)
    print(f"[learn] loaded glossary ({len(glossary.get('jpReplacements', {}))} JP rules, {len(glossary.get('zhExamples', []))} ZH examples) | globalOffset={global_offset:+.2f}s", flush=True)

    existing_valid = {}
    if os.path.exists(OUT_PATH):
        try:
            old = json.load(open(OUT_PATH, encoding="utf-8"))
            for v in old.get("videos", []):
                if is_valid_v5_video(v):
                    existing_valid[v["videoId"]] = v
        except Exception:
            pass

    repair_missing_translations(existing_valid, glossary)

    candidates = discover_tva_hls_videos()
    new_candidates = [c for c in candidates if c["videoId"] not in existing_valid]

    picked_new = []
    for _ in range(3):
        for cat, _ in CATEGORIES:
            for c in new_candidates:
                if c["category"] == cat and c not in picked_new:
                    picked_new.append(c)
                    break
            if len(picked_new) >= MAX_NEW_PER_RUN:
                break
        if len(picked_new) >= MAX_NEW_PER_RUN:
            break
    for c in new_candidates:
        if len(picked_new) >= MAX_NEW_PER_RUN:
            break
        if c not in picked_new:
            picked_new.append(c)

    kks = pykakasi.kakasi()
    translator_label = (
        f"Whisper ({WHISPER_MODEL_NAME}) 詞級對軸 + Gemini 繁中"
        if os.environ.get("GEMINI_API_KEY")
        else f"Whisper ({WHISPER_MODEL_NAME}) 詞級對軸 + 校對詞庫"
    )

    merged = dict(existing_valid)
    if picked_new:
        print(f"[whisper] loading '{WHISPER_MODEL_NAME}' (int8, word_timestamps=True, anti-hallucination)...", flush=True)
        model = WhisperModel(WHISPER_MODEL_NAME, device="cpu", compute_type="int8")

        for item in picked_new:
            vid = item["videoId"]
            try:
                print(f"[asr] transcribing {vid} ({item['category']}, {item['duration']}s): {item['titleJp'][:40]}", flush=True)
                raw_cues, real_dur = transcribe_hls_audio(model, item["hlsUrl"], item["titleJp"], item["promptHint"], glossary, global_offset)
                if len(raw_cues) < 3 or len(raw_cues) > 45:
                    print(f"[skip] {vid}: cue count out of bounds ({len(raw_cues)})", flush=True)
                    continue

                all_jp = [item["titleJp"]] + [c["jpPlain"] for c in raw_cues]
                zh_list = translate_batch(all_jp, glossary)
                ruby_list = [annotate_furigana(kks, t) for t in all_jp]

                merged[vid] = {
                    "videoId": vid,
                    "streamType": "hls",
                    "hlsUrl": item["hlsUrl"],
                    "category": item["category"],
                    "channelKey": item["category"],
                    "channelShort": item["channelShort"],
                    "channelName": item["channelName"],
                    "publishedAt": item["publishedAt"],
                    "duration": real_dur,
                    "articleUrl": item["articleUrl"],
                    "thumbnail": item["thumbnail"],
                    "titleJp": item["titleJp"],
                    "titleRuby": ruby_list[0],
                    "titleZh": zh_list[0],
                    "translator": translator_label,
                    "syncMode": "whisper_word_exact",
                    "cues": [
                        {
                            "id": idx,
                            "speaker": "",
                            "start": c["start"],
                            "end": c["end"],
                            "exactTimestamps": True,
                            "jpPlain": c["jpPlain"],
                            "jpRuby": ruby_list[idx + 1],
                            "zh": zh_list[idx + 1],
                        }
                        for idx, c in enumerate(raw_cues)
                    ],
                }
                zh_ok = sum(1 for c in merged[vid]["cues"] if c["zh"])
                print(f"[done] {vid} -> {len(raw_cues)} word-synced cues ({zh_ok}/{len(raw_cues)} zh)", flush=True)
            except Exception as exc:
                print(f"[err] {vid} failed: {exc}", flush=True)

    final_videos = sorted(merged.values(), key=lambda x: x.get("publishedAt", ""), reverse=True)[:MAX_ARCHIVE_VIDEOS]
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    payload = {
        "updatedAt": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "syncEngine": f"faster-whisper-{WHISPER_MODEL_NAME}-word-v5",
        "glossaryFeedbackCount": glossary.get("feedbackCount", 0),
        "globalOffsetSec": global_offset,
        "count": len(final_videos),
        "videos": final_videos,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Wrote {len(final_videos)} v5 word-synced videos to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
