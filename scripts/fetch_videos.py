#!/usr/bin/env python3
"""
v6 Architecture — Self-Auditing TV Asahi HLS + Zero-Drop Word-Level Whisper
                  + Gemini 2.5 Flash Multimodal Audio & Article-Grounded Proofreading
=====================================================================================
Upgrades over v5:
1. Zero-Drop Word-Level Whisper ASR + Real WAV RMS Speech Verification:
   - Replaces aggressive Silero VAD / hallucination_silence_threshold (which clipped
     12s-20s intros and mid-video speech) with vad_filter=False + no_speech_threshold=0.88.
   - Measures real 16kHz WAV RMS energy per cue to drop true-silence hallucinations
     (e.g. silent outro "ありがとうございました") while preserving 100% of real speech.
   - Detects any uncovered active-speech span >= 4.0s and automatically re-transcribes
     that exact WAV slice so missing intros and mid-video gaps are eliminated.
2. Full Official TV Asahi Article Extraction:
   - Extracts the complete official news article text from <article> <p> / JSON-LD
     as ground-truth spelling reference for ministries, names, brands, and numbers.
3. Gemini 2.5 Flash Multimodal Audio + Article-Grounded Proofreader & zh-TW Translator:
   - Sends compressed 32kbps MP3 audio + official TV Asahi article + exact Whisper
     word-timestamped draft cues + user-learned glossary in ONE multimodal call.
   - Fixes Japanese Kanji homophone typos (e.g. 経産省 / 誤射 / 命に別条はない / 地対空誘導弾),
     removes unspoken hallucinations, fills any missed spoken lines, and translates into
     natural Taiwanese Traditional Chinese (zh-TW) while preserving exact timestamps.
   - Regenerates pykakasi Furigana (<ruby>) AFTER proofreading so readings match fixed Kanji.
4. Built-in QA Gate & Reprocessing Controls:
   - Supports REPROCESS_ALL=true / MAX_NEW_PER_RUN env vars for full-library upgrades.
   - Preserves user-verified cues (verifiedByUser=True) across re-runs.
"""

import base64
from concurrent.futures import ThreadPoolExecutor
import datetime
import html
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.error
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
REPROCESS_ALL = os.environ.get("REPROCESS_ALL", "").strip().lower() in {"1", "true", "yes"}
WHISPER_MODEL_NAME = os.environ.get("WHISPER_MODEL", "small")
GEMINI_MODELS_ENV = [
    m.strip()
    for m in os.environ.get("GEMINI_MODELS", "").split(",")
    if m.strip()
]
_DISCOVERED_GEMINI_MODELS = None
MIN_DURATION_SEC = 35.0
MAX_DURATION_SEC = 180.0
SAMPLE_RATE = 16000

HALLUCINATION_SUBSTRINGS = (
    "ご視聴ありがとうございました",
    "チャンネル登録",
    "字幕制作",
    "最後までご覧",
    "高評価",
    "次の動画でお会い",
)

UA = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}


def load_json_safe(path: str, default: dict) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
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


def extract_article_body(body_html: str) -> str:
    """Extracts the clean official TV Asahi Japanese news article text."""
    # 1. Primary: <article> ... <p> paragraphs (TV Asahi stores the full broadcast script here)
    art_m = re.search(r"<article\b[^>]*>(.*?)</article>", body_html, re.S | re.I)
    if art_m:
        art_html = re.sub(r"<script\b[^>]*>.*?</script>|<style\b[^>]*>.*?</style>", "", art_m.group(1), flags=re.S | re.I)
        paras = []
        for p in re.findall(r"<p\b[^>]*>(.*?)</p>", art_html, re.S | re.I):
            txt = html.unescape(re.sub(r"<[^>]+>", "", p)).strip()
            txt = re.sub(r"[ \t\u3000]+", " ", txt)
            txt = re.sub(r"\n{3,}", "\n\n", txt)
            if len(txt) < 25:
                continue
            if re.match(r"^\d{4}年\d{1,2}月\d{1,2}日", txt) and len(txt) < 40:
                continue
            paras.append(txt)
        if paras:
            return "\n\n".join(paras)[:3600]

    # 2. Fallback: JSON-LD articleBody
    m = re.search(r'"articleBody"\s*:\s*"((?:\\.|[^"])*)"', body_html)
    if m:
        try:
            return json.loads('"' + m.group(1) + '"').strip()[:3600]
        except Exception:
            pass

    # 3. Fallback: meta description
    desc_m = re.search(r'<meta name="description" content="([^"]+)"', body_html)
    return html.unescape(desc_m.group(1)).strip() if desc_m else ""


def fetch_article_text_by_url(article_url: str) -> str:
    if not article_url:
        return ""
    try:
        return extract_article_body(http_get(article_url, timeout=8))
    except Exception:
        return ""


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

        article_text = extract_article_body(body)
        desc_text = html.unescape(desc_m.group(1)).strip() if desc_m else ""
        source_for_terms = article_text or desc_text

        body_terms = []
        for tok in re.findall(
            r"[0-9０-９]+[万億千百十%％箇所拠点人円台年]+|[\u4e00-\u9fff々]{2,8}|[ァ-ヴー]{3,12}|[A-Z]{2,6}",
            source_for_terms,
        ):
            if tok not in body_terms and tok not in {"朝日新聞", "テレビ朝日", "最新記事", "関連動画"}:
                body_terms.append(tok)
            if len(body_terms) >= 24:
                break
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
            "articleText": article_text,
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
            for p in found[:10]:
                tasks.append((cat, p))
        except Exception as exc:
            print(f"[warn] category {cat} failed: {exc}", flush=True)

    with ThreadPoolExecutor(max_workers=8) as ex:
        candidates = [r for r in ex.map(inspect_article, tasks) if r]

    candidates.sort(key=lambda x: x["publishedAt"], reverse=True)
    print(f"[discover] found {len(candidates)} TV Asahi HLS videos ({MIN_DURATION_SEC:.0f}s-{MAX_DURATION_SEC:.0f}s)", flush=True)
    return candidates


def audio_rms(audio: np.ndarray, start_sec: float, end_sec: float) -> float:
    i0 = max(0, int(start_sec * SAMPLE_RATE))
    i1 = min(len(audio), int(end_sec * SAMPLE_RATE))
    if i1 <= i0:
        return 0.0
    seg = audio[i0:i1]
    return float(np.sqrt(np.mean(seg * seg)))


def detect_speech_regions(audio: np.ndarray, win_sec: float = 0.5, threshold: float = 0.018):
    """Returns merged (start, end) intervals where the audio has real speech-level energy."""
    step = int(win_sec * SAMPLE_RATE)
    n_wins = len(audio) // step
    active = []
    for i in range(n_wins):
        seg = audio[i * step : (i + 1) * step]
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms >= threshold:
            st = i * win_sec
            en = (i + 1) * win_sec
            if active and st - active[-1][1] <= 1.0:
                active[-1] = (active[-1][0], en)
            else:
                active.append((st, en))
    return [(round(s, 2), round(e, 2)) for s, e in active if e - s >= 1.0]


def find_uncovered_speech_spans(speech_regions, cues, min_gap: float = 4.0):
    """Finds active-speech spans >= min_gap seconds not covered by any subtitle cue."""
    uncovered = []
    for rs, re_ in speech_regions:
        cur = rs
        overlapping = sorted(
            [(max(rs, c["start"]), min(re_, c["end"])) for c in cues if c["end"] > rs and c["start"] < re_]
        )
        for os_, oe in overlapping:
            if os_ - cur >= min_gap:
                uncovered.append((round(cur, 2), round(os_, 2)))
            cur = max(cur, oe)
        if re_ - cur >= min_gap:
            uncovered.append((round(cur, 2), round(re_, 2)))
    return uncovered


def is_hallucination_cue(text: str, start: float, end: float, duration: float, rms: float) -> bool:
    if len(text) < 2:
        return True
    if any(h in text for h in HALLUCINATION_SUBSTRINGS):
        return True
    if rms < 0.007:
        return True
    # Common trailing Whisper hallucination blip at very end of broadcast
    if (end - start) <= 0.7 and start >= duration - 3.0 and text.strip("。！! ") in {
        "ありがとうございました",
        "ありがとうございます",
        "お疲れ様でした",
        "ご覧いただき",
    }:
        return True
    return False


def chunk_words_into_cues(words, glossary: dict, global_offset: float, audio: np.ndarray, duration: float, time_shift: float = 0.0):
    """Groups word-level Whisper timestamps into crisp 1-sentence / <= 9s subtitle cues."""
    cues = []
    buf_words = []

    def flush():
        nonlocal buf_words
        if not buf_words:
            return
        raw_text = "".join(w.word for w in buf_words).strip()
        text = apply_jp_glossary(re.sub(r"\s+", "", raw_text), glossary)
        raw_start = float(buf_words[0].start) + time_shift
        raw_end = float(buf_words[-1].end) + time_shift
        rms = audio_rms(audio, raw_start, raw_end)
        start = max(0.0, min(duration - 0.3, raw_start + global_offset))
        end = max(start + 0.35, min(duration, raw_end + global_offset))
        buf_words = []
        if is_hallucination_cue(text, start, end, duration, rms):
            return
        if cues and cues[-1]["jpPlain"] == text:
            return
        cues.append({"start": round(start, 2), "end": round(end, 2), "jpPlain": text})

    for w in words:
        if buf_words:
            gap = float(w.start) - float(buf_words[-1].end)
            cur_len = sum(len(x.word.strip()) for x in buf_words)
            cur_dur = float(buf_words[-1].end) - float(buf_words[0].start)
            if gap > 0.70 or (cur_dur >= 7.5 and cur_len >= 24):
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
    """Downloads HLS audio, runs zero-drop word-level Whisper, and returns (cues, duration, mp3_bytes, audio_stats)."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf_wav:
        wav_path = tf_wav.name
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf_mp3:
        mp3_path = tf_mp3.name
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", hls_url, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), wav_path],
            check=True,
            timeout=90,
        )
        # Compact 32kbps mono MP3 (~240-500 KB) for Gemini multimodal audio proofreading
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", wav_path, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-b:a", "32k", mp3_path],
            check=True,
            timeout=45,
        )
        with open(mp3_path, "rb") as mf:
            mp3_bytes = mf.read()

        with wave.open(wav_path, "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

        duration = round(len(audio) / SAMPLE_RATE, 2)
        learned_kw = "、".join((glossary.get("promptKeywords") or [])[:12])
        prompt = f"テレビ朝日のニュースです。{title}。{prompt_hint} {learned_kw}"[:220]

        # Pass 1: vad_filter=False prevents Silero VAD from deleting 10s-20s intros / BGM speech
        segments, info = model.transcribe(
            audio,
            language="ja",
            condition_on_previous_text=False,
            vad_filter=False,
            word_timestamps=True,
            compression_ratio_threshold=2.2,
            no_speech_threshold=0.88,
            beam_size=2,
            initial_prompt=prompt,
        )

        all_cues = []
        for seg in segments:
            if seg.words:
                all_cues.extend(chunk_words_into_cues(seg.words, glossary, global_offset, audio, duration))
            else:
                text = apply_jp_glossary(re.sub(r"\s+", "", seg.text or "").strip(), glossary)
                st = max(0.0, float(seg.start) + global_offset)
                en = max(st + 0.35, min(duration, float(seg.end) + global_offset))
                rms = audio_rms(audio, float(seg.start), float(seg.end))
                if not is_hallucination_cue(text, st, en, duration, rms):
                    all_cues.append({"start": round(st, 2), "end": round(en, 2), "jpPlain": text})

        # Pass 2: Acoustic energy verification — if any loud speech span >= 4.0s was missed, transcribe that exact slice
        speech_regions = detect_speech_regions(audio)
        uncovered = find_uncovered_speech_spans(speech_regions, all_cues, min_gap=4.0)
        for gs, ge in uncovered:
            pad_s = max(0.0, gs - 0.3)
            pad_e = min(duration, ge + 0.3)
            slice_audio = audio[int(pad_s * SAMPLE_RATE) : int(pad_e * SAMPLE_RATE)]
            if len(slice_audio) < SAMPLE_RATE:
                continue
            print(f"[asr-recover] recovering missed speech span {pad_s:.1f}s-{pad_e:.1f}s", flush=True)
            sub_segs, _ = model.transcribe(
                slice_audio,
                language="ja",
                condition_on_previous_text=False,
                vad_filter=False,
                word_timestamps=True,
                compression_ratio_threshold=2.4,
                no_speech_threshold=0.98,
                beam_size=2,
                initial_prompt=prompt,
            )
            for seg in sub_segs:
                if seg.words:
                    all_cues.extend(
                        chunk_words_into_cues(seg.words, glossary, global_offset, audio, duration, time_shift=pad_s)
                    )

        all_cues = sanitize_cues_timeline(all_cues, duration)
        first_speech = speech_regions[0][0] if speech_regions else 0.0
        audio_stats = {
            "firstSpeechSec": first_speech,
            "speechRegions": speech_regions,
            "mp3Bytes": len(mp3_bytes),
        }
        return all_cues, duration, mp3_bytes, audio_stats
    finally:
        for p in (wav_path, mp3_path):
            if os.path.exists(p):
                os.remove(p)


def sanitize_cues_timeline(cues, duration: float):
    """Ensures monotonic, non-overlapping, bounded timestamps."""
    cleaned = []
    for c in cues:
        jp = re.sub(r"\s+", "", (c.get("jpPlain") or c.get("jp") or "")).strip()
        if len(jp) < 2:
            continue
        if any(h in jp for h in HALLUCINATION_SUBSTRINGS):
            continue
        st = round(max(0.0, min(duration - 0.3, float(c.get("start", 0.0)))), 2)
        en = round(max(st + 0.35, min(duration, float(c.get("end", st + 1.0)))), 2)
        entry = dict(c)
        entry["start"] = st
        entry["end"] = en
        entry["jpPlain"] = jp
        cleaned.append(entry)

    cleaned.sort(key=lambda x: (x["start"], x["end"]))
    deduped = []
    for c in cleaned:
        if deduped:
            prev = deduped[-1]
            if prev["jpPlain"] == c["jpPlain"] and abs(prev["start"] - c["start"]) < 2.0:
                continue
            if prev["end"] > c["start"]:
                # Resolve overlap cleanly without pushing start past end
                if c["start"] - prev["start"] >= 0.35:
                    prev["end"] = round(c["start"] - 0.02, 2)
                else:
                    c["start"] = round(min(duration - 0.35, prev["end"] + 0.02), 2)
                    c["end"] = round(max(c["start"] + 0.35, c["end"]), 2)
        deduped.append(c)
    return deduped


def download_hls_mp3(hls_url: str) -> bytes:
    """Fast 2-second HLS -> 32kbps mono 16kHz MP3 extraction for Gemini multimodal proofreading."""
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf_mp3:
        mp3_path = tf_mp3.name
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", hls_url, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-b:a", "32k", mp3_path],
            check=True,
            timeout=60,
        )
        with open(mp3_path, "rb") as mf:
            return mf.read()
    finally:
        if os.path.exists(mp3_path):
            os.remove(mp3_path)


def discover_gemini_models(gemini_key: str) -> list[str]:
    """Auto-discovers live available Gemini Flash/Pro models via /v1beta/models so deprecations never break the pipeline."""
    global _DISCOVERED_GEMINI_MODELS
    if _DISCOVERED_GEMINI_MODELS is not None:
        return _DISCOVERED_GEMINI_MODELS
    if GEMINI_MODELS_ENV:
        _DISCOVERED_GEMINI_MODELS = GEMINI_MODELS_ENV
        return _DISCOVERED_GEMINI_MODELS

    excluded = (
        "embedding", "tts", "image", "imagen", "veo", "aqa", "robotics",
        "computer-use", "live", "native-audio", "deep-research", "vision", "gemma",
    )
    discovered = []
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models?pageSize=100&key={gemini_key}"
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept": "application/json"}), timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for m in data.get("models") or []:
            methods = m.get("supportedGenerationMethods") or []
            if "generateContent" not in methods:
                continue
            name = (m.get("name") or "").replace("models/", "").strip()
            low = name.lower()
            if not low.startswith("gemini-"):
                continue
            if any(ex in low for ex in excluded):
                continue
            ver_m = re.search(r"gemini-(\d+(?:\.\d+)?)", low)
            ver = float(ver_m.group(1)) if ver_m else 0.0
            is_flash = 1 if "flash" in low else 0
            is_not_lite = 1 if "lite" not in low else 0
            is_stable = 1 if not any(tag in low for tag in ("exp", "preview", "thinking")) else 0
            # Rank: newest flash non-lite stable first, then flash preview/lite, then pro
            score = (is_flash * 100) + (ver * 10) + (is_not_lite * 5) + (is_stable * 2)
            discovered.append((score, name))
        discovered.sort(key=lambda x: (-x[0], x[1]))
        ranked = [name for _, name in discovered[:6]]
        if ranked:
            print(f"[gemini] auto-discovered live models: {ranked}", flush=True)
            _DISCOVERED_GEMINI_MODELS = ranked
            return ranked
    except Exception as exc:
        print(f"[warn] Gemini /models discovery failed: {exc}", flush=True)

    _DISCOVERED_GEMINI_MODELS = ["gemini-3.8-flash", "gemini-2.5-flash", "gemini-flash-latest"]
    return _DISCOVERED_GEMINI_MODELS


def call_gemini_json(parts: list, timeout: int = 90):
    """Calls Gemini generateContent with auto-discovered live model fallback + 429 exponential retry."""
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not gemini_key:
        return None, ""

    models = discover_gemini_models(gemini_key)
    payload = json.dumps(
        {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.1,
            },
        }
    ).encode("utf-8")

    errors = []
    for model_name in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={gemini_key}"
        for attempt in range(3):
            try:
                req = urllib.request.Request(
                    url,
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                candidates = res.get("candidates") or []
                if not candidates:
                    raise ValueError(f"empty candidates: {str(res)[:200]}")
                text = candidates[0]["content"]["parts"][0]["text"].strip()
                text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()
                return json.loads(text), model_name
            except urllib.error.HTTPError as he:
                err_body = ""
                try:
                    err_body = he.read().decode("utf-8", "ignore").replace("\n", " ")[:240]
                except Exception:
                    pass
                msg = f"{model_name} HTTP {he.code}: {err_body}"
                if he.code in (429, 500, 503):
                    wait = 5.0 * (attempt + 1)
                    print(f"[gemini-retry] {msg} -> sleeping {wait:.0f}s", flush=True)
                    time.sleep(wait)
                    if attempt == 2:
                        errors.append(msg)
                    continue
                errors.append(msg)
                break
            except Exception as exc:
                msg = f"{model_name}: {exc}"
                if attempt == 2:
                    errors.append(msg)
                time.sleep(2.0 * (attempt + 1))

    print(f"[warn] Gemini call failed across {models}: " + " | ".join(errors), flush=True)
    return None, ""


def gemini_proofread_and_translate(
    title_jp: str,
    article_text: str,
    raw_cues: list,
    duration: float,
    mp3_bytes: bytes,
    glossary: dict,
):
    """
    Multimodal Gemini pass: listens to the real broadcast MP3 audio + reads the official
    TV Asahi article + anchors to Whisper's exact word timestamps, returning proofread
    Japanese cues and broadcast-quality Taiwanese Traditional Chinese translations.
    """
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        return None, None, ""

    gloss_pairs = glossary.get("zhGlossary") or {}
    examples = (glossary.get("zhExamples") or [])[:12]
    jp_rules = glossary.get("jpReplacements") or {}

    draft_payload = [
        {"idx": i, "start": c["start"], "end": c["end"], "jp": c["jpPlain"]}
        for i, c in enumerate(raw_cues)
    ]

    guide_sections = []
    if gloss_pairs:
        guide_sections.append("指定台灣繁中術語對照：" + json.dumps(gloss_pairs, ensure_ascii=False))
    if jp_rules:
        guide_sections.append("已知日文誤字校正對照：" + json.dumps(jp_rules, ensure_ascii=False))
    if examples:
        guide_sections.append("使用者校對過的翻譯範例：" + json.dumps(examples, ensure_ascii=False))
    extra_guide = ("\n".join(guide_sections) + "\n") if guide_sections else ""

    article_block = article_text[:3200] if article_text else "（無文字稿，請完全依據音檔校正）"

    prompt = f"""你是日本電視新聞專業字幕校對師與台灣繁體中文翻譯總編。
我同時提供你：
1. 本則テレ朝NEWS 新聞影片的完整真實音檔（總長 {duration:.2f} 秒）
2. テレ朝NEWS 官方新聞文字稿（專有名詞、漢字、數字、人名、地名、機構名 100% 精確）
3. Whisper 語音辨識產生的精準詞級時間軸草稿字幕

請嚴格遵守以下 6 項規則，輸出乾淨的 JSON：
1. 【真實聽音 + 原文對照修錯字】：邊聽音檔邊對照「官方新聞文字稿」，把草稿中所有日文同音錯字、誤聽漢字、片假名全部修正（例如「地帯空誘導団→地対空誘導弾」、「自己→自国」、「計算障→経産省」、「命に別乗→命に別条」、「5社/誤者→誤射」、「追落→墜落」、「予算用操作→余罪を追及」、「福川省→深川署」、「愛前コット→アイゼンコット」等）。
2. 【嚴格忠於影片實際語音】：只輸出音檔中**實際有說出來**的日文！絕對不可把新聞稿裡「影片沒念到的段落」憑空塞進字幕。
3. 【清除幻覺與補齊漏句】：
   - 若草稿中某句在音檔裡根本沒說（例如片尾無聲處幻覺出的「ありがとうございました」），將該筆設為 `"drop": true`。
   - 若音檔中有明顯播報或受訪人聲（特別是開頭或中段超過 3 秒的空白處），但草稿完全漏掉，請根據音檔實際秒數補插該句。
4. 【鎖定精準時間軸】：Whisper 草稿的 `start` / `end` 來自聲學詞級對齊，非常精準。保留每個對應句子的原 `start` 與 `end`（僅在明顯偏移超過 0.5 秒或合併碎句時才微調），且嚴格維持遞增、不重疊、`0 <= start < end <= {duration:.2f}`。
5. 【道地台灣繁體中文（zh-TW）】：翻譯新聞標題 `titleZh` 與每句 `zh`。要求自然流暢、符合台灣新聞編譯水準、**絕對禁止任何簡體字**、不得把日本品牌／地名硬翻錯（例如 `109シネマズ` 翻為「109影城」或「109シネマズ」，不可翻成「109家電影院」；`沖縄県などが` 翻為「沖繩縣等單位」，不可翻成「沖繩縣和其他國家」）。
6. 【JSON 格式】：僅回傳以下 JSON 結構，不可加任何說明文字：
{{
  "titleZh": "台灣繁體中文標題",
  "cues": [
    {{"start": 0.40, "end": 6.20, "jp": "校正後的自然日文（含適當標點）", "zh": "自然道地的台灣繁體中文翻譯", "drop": false}}
  ]
}}

{extra_guide}
=== 新聞標題（日文） ===
{title_jp}

=== 官方新聞文字稿（專有名詞與漢字基準） ===
{article_block}

=== Whisper 詞級時間軸草稿字幕 ===
{json.dumps(draft_payload, ensure_ascii=False)}
"""

    parts = []
    if mp3_bytes and len(mp3_bytes) <= 12 * 1024 * 1024:
        parts.append(
            {
                "inline_data": {
                    "mime_type": "audio/mp3",
                    "data": base64.b64encode(mp3_bytes).decode("ascii"),
                }
            }
        )
    parts.append({"text": prompt})

    data, used_model = call_gemini_json(parts, timeout=110)
    # Fallback to text+article proofreading if audio inline_data was rejected
    if (not isinstance(data, dict) or not isinstance(data.get("cues"), list)) and len(parts) > 1:
        print("[gemini-fallback] retrying article+draft proofreading without audio inline_data", flush=True)
        data, used_model = call_gemini_json([{"text": prompt}], timeout=60)
    if not isinstance(data, dict) or not isinstance(data.get("cues"), list):
        return None, None, ""

    out_cues = []
    for item in data["cues"]:
        if not isinstance(item, dict) or item.get("drop"):
            continue
        jp = apply_jp_glossary(re.sub(r"\s+", "", str(item.get("jp") or "")).strip(), glossary)
        zh = str(item.get("zh") or "").strip()
        if len(jp) < 2:
            continue
        try:
            st = float(item.get("start", 0.0))
            en = float(item.get("end", st + 1.0))
        except Exception:
            continue
        out_cues.append({"start": st, "end": en, "jpPlain": jp, "zh": zh})

    out_cues = sanitize_cues_timeline(out_cues, duration)
    if len(out_cues) < max(2, len(raw_cues) // 3):
        print(f"[warn] Gemini returned too few cues ({len(out_cues)} vs {len(raw_cues)}), rejecting pass", flush=True)
        return None, None, ""

    title_zh = str(data.get("titleZh") or "").strip()
    return title_zh, out_cues, used_model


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

    if os.environ.get("GEMINI_API_KEY", "").strip():
        gloss_pairs = glossary.get("zhGlossary") or {}
        examples = (glossary.get("zhExamples") or [])[:10]
        hint_lines = []
        if gloss_pairs:
            hint_lines.append("指定台灣繁中術語對照：" + json.dumps(gloss_pairs, ensure_ascii=False))
        if examples:
            hint_lines.append("使用者校對過的翻譯風格範例：" + json.dumps(examples, ensure_ascii=False))
        extra_guide = ("\n".join(hint_lines) + "\n") if hint_lines else ""
        prompt = (
            "請將以下日本電視新聞語音逐字稿句子逐句翻譯成自然、道地的台灣繁體中文（嚴格禁止簡體字），"
            "僅回傳 JSON 字串陣列（長度須與輸入完全相同，勿加其他文字）：\n"
            + extra_guide
            + json.dumps(texts, ensure_ascii=False)
        )
        arr, _ = call_gemini_json([{"text": prompt}], timeout=35)
        if isinstance(arr, list) and len(arr) == len(texts):
            return [str(x or "").strip() for x in arr]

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


def is_valid_cached_video(v: dict, has_gemini: bool) -> bool:
    if REPROCESS_ALL:
        return False
    if v.get("streamType") != "hls":
        return False
    sync_mode = v.get("syncMode")
    if has_gemini:
        # Upgrade any older v5 videos to v6 Gemini multimodal automatically
        if sync_mode != "whisper_gemini_multimodal_v6":
            return False
    else:
        if sync_mode not in {"whisper_gemini_multimodal_v6", "whisper_word_exact_v6", "whisper_word_exact"}:
            return False
    cues = v.get("cues") or []
    if len(cues) < 3 or len(cues) > 65:
        return False
    # Reject any cached video with severe intro drop (> 7s) or empty zh
    if cues[0].get("start", 0.0) > 7.0:
        return False
    if any(not (c.get("zh") or "").strip() for c in cues):
        return False
    return True


def merge_user_verified_cues(new_cues: list, old_video: dict):
    """Preserves manually user-verified cues when a video is reprocessed."""
    if not old_video:
        return new_cues
    verified = [c for c in (old_video.get("cues") or []) if c.get("verifiedByUser")]
    if not verified:
        return new_cues
    for vc in verified:
        v_mid = (float(vc["start"]) + float(vc["end"])) / 2.0
        best = None
        best_dist = 2.0
        for nc in new_cues:
            n_mid = (float(nc["start"]) + float(nc["end"])) / 2.0
            dist = abs(n_mid - v_mid)
            if dist < best_dist:
                best_dist = dist
                best = nc
        if best is not None:
            best["jpPlain"] = vc["jpPlain"]
            best["zh"] = vc["zh"]
            best["verifiedByUser"] = True
    return new_cues


def main():
    has_gemini = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    glossary = load_json_safe(GLOSSARY_PATH, {"jpReplacements": {}, "zhGlossary": {}, "promptKeywords": [], "zhExamples": []})
    calib = load_json_safe(CALIB_PATH, {"globalOffsetSec": 0.0})
    global_offset = float(calib.get("globalOffsetSec") or 0.0)
    print(
        f"[v6] gemini={'ON' if has_gemini else 'OFF'} | reprocessAll={REPROCESS_ALL} | maxNew={MAX_NEW_PER_RUN} | "
        f"glossary=({len(glossary.get('jpReplacements', {}))} JP, {len(glossary.get('zhExamples', []))} ZH) | offset={global_offset:+.2f}s",
        flush=True,
    )

    old_by_id = {}
    existing_valid = {}
    if os.path.exists(OUT_PATH):
        try:
            old = json.load(open(OUT_PATH, encoding="utf-8"))
            for v in old.get("videos", []):
                old_by_id[v["videoId"]] = v
                if is_valid_cached_video(v, has_gemini):
                    existing_valid[v["videoId"]] = v
        except Exception:
            pass

    candidates = discover_tva_hls_videos()
    cand_by_id = {c["videoId"]: c for c in candidates}

    # Include any existing videos that need upgrading to v6 even if they scrolled off category page 1
    for vid, ov in old_by_id.items():
        if vid not in existing_valid and vid not in cand_by_id and ov.get("hlsUrl"):
            dur = get_hls_duration(ov["hlsUrl"])
            if MIN_DURATION_SEC <= dur <= MAX_DURATION_SEC:
                art_text = fetch_article_text_by_url(ov.get("articleUrl", ""))
                candidates.append(
                    {
                        "videoId": vid,
                        "category": ov.get("category", "社会"),
                        "channelKey": ov.get("channelKey", ov.get("category", "社会")),
                        "channelShort": ov.get("channelShort", f"テレ朝・{ov.get('category', '社会')}"),
                        "channelName": ov.get("channelName", f"テレ朝NEWS（{ov.get('category', '社会')}）"),
                        "titleJp": ov.get("titleJp", ""),
                        "publishedAt": ov.get("publishedAt", ""),
                        "thumbnail": ov.get("thumbnail", ""),
                        "articleUrl": ov.get("articleUrl", ""),
                        "hlsUrl": ov.get("hlsUrl", ""),
                        "duration": round(dur, 1),
                        "promptHint": art_text[:180],
                        "articleText": art_text,
                    }
                )

    candidates.sort(key=lambda x: x.get("publishedAt", ""), reverse=True)
    new_candidates = [c for c in candidates if c["videoId"] not in existing_valid]

    # Balanced category round-robin selection up to MAX_NEW_PER_RUN
    picked_new = []
    for _ in range(5):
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
    merged = dict(existing_valid)
    gemini_used_count = 0

    if picked_new:
        model = None

        for idx_item, item in enumerate(picked_new, 1):
            vid = item["videoId"]
            try:
                old_v = old_by_id.get(vid)
                can_reuse_v6_asr = (
                    has_gemini
                    and not REPROCESS_ALL
                    and old_v is not None
                    and old_v.get("syncMode") == "whisper_word_exact_v6"
                    and len(old_v.get("cues") or []) >= 3
                    and float((old_v.get("cues") or [{}])[0].get("start", 99.0)) <= 6.5
                )

                if can_reuse_v6_asr:
                    print(f"[gemini-upgrade {idx_item}/{len(picked_new)}] {vid} ({item['category']}, {old_v['duration']}s): reusing v6 Whisper timestamps + MP3", flush=True)
                    raw_cues = [
                        {"start": float(c["start"]), "end": float(c["end"]), "jpPlain": c["jpPlain"]}
                        for c in old_v["cues"]
                    ]
                    real_dur = float(old_v["duration"])
                    mp3_bytes = download_hls_mp3(item["hlsUrl"])
                    audio_stats = {"firstSpeechSec": float(old_v.get("audioFirstSpeechSec") or 0.0)}
                else:
                    if model is None:
                        print(f"[whisper] loading '{WHISPER_MODEL_NAME}' (int8, zero-drop word_timestamps=True)...", flush=True)
                        model = WhisperModel(WHISPER_MODEL_NAME, device="cpu", compute_type="int8")
                    print(f"[asr {idx_item}/{len(picked_new)}] {vid} ({item['category']}, {item['duration']}s): {item['titleJp'][:42]}", flush=True)
                    raw_cues, real_dur, mp3_bytes, audio_stats = transcribe_hls_audio(
                        model, item["hlsUrl"], item["titleJp"], item["promptHint"], glossary, global_offset
                    )

                if len(raw_cues) < 3 or len(raw_cues) > 65:
                    print(f"[skip] {vid}: cue count out of bounds ({len(raw_cues)})", flush=True)
                    continue

                title_zh = ""
                final_cues = None
                used_gemini_model = ""

                if has_gemini:
                    art_text = item.get("articleText") or fetch_article_text_by_url(item.get("articleUrl", ""))
                    title_zh, final_cues, used_gemini_model = gemini_proofread_and_translate(
                        item["titleJp"],
                        art_text,
                        raw_cues,
                        real_dur,
                        mp3_bytes,
                        glossary,
                    )
                    # Gentle pacing for Gemini free-tier RPM stability
                    time.sleep(1.5)

                if final_cues:
                    gemini_used_count += 1
                    sync_mode = "whisper_gemini_multimodal_v6"
                    translator_label = f"Whisper 詞級對軸 + {used_gemini_model} 音訊/新聞稿雙重校對"
                    final_cues = merge_user_verified_cues(final_cues, old_v)
                    missing_zh_idxs = [i for i, c in enumerate(final_cues) if not c.get("zh")]
                    if missing_zh_idxs:
                        fixed_zhs = translate_batch([final_cues[i]["jpPlain"] for i in missing_zh_idxs], glossary)
                        for mi, z in zip(missing_zh_idxs, fixed_zhs):
                            final_cues[mi]["zh"] = z
                    if not title_zh:
                        title_zh = translate_batch([item["titleJp"]], glossary)[0]
                elif can_reuse_v6_asr and old_v:
                    # Keep existing v6 video intact if Gemini temporarily failed
                    merged[vid] = old_v
                    continue
                else:
                    sync_mode = "whisper_word_exact_v6"
                    translator_label = f"Whisper ({WHISPER_MODEL_NAME}) 零漏句詞級對軸 + 校對詞庫"
                    all_jp = [item["titleJp"]] + [c["jpPlain"] for c in raw_cues]
                    zh_list = translate_batch(all_jp, glossary)
                    title_zh = zh_list[0]
                    final_cues = [
                        {"start": c["start"], "end": c["end"], "jpPlain": c["jpPlain"], "zh": zh_list[i + 1]}
                        for i, c in enumerate(raw_cues)
                    ]
                    final_cues = merge_user_verified_cues(final_cues, old_v)

                title_ruby = annotate_furigana(kks, item["titleJp"])
                built_cues = []
                for cid, c in enumerate(final_cues):
                    cue_obj = {
                        "id": cid,
                        "speaker": "",
                        "start": c["start"],
                        "end": c["end"],
                        "exactTimestamps": True,
                        "jpPlain": c["jpPlain"],
                        "jpRuby": annotate_furigana(kks, c["jpPlain"]),
                        "zh": c.get("zh", ""),
                    }
                    if c.get("verifiedByUser"):
                        cue_obj["verifiedByUser"] = True
                    built_cues.append(cue_obj)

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
                    "titleRuby": title_ruby,
                    "titleZh": title_zh,
                    "translator": translator_label,
                    "syncMode": sync_mode,
                    "audioFirstSpeechSec": audio_stats["firstSpeechSec"],
                    "cues": built_cues,
                }
                zh_ok = sum(1 for c in built_cues if c["zh"])
                first_st = built_cues[0]["start"] if built_cues else -1
                print(
                    f"[done] {vid} ({sync_mode}) -> {len(built_cues)} cues, first={first_st:.2f}s "
                    f"(speech={audio_stats['firstSpeechSec']:.1f}s), zh={zh_ok}/{len(built_cues)}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[err] {vid} failed: {exc}", flush=True)

    # Retain any old valid fallback videos if we didn't reach archive size yet
    if len(merged) < MAX_ARCHIVE_VIDEOS:
        for vid, ov in old_by_id.items():
            if vid not in merged and ov.get("streamType") == "hls" and len(ov.get("cues") or []) >= 3:
                merged[vid] = ov

    final_videos = sorted(merged.values(), key=lambda x: x.get("publishedAt", ""), reverse=True)[:MAX_ARCHIVE_VIDEOS]
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    sync_engine = (
        f"whisper-{WHISPER_MODEL_NAME}-gemini-multimodal-v6"
        if (has_gemini and (gemini_used_count > 0 or any(v.get("syncMode") == "whisper_gemini_multimodal_v6" for v in final_videos)))
        else f"faster-whisper-{WHISPER_MODEL_NAME}-word-v6"
    )
    payload = {
        "updatedAt": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "syncEngine": sync_engine,
        "glossaryFeedbackCount": glossary.get("feedbackCount", 0),
        "globalOffsetSec": global_offset,
        "count": len(final_videos),
        "videos": final_videos,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Wrote {len(final_videos)} v6 videos ({gemini_used_count} newly Gemini-proofread) to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
