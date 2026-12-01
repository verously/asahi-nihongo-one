#!/usr/bin/env python3
"""
Fetches verified straight-news Japanese TV broadcast videos from ANNnewsCH (TV Asahi)
and TBS NEWS DIG official YouTube Atom RSS feeds.

Strict Verbatim Quality Filter:
- Only accepts straight-news announcer broadcasts whose official RSS description is
  written in spoken Japanese broadcast style (です・ます), matching the video narration.
- Excludes talk shows / magazine segments (e.g., ワイド！スクランブル, スーパーJチャンネル,
  モーニングショー, グッド！モーニング, 報道ステーション), #shorts excerpts, livestreams,
  silent/entertainment clips, and rewritten multi-section web columns (■ headings).
- Never truncates valid broadcast scripts and preserves a rolling archive of up to 14
  verified videos in data/videos.json.
"""

import datetime
import json
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import pykakasi

CHANNELS = [
    {
        "key": "ann",
        "name": "ANNnewsCH（テレビ朝日報道局）",
        "shortName": "ANN テレ朝",
        "id": "UCGCZAYq5Xxojl_tSXcVJhiQ",
    },
    {
        "key": "tbs",
        "name": "TBS NEWS DIG",
        "shortName": "TBS NEWS",
        "id": "UC6AG81pAkf6Lbi_1VC5NmPA",
    },
]

NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "yt": "http://www.youtube.com/xml/schemas/2015",
    "media": "http://search.yahoo.com/mrss/",
}

KANJI_RE = re.compile(r"[\u4e00-\u9fff々]")
OUT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "videos.json")
MAX_ARCHIVE_VIDEOS = 14
MAX_CUES_PER_VIDEO = 40

# Title patterns that indicate talk shows, studio panels, shorts excerpts, or non-verbatim clips
EXCLUDED_TITLE_RE = re.compile(
    r"【(?:ワイド！スクランブル|スーパーJチャンネル|グッド！モーニング|羽鳥慎一モーニングショー|"
    r"報道ステーション|ABEMA|ニュースまとめ|ニュースライブ|見逃し配信|現場空撮|ライブ|LIVE|"
    r"予告動画|特集|解説|検証)】|#shorts|＜芸能動画＞|\[LIVE\]|【LIVE】",
    re.I,
)

DESU_MASU_RE = re.compile(r"(?:です|ます|ました|ません|でしょう|ということです|としています|みられます)[。！？]")
DA_DEARU_RE = re.compile(r"(?:だ|である|だった|という|ている|ていた)[。]")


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
    parts = []
    for item in kks.convert(norm):
        parts.append(trim_okurigana(item.get("orig", ""), item.get("hira", "")))
    return "".join(parts)


def clean_description(raw_desc: str) -> str:
    body = re.split(
        r"【最新記事】|【朝日新聞で読む】|【高市政権まとめ】|\[テレ朝NEWS\]|▼|◇|＝＝＝＝|----+|\nhttps?://",
        raw_desc,
        maxsplit=1,
    )[0].strip()

    cleaned_lines = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.match(r"^https?://", line) or line.startswith("#"):
            continue
        if "https://" in line or "http://" in line:
            continue
        # Strip trailing copyright credits like （C）CABLE NEWS NETWORK 2026
        line = re.sub(r"[（(]C[）)].*$", "", line).strip()
        if not line:
            continue
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def is_verbatim_straight_news(title: str, raw_desc: str, cleaned_text: str) -> tuple[bool, str]:
    if EXCLUDED_TITLE_RE.search(title):
        return False, "excluded_show_or_live_or_shorts"
    if "※この映像にはナレーションはありません" in raw_desc:
        return False, "no_narration_clip"
    if "■" in cleaned_text:
        return False, "multi_section_web_column"
    if len(cleaned_text) < 150 or len(cleaned_text) > 1250:
        return False, f"length_out_of_range({len(cleaned_text)})"

    desu_masu = len(DESU_MASU_RE.findall(cleaned_text))
    da_dearu = len(DA_DEARU_RE.findall(cleaned_text))
    if desu_masu < 3:
        return False, f"too_few_desu_masu({desu_masu})"
    if da_dearu > desu_masu:
        return False, f"written_essay_style(dm={desu_masu},da={da_dearu})"

    return True, f"ok(dm={desu_masu},da={da_dearu})"


def split_sentences(raw_text: str):
    blocks = [b.strip() for b in re.split(r"\n+", raw_text) if b.strip()]
    sentences = []
    pending_speaker = ""

    for block in blocks:
        if block.startswith("■"):
            continue

        is_speaker = len(block) <= 28 and not re.search(r"[。！？!?「」｢｣]", block)
        if is_speaker:
            pending_speaker = block
            continue

        split_block = re.sub(r"([。！？])(?![」』）｣])", r"\1\n", block)
        for part in split_block.splitlines():
            p = part.strip()
            if len(p) >= 4:
                sentences.append({"text": p, "speaker": pending_speaker})
                pending_speaker = ""

    return sentences[:MAX_CUES_PER_VIDEO]


def normalize_title_key(title: str) -> str:
    t = re.sub(r"【[^】]+】|\([^)]+\)|（[^）]+）|｜.*$|#.*$", "", title)
    t = re.sub(r"[\s　「」『』“”\"'…・]", "", t)
    return t[:18]


def translate_single(text: str) -> str:
    if not text.strip():
        return ""
    try:
        url = (
            "https://translate.googleapis.com/translate_a/single"
            f"?client=gtx&sl=ja&tl=zh-TW&dt=t&q={urllib.parse.quote(text)}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        data = json.loads(urllib.request.urlopen(req, timeout=12).read().decode("utf-8"))
        if isinstance(data, list) and data and isinstance(data[0], list):
            return "".join(seg[0] or "" for seg in data[0]).strip()
    except Exception:
        pass
    return ""


def translate_batch(texts):
    if not texts:
        return []

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if gemini_key:
        try:
            prompt = (
                "請將以下日本新聞日文句子逐句翻譯成自然、流暢的台灣繁體中文，"
                "嚴格回傳 JSON 字串陣列（長度須與輸入完全相同，勿加任何其他說明）：\n"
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
            res = json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"))
            raw = res["candidates"][0]["content"]["parts"][0]["text"]
            arr = json.loads(raw)
            if isinstance(arr, list) and len(arr) == len(texts):
                return arr
        except Exception:
            pass

    out = [""] * len(texts)
    chunks = []
    cur, cur_len = [], 0
    for i, t in enumerate(texts):
        clean = re.sub(r"\s+", " ", t or "").strip()
        if cur and cur_len + len(clean) > 850:
            chunks.append(cur)
            cur, cur_len = [], 0
        cur.append((i, clean))
        cur_len += len(clean) + 1
    if cur:
        chunks.append(cur)

    for chunk in chunks:
        joined = "\n".join(c[1] for c in chunk)
        tr = translate_single(joined)
        lines = [l.strip() for l in tr.splitlines() if l.strip()]
        if len(lines) == len(chunk):
            for (idx, _), zh in zip(chunk, lines):
                out[idx] = zh
        else:
            for idx, txt in chunk:
                out[idx] = translate_single(txt)
    return out


def fetch_channel_entries(ch):
    url = f"https://www.youtube.com/feeds/videos.xml?channel_id={ch['id']}"
    req = urllib.request.Request(url, headers={"User-Agent": "AsahiNihongoOne/2.0"})
    xml_bytes = urllib.request.urlopen(req, timeout=15).read()
    root = ET.fromstring(xml_bytes)
    items = []
    skipped = 0
    for entry in root.findall("atom:entry", NS):
        vid = entry.findtext("yt:videoId", "", NS).strip()
        title = entry.findtext("atom:title", "", NS).strip()
        published = entry.findtext("atom:published", "", NS).strip()
        raw_desc = entry.findtext("media:group/media:description", "", NS) or ""
        if not vid or not title:
            continue

        cleaned = clean_description(raw_desc)
        ok, reason = is_verbatim_straight_news(title, raw_desc, cleaned)
        if not ok:
            skipped += 1
            print(f"[skip] {vid} ({ch['key']}) {reason} | {title[:45]}", flush=True)
            continue

        sent_objs = split_sentences(cleaned)
        if len(sent_objs) < 3:
            skipped += 1
            continue

        items.append(
            {
                "videoId": vid,
                "channelKey": ch["key"],
                "channelName": ch["name"],
                "channelShort": ch["shortName"],
                "titleJp": title,
                "publishedAt": published,
                "articleUrl": "",
                "thumbnail": f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg",
                "sentObjs": sent_objs,
                "syncMode": "straight_news_verbatim",
            }
        )
    print(f"[rss] {ch['key']}: {len(items)} verified straight-news, {skipped} filtered out", flush=True)
    return items


def validate_cached_video(v: dict) -> bool:
    """Re-validates cached archive entries so legacy mismatched clips are purged."""
    if v.get("channelKey") not in {"ann", "tbs"}:
        return False
    title = v.get("titleJp", "")
    cues = v.get("cues", [])
    if not cues or len(cues) < 3:
        return False
    if any(c.get("speaker") == "見出し" for c in cues):
        return False
    if not all(c.get("zh") for c in cues):
        return False
    joined = "\n".join(c.get("jpPlain", "") for c in cues)
    ok, _ = is_verbatim_straight_news(title, joined, joined)
    return ok


def main():
    existing_valid = {}
    if os.path.exists(OUT_PATH):
        try:
            old = json.load(open(OUT_PATH, encoding="utf-8"))
            for v in old.get("videos", []):
                if v.get("videoId") and validate_cached_video(v):
                    existing_valid[v["videoId"]] = v
                else:
                    print(f"[purge] removed non-verbatim cached video: {v.get('videoId')} | {v.get('titleJp', '')[:42]}", flush=True)
        except Exception:
            pass

    fresh_raw = []
    for ch in CHANNELS:
        try:
            fresh_raw.extend(fetch_channel_entries(ch))
        except Exception as exc:
            print(f"[warn] Failed to fetch {ch['key']}: {exc}", flush=True)

    kks = pykakasi.kakasi()
    translator_label = "Gemini AI + pykakasi" if os.environ.get("GEMINI_API_KEY") else "繁中自動翻譯 + pykakasi 振假名"

    merged_by_id = dict(existing_valid)
    for item in fresh_raw:
        vid = item["videoId"]
        if vid in merged_by_id:
            print(f"[cache] {vid} ({item['channelShort']})", flush=True)
            continue

        sent_objs = item["sentObjs"]
        all_jp = [item["titleJp"]] + [s["text"] for s in sent_objs]
        zh_list = translate_batch(all_jp)
        ruby_list = [annotate_furigana(kks, t) for t in all_jp]

        merged_by_id[vid] = {
            "videoId": vid,
            "channelKey": item["channelKey"],
            "channelName": item["channelName"],
            "channelShort": item["channelShort"],
            "publishedAt": item["publishedAt"],
            "articleUrl": item["articleUrl"],
            "thumbnail": item["thumbnail"],
            "titleJp": item["titleJp"],
            "titleRuby": ruby_list[0],
            "titleZh": zh_list[0],
            "translator": translator_label,
            "syncMode": "straight_news_verbatim",
            "cues": [
                {
                    "id": idx,
                    "speaker": s["speaker"],
                    "jpPlain": s["text"],
                    "jpRuby": ruby_list[idx + 1],
                    "zh": zh_list[idx + 1],
                }
                for idx, s in enumerate(sent_objs)
            ],
        }
        print(f"[fresh] {vid} ({item['channelShort']}) -> {len(sent_objs)} cues", flush=True)

    # Sort newest first and deduplicate identical stories
    sorted_all = sorted(merged_by_id.values(), key=lambda x: x.get("publishedAt", ""), reverse=True)
    final_videos = []
    seen_titles = set()
    for v in sorted_all:
        key = normalize_title_key(v.get("titleJp", ""))
        if key in seen_titles:
            continue
        seen_titles.add(key)
        final_videos.append(v)
        if len(final_videos) >= MAX_ARCHIVE_VIDEOS:
            break

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    payload = {
        "updatedAt": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "count": len(final_videos),
        "videos": final_videos,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Wrote {len(final_videos)} verified straight-news videos to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
