#!/usr/bin/env python3
"""
Fetches latest public Japanese news videos from ANNnewsCH (TV Asahi) and
The Asahi Shimbun official YouTube Atom RSS feeds, extracts official broadcast
scripts (plus linked public Asahi article paragraphs when available),
annotates Furigana with pykakasi, translates sentences to Traditional Chinese
(zh-TW, optionally via GEMINI_API_KEY), and writes data/videos.json.
"""

import datetime
import html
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
        "key": "asahi",
        "name": "朝日新聞社公式（@asahicom）",
        "shortName": "朝日新聞公式",
        "id": "UCMKvT0YVLufHMdGLH89J1oA",
    },
]

NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "yt": "http://www.youtube.com/xml/schemas/2015",
    "media": "http://search.yahoo.com/mrss/",
}

KANJI_RE = re.compile(r"[\u4e00-\u9fff々]")
OUT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "videos.json")
MAX_VIDEOS_TOTAL = 12
MAX_CUES_PER_VIDEO = 18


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


def clean_description(raw_desc: str):
    asahi_match = re.search(r"https?://www\.asahi\.com/articles/[A-Z0-9]+\.html", raw_desc)
    article_url = asahi_match.group(0) if asahi_match else ""

    body = re.split(
        r"【最新記事】|【朝日新聞で読む】|【高市政権まとめ】|\[テレ朝NEWS\]|▼|＝＝＝＝|----+",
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
        if any(
            skip in line
            for skip in [
                "※この映像にはナレーションはありません",
                "会見の模様をノーカットで配信",
                "関連するニュースをお伝えします",
                "https://",
                "http://",
            ]
        ):
            continue
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines), article_url


def split_sentences(raw_text: str):
    blocks = [b.strip() for b in re.split(r"\n+", raw_text) if b.strip()]
    sentences = []
    pending_speaker = ""

    for block in blocks:
        if block.startswith("■"):
            sentences.append({"text": block.lstrip("■").strip(), "speaker": "見出し"})
            pending_speaker = ""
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


def fetch_public_asahi_paragraphs(article_url: str):
    if not article_url.startswith("https://www.asahi.com/articles/"):
        return []
    try:
        req = urllib.request.Request(
            article_url, headers={"User-Agent": "Mozilla/5.0 (compatible; AsahiNihongoOne/1.0)"}
        )
        raw = urllib.request.urlopen(req, timeout=4).read().decode("utf-8", "ignore")
        cleaned = re.sub(r"<script\b[^>]*>.*?</script>", "", raw, flags=re.S | re.I)
        cleaned = re.sub(r"<style\b[^>]*>.*?</style>", "", cleaned, flags=re.S | re.I)
        blocked = [
            "朝日新聞デジタル", "有料会員", "ログイン", "著作権", "無断転載",
            "ブラウザ", "Cookie", "ニュースレター", "おすすめ記事", "関連記事",
            "購読", "アプリで読む", "シェアする", "[PR]",
        ]
        paras = []
        for m in re.findall(r"<p\b[^>]*>(.*?)</p>", cleaned, flags=re.S | re.I):
            txt = html.unescape(re.sub(r"<[^>]+>", "", m))
            for line in txt.splitlines():
                t = re.sub(r"\s+", " ", line).strip()
                if len(t) >= 25 and "。" in t and not any(b in t for b in blocked) and t not in paras:
                    paras.append(t)
        return paras[:6]
    except Exception:
        return []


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
    req = urllib.request.Request(url, headers={"User-Agent": "AsahiNihongoOne/1.0"})
    xml_bytes = urllib.request.urlopen(req, timeout=15).read()
    root = ET.fromstring(xml_bytes)
    items = []
    for entry in root.findall("atom:entry", NS):
        vid = entry.findtext("yt:videoId", "", NS).strip()
        title = entry.findtext("atom:title", "", NS).strip()
        published = entry.findtext("atom:published", "", NS).strip()
        raw_desc = entry.findtext("media:group/media:description", "", NS) or ""
        if not vid or not title:
            continue
        if re.search(r"【ライブ】|【国会ライブ】|【LIVE】|ニュースまとめ.*LIVE", title):
            continue

        script_text, article_url = clean_description(raw_desc)
        sent_objs = split_sentences(script_text)
        if len(sent_objs) < 2 and not article_url:
            continue

        items.append(
            {
                "videoId": vid,
                "channelKey": ch["key"],
                "channelName": ch["name"],
                "channelShort": ch["shortName"],
                "titleJp": title,
                "publishedAt": published,
                "articleUrl": article_url,
                "scriptText": script_text,
                "thumbnail": f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg",
                "sentObjs": sent_objs,
            }
        )
    print(f"[rss] {ch['key']}: {len(items)} candidate videos", flush=True)
    return items


def main():
    existing_by_id = {}
    if os.path.exists(OUT_PATH):
        try:
            old = json.load(open(OUT_PATH, encoding="utf-8"))
            for v in old.get("videos", []):
                if v.get("videoId") and v.get("cues"):
                    existing_by_id[v["videoId"]] = v
        except Exception:
            pass

    all_raw = []
    for ch in CHANNELS:
        try:
            all_raw.extend(fetch_channel_entries(ch))
        except Exception as exc:
            print(f"[warn] Failed to fetch {ch['key']}: {exc}", flush=True)

    all_raw.sort(key=lambda x: x["publishedAt"], reverse=True)
    selected = all_raw[:MAX_VIDEOS_TOTAL]

    kks = pykakasi.kakasi()
    translator_label = "Gemini AI + pykakasi" if os.environ.get("GEMINI_API_KEY") else "繁中自動翻譯 + pykakasi 振假名"

    final_videos = []
    for item in selected:
        vid = item["videoId"]
        if vid in existing_by_id and all(c.get("zh") for c in existing_by_id[vid].get("cues", [])):
            final_videos.append(existing_by_id[vid])
            print(f"[cache] {vid} ({item['channelShort']})", flush=True)
            continue

        sent_objs = item["sentObjs"]
        if item["articleUrl"] and len(item.get("scriptText", "")) < 180:
            extra_paras = fetch_public_asahi_paragraphs(item["articleUrl"])
            if len(extra_paras) >= 2:
                sent_objs = split_sentences("\n".join(extra_paras))
        if len(sent_objs) < 2:
            continue
        all_jp = [item["titleJp"]] + [s["text"] for s in sent_objs]
        zh_list = translate_batch(all_jp)
        ruby_list = [annotate_furigana(kks, t) for t in all_jp]

        final_videos.append(
            {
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
        )
        print(f"[fresh] {vid} ({item['channelShort']}) -> {len(sent_objs)} cues")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    payload = {
        "updatedAt": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "count": len(final_videos),
        "videos": final_videos,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Wrote {len(final_videos)} videos to {OUT_PATH}")


if __name__ == "__main__":
    main()
