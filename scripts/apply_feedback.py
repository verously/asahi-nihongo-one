#!/usr/bin/env python3
"""
Applies structured subtitle feedback from GitHub Issues ([字幕回報]):
1. Immediately patches data/videos.json (start/end, jpPlain, regenerated pykakasi jpRuby, zh).
2. Learns Japanese homophone corrections & proper nouns into data/corrections_glossary.json
   for future Whisper prompts & post-processing.
3. Learns parallel JP->ZH translation examples for Gemini/translation guidance.
4. Updates timing calibration statistics in data/sync_calibration.json.
"""

import datetime
import difflib
import json
import os
import re
import sys
import pykakasi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEOS_PATH = os.path.join(ROOT, "data", "videos.json")
GLOSSARY_PATH = os.path.join(ROOT, "data", "corrections_glossary.json")
CALIB_PATH = os.path.join(ROOT, "data", "sync_calibration.json")
REPLY_PATH = os.environ.get("FEEDBACK_REPLY_PATH", "/tmp/feedback_reply.md")

KANJI_RE = re.compile(r"[\u4e00-\u9fff々]")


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


def annotate_furigana(text: str) -> str:
    if not text:
        return ""
    kks = pykakasi.kakasi()
    norm = text.replace("｢", "「").replace("｣", "」").replace("＝", " = ")
    return "".join(trim_okurigana(item.get("orig", ""), item.get("hira", "")) for item in kks.convert(norm))


def extract_json_payload(issue_body: str) -> dict:
    m = re.search(r"```json\s*(\{[\s\S]*?\})\s*```", issue_body)
    if not m:
        raise ValueError("Issue body does not contain a valid ```json ... ``` feedback block.")
    return json.loads(m.group(1))


def learn_jp_replacements(orig: str, fixed: str, glossary: dict) -> list:
    """Extracts safe compound-level ASR typo -> corrected Kanji pairs."""
    learned = []
    if not orig or not fixed or orig == fixed:
        return learned
    sm = difflib.SequenceMatcher(None, orig, fixed)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "replace":
            # Expand 1-char diffs to surrounding Kanji compound so e.g. 問->文 learns 問部科学->文部科学
            a1, a2, b1, b2 = i1, i2, j1, j2
            if (a2 - a1) < 2 or (b2 - b1) < 2:
                while a1 > 0 and b1 > 0 and orig[a1 - 1] == fixed[b1 - 1] and KANJI_RE.match(orig[a1 - 1]):
                    a1 -= 1
                    b1 -= 1
                while a2 < len(orig) and b2 < len(fixed) and orig[a2] == fixed[b2] and KANJI_RE.match(orig[a2]):
                    a2 += 1
                    b2 += 1
            bad = orig[a1:a2].strip()
            good = fixed[b1:b2].strip()
            if 2 <= len(bad) <= 10 and 2 <= len(good) <= 10 and bad != good:
                glossary.setdefault("jpReplacements", {})[bad] = good
                learned.append(f"`{bad}` → `{good}`")
                if KANJI_RE.search(good) and good not in glossary.setdefault("promptKeywords", []):
                    glossary["promptKeywords"].append(good)
    return learned


def main():
    issue_body = os.environ.get("ISSUE_BODY", "")
    if not issue_body and len(sys.argv) > 1:
        issue_body = open(sys.argv[1], encoding="utf-8").read()

    fb = extract_json_payload(issue_body)
    video_id = fb.get("videoId", "")
    cue_id = fb.get("cueId")
    new_jp = (fb.get("jpCorrected") or "").strip()
    new_zh = (fb.get("zhCorrected") or "").strip()
    delta_sec = float(fb.get("deltaSec") or 0.0)
    apply_all_offset = bool(fb.get("applyOffsetToWholeVideo", False))
    issue_types = fb.get("issueTypes") or []
    note = (fb.get("note") or "").strip()

    videos_data = json.load(open(VIDEOS_PATH, encoding="utf-8"))
    glossary = json.load(open(GLOSSARY_PATH, encoding="utf-8"))
    calib = json.load(open(CALIB_PATH, encoding="utf-8"))

    actions_taken = []
    target_video = next((v for v in videos_data.get("videos", []) if v.get("videoId") == video_id), None)

    if target_video:
        cues = target_video.get("cues", [])
        if apply_all_offset and abs(delta_sec) >= 0.05:
            for c in cues:
                c["start"] = round(max(0.0, float(c["start"]) + delta_sec), 2)
                c["end"] = round(max(c["start"] + 0.3, float(c["end"]) + delta_sec), 2)
            actions_taken.append(f"已將整支影片 `{video_id}` 所有字幕時間軸微調 `{delta_sec:+.2f}s`")

        target_cue = next((c for c in cues if c.get("id") == cue_id), None)
        if target_cue:
            orig_jp = target_cue.get("jpPlain", "")
            orig_zh = target_cue.get("zh", "")

            if not apply_all_offset and abs(delta_sec) >= 0.05:
                target_cue["start"] = round(max(0.0, float(target_cue["start"]) + delta_sec), 2)
                target_cue["end"] = round(max(target_cue["start"] + 0.3, float(target_cue["end"]) + delta_sec), 2)
                actions_taken.append(f"已微調第 #{cue_id + 1} 句時間軸 `{delta_sec:+.2f}s`（現為 `{target_cue['start']}s–{target_cue['end']}s`）")

            if new_jp and new_jp != orig_jp:
                target_cue["jpPlain"] = new_jp
                target_cue["jpRuby"] = annotate_furigana(new_jp)
                target_cue["verifiedByUser"] = True
                actions_taken.append(f"已修正第 #{cue_id + 1} 句日文並重新生成振假名")
                learned_pairs = learn_jp_replacements(orig_jp, new_jp, glossary)
                if learned_pairs:
                    actions_taken.append("已自動學習日文校正詞庫：" + "、".join(learned_pairs))

            if new_zh and new_zh != orig_zh:
                target_cue["zh"] = new_zh
                target_cue["verifiedByUser"] = True
                actions_taken.append(f"已修正第 #{cue_id + 1} 句繁體中文翻譯")
                examples = glossary.setdefault("zhExamples", [])
                jp_ref = new_jp or orig_jp
                examples = [e for e in examples if e.get("jp") != jp_ref]
                examples.insert(0, {"jp": jp_ref, "zh": new_zh})
                glossary["zhExamples"] = examples[:60]
                actions_taken.append("已將此句加入雙語翻譯訓練範例庫（供後續 AI 翻譯 few-shot 參考）")
    else:
        actions_taken.append(f"影片 `{video_id}` 已不在目前最新清單中，僅記錄回饋規則至訓練詞庫")
        if fb.get("jpOriginal") and new_jp and fb.get("jpOriginal") != new_jp:
            learned_pairs = learn_jp_replacements(fb["jpOriginal"], new_jp, glossary)
            if learned_pairs:
                actions_taken.append("已自動學習日文校正詞庫：" + "、".join(learned_pairs))

    # Update timing calibration statistics when timing feedback was reported
    if abs(delta_sec) >= 0.1 and abs(delta_sec) <= 5.0:
        samples = calib.setdefault("samples", [])
        samples.append(
            {
                "videoId": video_id,
                "category": target_video.get("category", "") if target_video else "",
                "deltaSec": round(delta_sec, 2),
                "at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
        )
        calib["samples"] = samples[-50:]
        # Compute damped median global offset once >= 3 samples exist
        if len(calib["samples"]) >= 3:
            vals = sorted(s["deltaSec"] for s in calib["samples"])
            mid = vals[len(vals) // 2]
            calib["globalOffsetSec"] = round(max(-1.5, min(1.5, mid * 0.5)), 2)
            actions_taken.append(f"已更新全域對軸校準偏移值為 `{calib['globalOffsetSec']:+.2f}s`")

    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    glossary["updatedAt"] = now_iso
    glossary["feedbackCount"] = int(glossary.get("feedbackCount", 0)) + 1
    calib["updatedAt"] = now_iso

    with open(VIDEOS_PATH, "w", encoding="utf-8") as f:
        json.dump(videos_data, f, ensure_ascii=False, indent=2)
    with open(GLOSSARY_PATH, "w", encoding="utf-8") as f:
        json.dump(glossary, f, ensure_ascii=False, indent=2)
    with open(CALIB_PATH, "w", encoding="utf-8") as f:
        json.dump(calib, f, ensure_ascii=False, indent=2)

    reply_lines = [
        "### ✅ 字幕回饋已自動套用並寫入訓練詞庫！",
        "",
        *[f"- {a}" for a in (actions_taken or ["已記錄本次回饋。"])],
    ]
    if issue_types:
        reply_lines.append(f"- 回報類型：`{', '.join(issue_types)}`")
    if note:
        reply_lines.append(f"- 備註：{note}")
    reply_lines.extend(["", "GitHub Pages 約 20 秒內會自動更新上線。"])

    with open(REPLY_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(reply_lines))
    print("\n".join(reply_lines))


if __name__ == "__main__":
    main()
