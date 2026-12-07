#!/usr/bin/env python3
"""
Automated QA & Bug-Detection Gate for Asahi / TV Asahi Bilingual News Videos
============================================================================
Audits every video in data/videos.json for:
1. HLS stream availability (HTTP 200 + #EXTM3U)
2. Timeline integrity (monotonic, non-overlapping, bounded within duration)
3. Real audio energy vs subtitle coverage (--check-audio):
   - Flags missing intro speech (first cue > first_speech + 3.5s)
   - Flags mid-video speech gaps (loud audio >= 4.5s with no subtitle)
4. Japanese ASR quality (hallucinations, consecutive duplicates, known homophone glitches)
5. Traditional Chinese (zh-TW) quality (no empty zh, no Simplified-only characters)

Writes data/qa_report.json, embeds qaSummary into data/videos.json, and emits a
Markdown summary to $GITHUB_STEP_SUMMARY when running inside GitHub Actions.
"""

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
import wave
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEOS_PATH = os.path.join(ROOT, "data", "videos.json")
REPORT_PATH = os.path.join(ROOT, "data", "qa_report.json")
SAMPLE_RATE = 16000

UA = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "*/*",
}

# Strictly Simplified-only Chinese characters that never belong in Taiwanese Traditional Chinese
SIMP_ONLY_CHARS = set(
    "这个国为发体关进经济战导弹总统报调议员长军机场车门网电视话说请让给从对时间东亚湾际处确认称将应该还过会样现产业亿华举办击坠毁枪伤诉证据财税贸价涨跌银债购买卖资疗药学区县岛陆峡舰飞"
    "与无来点当没后里"
)
# Exclude characters that are valid in Traditional Chinese contexts (后=皇后, 里=公里, 当/没/与/无/来/点 are simp-only)
SIMP_ONLY_CHARS -= set("后里")

HALLUCINATION_STRINGS = (
    "ご視聴ありがとうございました",
    "チャンネル登録",
    "字幕制作",
    "最後までご覧",
)

KNOWN_HOMOPHONE_GLITCHES = (
    "計算障",
    "別乗",
    "追落",
    "誤者",
    "アメリカ軍の5社",
    "予算用操作",
    "福川省",
    "愛前コット",
    "地帯空誘導団",
    "109家電影院",
    "和其他國家",
)


def check_hls_ok(url: str) -> tuple[bool, str]:
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=10) as resp:
            code = resp.getcode()
            head = resp.read(256).decode("utf-8", "ignore")
            if code == 200 and "#EXTM3U" in head:
                return True, "HTTP 200"
            return False, f"HTTP {code} (invalid m3u8)"
    except Exception as exc:
        return False, str(exc)[:80]


def detect_audio_gaps(hls_url: str, cues: list):
    """Downloads 16kHz mono WAV and checks real speech onset & uncovered loud speech spans."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = tf.name
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", hls_url, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), wav_path],
            check=True,
            timeout=90,
        )
        with wave.open(wav_path, "rb") as wf:
            audio = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        dur = len(audio) / SAMPLE_RATE

        win_sec = 0.5
        step = int(win_sec * SAMPLE_RATE)
        n_wins = len(audio) // step
        regions = []
        for i in range(n_wins):
            seg = audio[i * step : (i + 1) * step]
            rms = float(np.sqrt(np.mean(seg * seg)))
            if rms >= 0.020:
                st = i * win_sec
                en = (i + 1) * win_sec
                if regions and st - regions[-1][1] <= 1.0:
                    regions[-1] = (regions[-1][0], en)
                else:
                    regions.append((st, en))
        regions = [(round(s, 2), round(e, 2)) for s, e in regions if e - s >= 1.0]
        first_speech = regions[0][0] if regions else 0.0

        uncovered = []
        for rs, re_ in regions:
            cur = rs
            overlaps = sorted(
                [(max(rs, float(c["start"])), min(re_, float(c["end"]))) for c in cues if float(c["end"]) > rs and float(c["start"]) < re_]
            )
            for os_, oe in overlaps:
                if os_ - cur >= 4.5:
                    uncovered.append((round(cur, 1), round(os_, 1), round(os_ - cur, 1)))
                cur = max(cur, oe)
            if re_ - cur >= 4.5:
                uncovered.append((round(cur, 1), round(re_, 1), round(re_ - cur, 1)))
        return round(dur, 2), first_speech, uncovered
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)


def audit_video(v: dict, check_hls: bool = True, check_audio: bool = False) -> dict:
    errors = []
    warnings = []

    vid = v.get("videoId", "unknown")
    dur = float(v.get("duration") or 0.0)
    cues = v.get("cues") or []
    hls_url = v.get("hlsUrl", "")

    hls_status = "skipped"
    if check_hls and hls_url:
        ok, hls_status = check_hls_ok(hls_url)
        if not ok:
            errors.append(f"HLS_BROKEN: {hls_status}")

    if len(cues) < 3:
        errors.append(f"TOO_FEW_CUES: {len(cues)}")
    elif len(cues) > 65:
        warnings.append(f"MANY_CUES: {len(cues)}")

    empty_zh = 0
    empty_jp = 0
    overlaps = 0
    simp_hits = set()
    glitch_hits = []
    halluc_hits = []
    covered_sec = 0.0

    # Check titleZh for Simplified Chinese
    title_zh = v.get("titleZh") or ""
    if not title_zh.strip():
        warnings.append("EMPTY_TITLE_ZH")
    else:
        simp_hits.update(ch for ch in title_zh if ch in SIMP_ONLY_CHARS)

    prev_end = -1.0
    prev_jp = ""
    for i, c in enumerate(cues):
        st = float(c.get("start", 0.0))
        en = float(c.get("end", 0.0))
        jp = (c.get("jpPlain") or "").strip()
        zh = (c.get("zh") or "").strip()
        if en <= st:
            errors.append(f"BAD_RANGE_CUE_{i}: {st}->{en}")
        if dur > 0 and en > dur + 0.8:
            warnings.append(f"EXCEEDS_DUR_CUE_{i}: {en:.1f}>{dur:.1f}")
        if prev_end > st + 0.06:
            overlaps += 1
        covered_sec += max(0.0, en - st)

        if not jp:
            empty_jp += 1
        if not zh:
            empty_zh += 1
        if jp and jp == prev_jp:
            warnings.append(f"DUP_CUE_{i}: {jp[:20]}")

        for h in HALLUCINATION_STRINGS:
            if h in jp:
                halluc_hits.append(f"#{i}:{h}")
        if (en - st) <= 0.6 and dur > 0 and st >= dur - 2.5 and "ありがとうございました" in jp:
            halluc_hits.append(f"#{i}:trailing_arigato")

        for g in KNOWN_HOMOPHONE_GLITCHES:
            if g in jp or g in zh:
                glitch_hits.append(f"#{i}:{g}")

        simp_hits.update(ch for ch in zh if ch in SIMP_ONLY_CHARS)

        prev_end = en
        prev_jp = jp

    if empty_jp:
        errors.append(f"EMPTY_JP: {empty_jp}")
    if empty_zh:
        errors.append(f"EMPTY_ZH: {empty_zh}")
    if overlaps:
        errors.append(f"OVERLAPPING_CUES: {overlaps}")
    if halluc_hits:
        warnings.append(f"HALLUCINATION: {', '.join(halluc_hits[:3])}")
    if glitch_hits:
        errors.append(f"HOMOPHONE_GLITCH: {', '.join(glitch_hits[:4])}")
    if simp_hits:
        warnings.append(f"SIMP_CHINESE_LEAK: {''.join(sorted(simp_hits))[:10]}")

    first_cue = float(cues[0]["start"]) if cues else 999.0
    last_cue = float(cues[-1]["end"]) if cues else 0.0
    coverage = round(covered_sec / dur, 2) if dur > 0 else 0.0

    first_speech = v.get("audioFirstSpeechSec")
    uncovered_gaps = []
    if check_audio and hls_url and hls_status == "HTTP 200":
        try:
            real_dur, first_speech, uncovered_gaps = detect_audio_gaps(hls_url, cues)
            if first_cue - first_speech > 3.5:
                errors.append(f"MISSING_INTRO: first_cue={first_cue:.1f}s vs speech={first_speech:.1f}s")
            for gs, ge, gd in uncovered_gaps:
                if gd >= 6.0:
                    errors.append(f"MISSING_SPEECH_GAP: {gs}s-{ge}s ({gd}s)")
                else:
                    warnings.append(f"SPEECH_GAP: {gs}s-{ge}s ({gd}s)")
        except Exception as exc:
            warnings.append(f"AUDIO_AUDIT_ERR: {str(exc)[:60]}")
    else:
        if first_speech is not None and first_cue - float(first_speech) > 3.5:
            errors.append(f"MISSING_INTRO: first_cue={first_cue:.1f}s vs speech={float(first_speech):.1f}s")
        elif first_cue > 7.0:
            errors.append(f"LATE_FIRST_CUE: {first_cue:.1f}s")

    status = "FAIL" if errors else ("WARN" if warnings else "PASS")
    return {
        "videoId": vid,
        "category": v.get("category", ""),
        "titleJp": v.get("titleJp", ""),
        "syncMode": v.get("syncMode", ""),
        "duration": dur,
        "cueCount": len(cues),
        "firstCueSec": round(first_cue, 2) if cues else None,
        "firstSpeechSec": first_speech,
        "coverage": coverage,
        "hlsStatus": hls_status,
        "status": status,
        "errors": errors,
        "warnings": warnings,
    }


def main():
    parser = argparse.ArgumentParser(description="Audit Asahi bilingual news videos for subtitle/sync/translation defects.")
    parser.add_argument("--check-audio", action="store_true", help="Download WAV audio via ffmpeg to audit speech onset & gaps")
    parser.add_argument("--no-hls", action="store_true", help="Skip live HTTP check of HLS playlist URLs")
    parser.add_argument("--write-report", action="store_true", help="Write data/qa_report.json and embed qaSummary in data/videos.json")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if any video has FAIL status")
    args = parser.parse_args()

    with open(VIDEOS_PATH, encoding="utf-8") as f:
        data = json.load(f)

    videos = data.get("videos", [])
    results = []
    for v in videos:
        r = audit_video(v, check_hls=not args.no_hls, check_audio=args.check_audio)
        results.append(r)

    passed = sum(1 for r in results if r["status"] == "PASS")
    warned = sum(1 for r in results if r["status"] == "WARN")
    failed = sum(1 for r in results if r["status"] == "FAIL")
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

    summary = {
        "auditedAt": now_iso,
        "syncEngine": data.get("syncEngine", ""),
        "total": len(results),
        "passed": passed,
        "warned": warned,
        "failed": failed,
    }

    print(f"=== QA AUDIT SUMMARY ({now_iso}) ===")
    print(f"Engine: {summary['syncEngine']} | Total: {summary['total']} | PASS: {passed} | WARN: {warned} | FAIL: {failed}\n")
    for idx, r in enumerate(results, 1):
        flag = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}[r["status"]]
        print(
            f"{idx:02d}. {flag} [{r['category']}] {r['videoId']} | {r['syncMode']} | "
            f"dur={r['duration']:5.1f}s | first={str(r['firstCueSec']):>5s}s | cov={int(r['coverage']*100):3d}% | "
            f"cues={r['cueCount']:2d} | {r['hlsStatus']}"
        )
        if r["errors"]:
            print(f"      ERRORS:   {'; '.join(r['errors'])}")
        if r["warnings"]:
            print(f"      WARNINGS: {'; '.join(r['warnings'])}")

    if args.write_report:
        report_payload = {"summary": summary, "videos": results}
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(report_payload, f, ensure_ascii=False, indent=2)
        data["qaSummary"] = summary
        with open(VIDEOS_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"\nWrote {REPORT_PATH} and updated qaSummary in {VIDEOS_PATH}")

    step_summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary_path:
        md = [
            f"## 🩺 TV Asahi Bilingual Subtitles QA Report",
            f"- **Engine**: `{summary['syncEngine']}`",
            f"- **Results**: ✅ PASS `{passed}` / ⚠️ WARN `{warned}` / ❌ FAIL `{failed}` (Total `{len(results)}`)",
            "",
            "| # | Status | Video | Mode | First Cue | Coverage | Issues |",
            "|---|---|---|---|---|---|---|",
        ]
        for idx, r in enumerate(results, 1):
            flag = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}[r["status"]]
            issues = "; ".join(r["errors"] + r["warnings"]) or "None"
            md.append(
                f"| {idx} | {flag} {r['status']} | `{r['videoId']}` {r['titleJp'][:24]} | `{r['syncMode']}` | {r['firstCueSec']}s | {int(r['coverage']*100)}% | {issues} |"
            )
        with open(step_summary_path, "a", encoding="utf-8") as sf:
            sf.write("\n".join(md) + "\n")

    if args.strict and failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
