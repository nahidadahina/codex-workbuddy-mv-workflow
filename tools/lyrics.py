#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""lyrics.py — 歌词时间轴解析与规范化（本地优先；支持逐字级 LRC）

    # ① 从工程里抽取（prep 已导出的 audio/embedded.lrc，或退回 audio/ffmetadata.txt）
    python lyrics.py extract --project <project_dir> [--clip-start=62.129] [--clip-len=45]

    # ② 导入外部获取的歌词（普通 LRC / 逐字 LRC / 纯文本），规范成同一种结构
    python lyrics.py import  --project <project_dir> --file <lyrics.lrc> [--source=online]

    # ③ 只看某首歌有没有可用的定时歌词（批量盘点用，不写文件）
    python lyrics.py probe   --mp3 <song.mp3>

产出（都在 <project>/audio/ 下）：
    lyrics.json       结构化的逐行 + 逐字时间轴（含每字时长）
    lyrics-data.js    可直接被 src/ 引用的 window.LYRICS_DATA / window.LY_RAW
    lyrics_report.txt 校验报告（覆盖率、时间戳异常、被剔除的行）

支持的输入格式
    ① 逐字卡拉OK LRC： [mm:ss.xxx]<mm:ss.xxx>字<mm:ss.xxx>字...<mm:ss.xxx>
       —— 每字一个内联时间戳；行末那个**后面没有字**的时间戳即该行结束时间。
    ② 普通 LRC：      [mm:ss.xx]整行歌词      （行结束时间由下一行起点或行时长中位数推定）
    ③ 同一行多个时间戳标签（`[t1][t2]歌词`）会展开为多行。
    ④ 纯文本（无时间戳）：只登记字数并按字符数均分，标记 `need_align=true`，需外部对齐。

⚠ 本脚本**只处理歌词文本**，绝不下载音频或歌曲资源。
"""
from __future__ import annotations

import os
import argparse
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")

TAG = re.compile(r"\[(\d{1,3}):(\d{1,2}(?:\.\d+)?)\]")
WORD = re.compile(r"<(\d{1,3}):(\d{1,2}(?:\.\d+)?)>([^<]*)")
META_KEY = re.compile(r"^\[(ar|ti|al|by|offset|total|sign|qq|hash|length|re|ve)\s*:", re.I)
CREDIT = re.compile(
    r"^\s*(作词|作曲|编曲|制作人|词|曲|混音|母带|录音|监制|出品|发行|统筹|企划|"
    r"吉他|贝斯|鼓|键盘|和声|合声|封面|设计|文案|OP|SP|ISRC|流派|语言)\s*[：:]")


def ts(mm: str, ss: str) -> float:
    return int(mm) * 60 + float(ss)


# ------------------------------------------------------------------ 解析
def parse_lrc(text: str) -> tuple[list[dict], bool]:
    """→ (行列表, 是否逐字级)。行 = {start, end|None, text, chars:[{c,t}]}"""
    raw_lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[dict] = []
    word_level = False

    for raw in raw_lines:
        s = raw.strip()
        if not s or META_KEY.match(s):
            continue
        stamps = TAG.findall(s)
        if not stamps:
            if s and not s.startswith("["):
                out.append({"start": None, "end": None, "text": s, "chars": []})
            continue
        body = TAG.sub("", s)
        starts = [ts(m, t) for m, t in stamps]

        if "<" in body:
            word_level = True
            toks = WORD.findall(body)
            chars: list[dict] = []
            line_end = None
            for m, t, txt in toks:
                t = ts(m, t)
                if txt == "":
                    line_end = t          # 末尾裸时间戳 = 行结束
                else:
                    for ch in txt:
                        chars.append({"c": ch, "t": t})
            # 一行可能有多个 [t] 标签（重复行），逐个产出
            for st in starts:
                sh = [dict(c, t=c["t"]) for c in chars]
                out.append({"start": st, "end": line_end, "text": "".join(c["c"] for c in sh),
                            "chars": sh})
        else:
            text_only = re.sub(r"<[^>]*>", "", body).strip()
            if not text_only:
                continue
            for st in starts:
                out.append({"start": st, "end": None, "text": text_only, "chars": []})
    return out, word_level


def parse_plain(text: str) -> list[dict]:
    return [{"start": None, "end": None, "text": l.strip(), "chars": []}
            for l in text.replace("\r\n", "\n").split("\n") if l.strip()]


# ------------------------------------------------------------------ 规整
def drop_credit_lines(lines: list[dict], title: str = "", artist: str = "") -> tuple[list[dict], list[dict]]:
    """剔除署名/标题播报行（不是唱出来的），返回 (保留, 剔除)。"""
    keep, drop = [], []
    for l in lines:
        t = l["text"].strip()
        bad = False
        if not t:
            bad = True
        elif CREDIT.match(t):
            bad = True
        elif " - " in t and title and artist and title in t and artist in t:
            bad = True          # 首行「歌手 - 歌名」播报
        if bad:
            drop.append(l)
        else:
            keep.append(l)
    return keep, drop


def fill_timing(lines: list[dict], word_level: bool, duration: float) -> None:
    """补齐/校验 end 与每字时长（原地修改）。"""
    lines.sort(key=lambda l: (l["start"] if l["start"] is not None else 1e9))
    for i, l in enumerate(lines):
        if l["start"] is None:
            continue
        if word_level and l["chars"]:
            # 行结束：优先取末尾标签；否则用下一行起点；再否则末字 + 中位字长
            if l["end"] is None:
                nxt = next((x["start"] for x in lines[i + 1:] if x["start"] is not None), None)
                l["end"] = nxt if nxt is not None else l["chars"][-1]["t"] + 0.4
            else:
                nxt = next((x["start"] for x in lines[i + 1:] if x["start"] is not None), None)
                if nxt is not None and l["end"] > nxt + 0.05:
                    l["end"] = nxt          # 行末标签越界 → 收敛到下一行
            for j, c in enumerate(l["chars"]):
                c["d"] = round((l["chars"][j + 1]["t"] if j + 1 < len(l["chars"]) else l["end"]) - c["t"], 4)
        else:
            nxt = next((x["start"] for x in lines[i + 1:] if x["start"] is not None), None)
            l["end"] = nxt if nxt is not None else min(duration or l["start"] + 4.0, l["start"] + 4.0)

    # 普通 LRC：按下一行起点得到行时长；末行用全曲时长收尾
    if not word_level:
        for i, l in enumerate(lines):
            if l["start"] is None:
                continue
            nxt = next((x["start"] for x in lines[i + 1:] if x["start"] is not None), None)
            l["end"] = nxt if nxt is not None else (duration or l["start"] + 4.0)
            l["_plain"] = True


def build(lines: list[dict], word_level: bool, title: str, artist: str,
          source: str, duration: float) -> dict:
    keep, drop = drop_credit_lines(lines, title, artist)
    fill_timing(keep, word_level, duration)

    issues: list[str] = []
    for i, l in enumerate(keep):
        if l["start"] is None:
            issues.append(f"第 {i+1} 行无时间戳：{l['text'][:20]}")
            continue
        if l["end"] is not None and l["end"] <= l["start"]:
            issues.append(f"第 {i+1} 行结束时间不大于起点（{l['start']}→{l['end']}）")
        if word_level and l["chars"]:
            ts_ = [c["t"] for c in l["chars"]]
            if any(b < a for a, b in zip(ts_, ts_[1:])):
                issues.append(f"第 {i+1} 行逐字时间戳非单调")
            if any(c.get("d", 0) < 0 for c in l["chars"]):
                issues.append(f"第 {i+1} 行存在负字长")
        if i and keep[i - 1]["start"] is not None and l["start"] - keep[i - 1]["start"] > 12:
            issues.append(f"第 {i}→{i+1} 行间隔 {l['start'] - keep[i-1]['start']:.1f}s 偏大（可能缺行）")

    timed = [l for l in keep if l["start"] is not None]
    nchars = sum(len(l["chars"]) for l in keep)
    nchars_t = sum(1 for l in keep for c in l["chars"] if "t" in c)

    return {
        "source": source,
        "word_level": word_level,
        "need_align": not word_level and bool(keep),
        "title": title, "artist": artist,
        "duration_s": duration,
        "total_parsed": len(lines),
        "sung_lines": len(timed),
        "dropped": len(drop),
        "dropped_sample": [d["text"][:24] for d in drop[:8]],
        "chars": nchars, "chars_timed": nchars_t,
        "coverage_pct": round(100.0 * nchars_t / nchars, 1) if nchars else None,
        "first_line_s": timed[0]["start"] if timed else None,
        "last_line_end_s": max((l["end"] for l in timed if l["end"]), default=None),
        "issues": issues,
        "lines": [{"i": i, "start": l["start"], "end": l["end"], "text": l["text"],
                   "sing_s": round(l["end"] - l["start"], 3) if (l["end"] and l["start"] is not None) else None,
                   "chars": [{"c": c["c"], "t": c["t"], "d": c.get("d")} for c in l["chars"]]}
                  for i, l in enumerate(keep)],
    }


# ------------------------------------------------------------------ 输出
def emit(project: Path, data: dict, clip_start: float | None, clip_len: float | None) -> dict:
    audio = project / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    (audio / "lyrics.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    ly, lyr = [], []
    for l in data["lines"]:
        s, e = l["start"], l["end"]
        if s is None:
            continue
        if clip_start is not None:
            if e is None or e - clip_start < -0.05:
                continue
            s2, e2 = s - clip_start, (e - clip_start)
            if s2 < -0.05:
                s2 = 0.0
            if clip_len is not None and s2 > clip_len:
                continue
            if clip_len is not None:
                e2 = min(e2, clip_len)
        else:
            s2, e2 = s, e
        sing = round(max(0.1, e2 - s2), 3)
        ly.append([round(s2, 3), round(e2, 3), l["text"], {"sing": sing}])
        lyr.append({"start": round(s2, 3), "end": round(e2, 3), "text": l["text"],
                    "sing": sing, "chars": [{"c": c["c"], "t": round(c["t"] - (clip_start or 0), 3),
                                             "d": c["d"]} for c in l["chars"]]})

    js = ["// 由 mv-pipeline/bin/lyrics.py 自动生成；时间单位：秒",
          f"// 源：{data['source']}　逐字级：{data['word_level']}　"
          f"片段偏移：{clip_start if clip_start is not None else 0}",
          "// 可直接用于 painted-animation 的 src/karaoke.js：LY = window.LY_RAW",
          "", "window.LYRICS_DATA = " + json.dumps(lyr, ensure_ascii=False, indent=2) + ";", "",
          "window.LY_RAW = " + json.dumps(ly, ensure_ascii=False, indent=2) + ";", ""]
    (audio / "lyrics-data.js").write_text("\n".join(js), encoding="utf-8")

    rep = [
        "===== 歌词时间轴校验报告 =====",
        f"源文件        : {data['source']}",
        f"逐字级        : {data['word_level']}",
        f"是否需要外部对齐: {data['need_align']}",
        f"解析行数      : {data['total_parsed']}",
        f"有效演唱行    : {data['sung_lines']}",
        f"剔除（署名/标题）: {data['dropped']}  {data['dropped_sample']}",
        f"字符覆盖率    : {data['chars_timed']}/{data['chars']} = {data['coverage_pct']}%",
        f"首句起点      : {data['first_line_s']}s",
        f"末句结束      : {data['last_line_end_s']}s",
        f"片段偏移      : {clip_start if clip_start is not None else '（未裁剪，全曲时间）'}",
        f"写入片段行数  : {len(ly)}",
        "",
        "—— 问题清单 ——",
    ] + ([f"  · {x}" for x in data["issues"]] or ["  （无）"]) + [
        "",
        "—— 逐字抽样（前 6 行）——",
    ]
    for l in lyr[:6]:
        rep.append(f"  [{l['start']:7.3f}→{l['end']:7.3f}] {l['text']}")
        if l["chars"]:
            rep.append("      " + " ".join(f"{c['c']}@{c['t']:.3f}" for c in l["chars"][:12]))
    (audio / "lyrics_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    return {"lyrics_json": str(audio / "lyrics.json"), "lyrics_js": str(audio / "lyrics-data.js"),
            "lyrics_report": str(audio / "lyrics_report.txt"), "clip_lines": len(ly)}


def ffmetadata_join(raw: str) -> list[str]:
    """ffmetadata 文本 → 已拼接续行的逻辑行列表（'\\' + 换行 = 续行）。"""
    merged: list[str] = []
    buf = ""
    for ln in raw.replace("\r\n", "\n").split("\n"):
        if buf:
            if ln.endswith("\\"):
                buf += "\n" + ln[:-1]
            else:
                merged.append(buf + "\n" + ln)
                buf = ""
            continue
        if ln.endswith("\\"):
            buf = ln[:-1]
        else:
            merged.append(ln)
    if buf:
        merged.append(buf)
    return merged


def ffmetadata_lyrics(mp3: Path) -> str | None:
    """从 MP3 抽内嵌歌词文本；无则 None。会正确处理续行与 ID3 帧名的怪键名。"""
    p = subprocess.run([FFMPEG, "-v", "error", "-i", str(mp3), "-f", "ffmetadata", "-"],
                       capture_output=True)
    raw = p.stdout.decode("utf-8", "replace")
    for ln in ffmetadata_join(raw):
        if "=" not in ln:
            continue
        key = ln.split("=", 1)[0].lower()
        if "lyric" in key:
            v = ln.split("=", 1)[1].replace("\\n", "\n")
            if v.strip():
                return v
    return None


def load_source(project: Path) -> tuple[str, str, str, str, float]:
    """返回 (歌词文本, 源标识, 标题, 歌手, 时长)。优先 audio/embedded.lrc，其次从 ffmetadata 现抽。"""
    audio = project / "audio"
    song_json = project.parent / "song.json"
    title = artist = ""
    duration = 0.0
    if song_json.exists():
        meta = json.loads(song_json.read_text(encoding="utf-8"))
        title, artist = meta.get("title", ""), meta.get("artist", "")
        duration = meta.get("duration_s") or 0.0

    lrc = audio / "embedded.lrc"
    if lrc.exists():
        return lrc.read_text(encoding="utf-8", errors="replace"), str(lrc), title, artist, duration
    txt = audio / "embedded_lyrics.txt"
    if txt.exists():
        return txt.read_text(encoding="utf-8", errors="replace"), str(txt), title, artist, duration

    song = project / "assets" / "song.mp3"
    if song.exists():
        v = ffmetadata_lyrics(song)
        if v:
            return v, f"{song.name}:ffmetadata", title, artist, duration
    raise SystemExit("[lyrics] 找不到任何歌词来源（audio/embedded.lrc、embedded_lyrics.txt 或 MP3 内嵌）")


# ------------------------------------------------------------------ CLI
def cmd_extract(a) -> int:
    project = Path(a.project)
    text, src, title, artist, dur = load_source(project)
    lines, wl = parse_lrc(text)
    if not lines:
        lines = parse_plain(text)
    data = build(lines, wl, title, a.artist or artist, src, dur)
    out = emit(project, data, a.clip_start, a.clip_len)
    print(json.dumps({**{k: data[k] for k in ("word_level", "need_align", "sung_lines", "dropped",
                                              "coverage_pct", "first_line_s", "last_line_end_s")},
                      **out, "issues": data["issues"][:6]}, ensure_ascii=False, indent=2))
    return 0


def cmd_import(a) -> int:
    project = Path(a.project)
    f = Path(a.file)
    if not f.exists():
        print(f"[lyrics] 找不到导入文件 {f}")
        return 1
    text = f.read_text(encoding="utf-8", errors="replace")
    lines, wl = parse_lrc(text)
    if not lines:
        lines = parse_plain(text)
    dur = 0.0
    sj = project.parent / "song.json"
    if sj.exists():
        dur = json.loads(sj.read_text(encoding="utf-8")).get("duration_s") or 0.0
    data = build(lines, wl, a.title, a.artist, f"{a.source}:{f.name}", dur)
    out = emit(project, data, a.clip_start, a.clip_len)
    print(json.dumps({**{k: data[k] for k in ("word_level", "need_align", "sung_lines", "dropped",
                                              "coverage_pct", "first_line_s", "last_line_end_s")},
                      **out, "issues": data["issues"][:6]}, ensure_ascii=False, indent=2))
    return 0


def cmd_probe(a) -> int:
    """只看有没有可用的定时歌词，不写文件。"""
    mp3 = Path(a.mp3)
    if not mp3.exists():
        print(f"[lyrics][probe] NO_FILE\t{mp3.name}")
        return 1
    v = ffmetadata_lyrics(mp3)
    if not v:
        kind = "NONE"
    elif re.search(r"<\d{1,3}:\d{1,2}(?:\.\d+)?>", v):
        kind = "WORD_LEVEL"
    elif re.search(r"\[\d{1,3}:\d{1,2}(?:\.\d+)?\]", v):
        kind = "LINE_LEVEL"
    else:
        kind = "PLAIN_TEXT"
    n = len([l for l in v.splitlines() if re.search(r"\[\d+:\d+", l)]) if v else 0
    print(f"[lyrics][probe] {kind}\t{mp3.name}\tlines={n}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="歌词时间轴解析（本地优先；只处理文本）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract", help="从工程内嵌歌词抽取")
    e.add_argument("--project", required=True)
    e.add_argument("--artist", default="")
    e.add_argument("--clip-start", type=float, default=None)
    e.add_argument("--clip-len", type=float, default=None)
    e.set_defaults(func=cmd_extract)

    i = sub.add_parser("import", help="导入外部歌词并规范化")
    i.add_argument("--project", required=True)
    i.add_argument("--file", required=True)
    i.add_argument("--source", default="external")
    i.add_argument("--title", default="")
    i.add_argument("--artist", default="")
    i.add_argument("--clip-start", type=float, default=None)
    i.add_argument("--clip-len", type=float, default=None)
    i.set_defaults(func=cmd_import)

    pr = sub.add_parser("probe", help="探测某 MP3 是否带定时歌词")
    pr.add_argument("--mp3", required=True)
    pr.set_defaults(func=cmd_probe)

    a = ap.parse_args()
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
