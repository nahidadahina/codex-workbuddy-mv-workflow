#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""audioscan.py — 本地 MP3 结构分析（纯标准库；不依赖 numpy，不联网）

输出：BPM / 拍格、能量包络与能量最高点、重复时延候选、副歌候选区间、结构分段、小节级重复块。

    python audioscan.py <song.mp3> [--out=audio_analysis.json] [--lrc=song.lrc] [--json]

方法（**全部只是候选**；定案前必须按 round_protocol 做三重交叉验证）：
  1. ffmpeg 解码 22.05kHz 单声道；20ms hop（≈86fps）算 RMS(dB)、过零率 ZCR、亮度 bright
     （bright = 一阶差分能量 / 总能量，等价廉价高通比）。
  2. 起音包络 = RMS 半波整流差分（去 1.28s 滑动基线）；自相关求 70–170 BPM；梳状相位搜索定拍点。
  3. 拍同步特征 5 维 [dB, dB标准差, 起音密度, ZCR, bright]；4 拍合一小节，逐维 z 标准化。
  4. **重复时延**：在**起音包络**（8Hz 降采样）上做自相关，扫描 15–115s，取局部峰 → 副歌间隔候选。
     （注意：用 RMS 包络会退化成短时延，必须用起音包络。）
  5. **副歌候选区间**：在主重复时延 L* 上做逐时刻归一化互相关 s(t)，s(t) 高的连续段即重复段。
  6. **小节级重复块**：逐滞后 P 统计 cos(fm[i], fm[i+P])≥0.6 的最长连续小节数 → 找真实的重复段落
     （经典检查：前奏↔尾奏 会以 ~全曲长度 的滞后出现）。
  7. **结构分段**：Foote 新颖度 novelty(i)=mean(1-cos(a,b)) 取峰得段落边界；每段给真实平均 dB、
     能量排名、是否落在重复段/重复块内 → 推断 前奏/主歌/预副歌/副歌/桥段/尾奏。
"""
from __future__ import annotations

import os
import argparse
import array
import json
import math
import re
import subprocess
import sys
from pathlib import Path

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
SR, HOP_MS, BAR = 22050, 20.0, 4  # BAR = 每小节拍数 (4/4)
DS_HZ, DS_HZ_ENV = 4.0, 8.0        # 包络降采样率

_CFG_PATH = Path(__file__).resolve().parents[1] / "config.json"


def _cfg() -> dict:
    """读流水线配置（存在时）；缺失也不报错，回落到内置默认。"""
    try:
        return json.loads(_CFG_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def narrative_cfg() -> dict:
    c = _cfg().get("narrative_rhythm", {}) or {}
    return {
        "lead_in": float(c.get("clip_lead_in_s", 12.0)),
        "max_lead": float(c.get("max_lead_in_s", 28.0)),
        "min_gap_db": float(c.get("min_gap_db", 2.0)),
        "min_trend": float(c.get("min_trend", 0.25)),
        "peak_pos_min": float(c.get("peak_position_min", 0.25)),
    }


# ------------------------------------------------------------------ 解码 / 特征
def decode(path: str) -> array.array:
    p = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                       capture_output=True)
    if p.returncode != 0 or not p.stdout:
        raise RuntimeError(f"ffmpeg 解码失败: {p.stderr.decode('utf-8', 'replace')[-400:]}")
    a = array.array("h")
    a.frombytes(p.stdout)
    return a


def frames(x: array.array) -> tuple[list[float], list[float], list[float]]:
    """→ (RMS_dB, ZCR, bright)。bright≈高通能量占比。"""
    hop = int(SR * HOP_MS / 1000)
    win = hop * 2
    rms, zcr, br = [], [], []
    for i in range(0, len(x) - win, hop):
        seg = x[i:i + win]
        s = hp = z = 0
        prev = seg[0]
        for v in seg:
            s += v * v
            d = v - prev
            hp += d * d
            if (v >= 0) != (prev >= 0):
                z += 1
            prev = v
        r = math.sqrt(s / win) / 32768.0
        rms.append(20 * math.log10(r) if r > 1e-7 else -140.0)
        zcr.append(z / win)
        br.append(hp / (s + 1.0))
    return rms, zcr, br


def onset_env(rms: list[float]) -> list[float]:
    out = [0.0] * len(rms)
    for i in range(1, len(rms)):
        d = rms[i] - rms[i - 1]
        out[i] = d if d > 0 else 0.0
    w, acc, env = 64, 0.0, [0.0] * len(out)
    for i in range(len(out)):
        acc += out[i]
        if i >= w:
            acc -= out[i - w]
        env[i] = max(0.0, out[i] - acc / min(i + 1, w))
    return env


def downsample(v: list[float], hz: float) -> list[float]:
    step = max(1, int(round((1000.0 / HOP_MS) / hz)))
    return [sum(v[i:i + step]) / len(v[i:i + step]) for i in range(0, len(v) - step + 1, step)]


def _zc(v: list[float]) -> list[float]:
    mu = sum(v) / len(v)
    o = [a - mu for a in v]
    sd = math.sqrt(sum(a * a for a in o) / len(o)) or 1e-9
    return [a / sd for a in o]


def cos(a, b) -> float:
    d = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1e-9
    nb = math.sqrt(sum(y * y for y in b)) or 1e-9
    return d / (na * nb)


# ------------------------------------------------------------------ 节拍
def tempo(env: list[float]) -> tuple[float, float]:
    fps = 1000.0 / HOP_MS
    n = len(env)
    mean = sum(env) / max(n, 1)
    v = [e - mean for e in env]
    best, bbpm, bpm = -1e18, 128.0, 70.0
    while bpm <= 170.0:
        lag = fps * 60.0 / bpm
        l, f = int(lag), lag - int(lag)
        ac = 0.0
        for i in range(n - l - 1):
            ac += v[i] * (v[i + l] * (1 - f) + v[i + l + 1] * f)
        if ac > best:
            best, bbpm = ac, bpm
        bpm += 0.25
    B = 60.0 / bbpm

    def comb(ph: float) -> float:
        t, s = ph, 0.0
        while t < n / fps:
            idx = int(t * fps)
            if idx < n:
                s += env[idx]
            t += B
        return s

    ph, bp, p = 0.0, -1.0, 0.0
    while p < B:
        s = comb(p)
        if s > bp:
            bp, ph = s, p
        p += 0.005
    return bbpm, ph


def beat_feats(rms, zcr, br, env, bpm, phase) -> list[dict]:
    fps = 1000.0 / HOP_MS
    B = 60.0 / bpm
    feats, t = [], phase
    while t + B <= len(rms) / fps:
        a, b = int(t * fps), int((t + B) * fps)
        seg, es = rms[a:b], env[a:b]
        if len(seg) < 3:
            break
        m = sum(seg) / len(seg)
        sd = math.sqrt(sum((v - m) ** 2 for v in seg) / len(seg))
        feats.append({"t": t, "db": m, "sd": sd,
                      "onset": sum(1 for e in es if e > 1.5) / len(es),
                      "zcr": sum(zcr[a:b]) / len(es),
                      "bright": sum(br[a:b]) / len(es)})
        t += B
    return feats


def bars(bf: list[dict]) -> tuple[list[list[float]], list[float]]:
    keys = ("db", "sd", "onset", "zcr", "bright")
    out, times = [], []
    for i in range(0, len(bf) - BAR + 1, BAR):
        g = bf[i:i + BAR]
        out.append([sum(x[k] for x in g) / BAR for k in keys])
        times.append(g[0]["t"])
    return out, times


def znorm(m: list[list[float]]) -> list[list[float]]:
    d = len(m[0])
    st = []
    for j in range(d):
        c = [r[j] for r in m]
        mu = sum(c) / len(c)
        sd = math.sqrt(sum((v - mu) ** 2 for v in c) / len(c)) or 1.0
        st.append((mu, sd))
    return [[(r[j] - st[j][0]) / st[j][1] for j in range(d)] for r in m]


# ------------------------------------------------------------------ 重复结构
def lag_peaks(env: list[float], tmin=1.5, tmax=30.0, top=5) -> list[dict]:
    """起音包络自相关局部峰。

    ⚠ 实测结论：该方法只可靠反映**乐句/小节级周期性**（用于交叉验证 BPM 与拍格），
    扫描更长时延时会退化成最小滞后，**不能**用来直接测副歌间隔。副歌定位请用小节级
    重复块（bar_repeats）与重复歌词行（lyric_repeats）。
    """
    z = _zc(env)
    n = len(z)
    hi = min(int(tmax * DS_HZ_ENV), n // 2)
    curve = {}
    for lag in range(int(tmin * DS_HZ_ENV), hi + 1):
        curve[lag] = sum(z[i] * z[i + lag] for i in range(n - lag)) / (n - lag)
    ks = sorted(curve)
    peaks = []
    for i, lag in enumerate(ks):
        lo = curve[ks[max(0, i - 2)]]
        hi_ = curve[ks[min(len(ks) - 1, i + 2)]]
        if curve[lag] >= lo and curve[lag] >= hi_ and curve[lag] > 0.05:
            peaks.append({"lag_s": round(lag / DS_HZ_ENV, 3), "score": round(curve[lag], 4)})
    peaks.sort(key=lambda d: -d["score"])
    keep: list[dict] = []
    for p in peaks:
        if all(abs(p["lag_s"] - k["lag_s"]) > 2.0 for k in keep):
            keep.append(p)
        if len(keep) >= top:
            break
    return keep


def lag_regions(env: list[float], lag_s: float, win_s=8.0, hop_s=2.0, thr=0.30) -> list[dict]:
    L, w = int(round(lag_s * DS_HZ_ENV)), int(win_s * DS_HZ_ENV)
    hop, n = max(1, int(hop_s * DS_HZ_ENV)), len(env)
    ts, ss, t = [], [], w
    while t + w + L < n:
        ts.append(t / DS_HZ_ENV)
        ss.append(cos(_zc(env[t - w:t + w]), _zc(env[t + L - w:t + L + w])))
        t += hop
    runs, i = [], 0
    while i < len(ts):
        if ss[i] >= thr:
            j = i
            while j + 1 < len(ts) and ss[j + 1] >= thr:
                j += 1
            if ts[j] - ts[i] >= 5.0:
                runs.append({"start_s": round(ts[i], 2), "end_s": round(ts[j], 2),
                             "len_s": round(ts[j] - ts[i], 2),
                             "mean_sim": round(sum(ss[i:j + 1]) / (j - i + 1), 3),
                             "pair_start_s": round(ts[i] + lag_s, 2),
                             "pair_end_s": round(ts[j] + lag_s, 2)})
            i = j + 1
        else:
            i += 1
    runs.sort(key=lambda r: -r["len_s"])
    return runs


def bar_repeats(fm, bt, thr=0.6, min_run=3, max_lag=None, section_lag_bars=12) -> list[dict]:
    """逐滞后 P 找最长连续高相似小节串 —— 真实的段落级重复。

    kind='section'：滞后 ≥ section_lag_bars（≥ 约 23s），代表「段落回归」（副歌再现）→ 副歌主证据。
    kind='phrase' ：滞后较短，只是乐句/动机的内部重复，不作为副歌判据。
    """
    n = len(fm)
    max_lag = max_lag or (n - 1)
    out = []
    for P in range(4, max_lag + 1):
        s = [cos(fm[i], fm[i + P]) if i + P < n else -1.0 for i in range(n)]
        i = 0
        while i < n:
            if s[i] >= thr:
                j = i
                while j + 1 < n and s[j + 1] >= thr:
                    j += 1
                if j - i + 1 >= min_run:
                    out.append({"lag_bars": P, "lag_s": round(P * (bt[1] - bt[0]) if len(bt) > 1 else 0, 2),
                                "start_s": round(bt[i], 2), "end_s": round(bt[min(j, n - 1)], 2),
                                "run_bars": j - i + 1,
                                "kind": "section" if P >= section_lag_bars else "phrase",
                                "mean_sim": round(sum(s[i:j + 1]) / (j - i + 1), 3)})
                i = j + 1
            else:
                i += 1
    out.sort(key=lambda d: (-d["run_bars"], -d["mean_sim"]))
    keep: list[dict] = []
    for d in out:
        if all(not (d["start_s"] < k["end_s"] and k["start_s"] < d["end_s"]) or abs(d["lag_s"] - k["lag_s"]) > 2
               for k in keep):
            keep.append(d)
        if len(keep) >= 10:
            break
    return keep


def novelty_bounds(fm, k=4, min_gap=6) -> list[int]:
    n = len(fm)
    nov = [0.0] * n
    for i in range(k, n - k):
        a, b = fm[i - k:i], fm[i:i + k]
        nov[i] = sum(1 - cos(x, y) for x in a for y in b) / (k * k)
    mx = max(nov) if nov else 0.0
    peaks = []
    for i in range(k, n - k):
        if nov[i] >= mx * 0.30 and nov[i] == max(nov[i - k:i + k + 1]):
            if not peaks or i - peaks[-1] >= min_gap:
                peaks.append(i)
    return peaks


# ------------------------------------------------------------------ 情绪爬坡（叙事节奏）
def ramp_bins(bf, onset, clip_start, clip_len, bin_s=2.0) -> list[dict]:
    """把片段切成 bin_s 一格，给出每格的 dB 与起音密度 → 情绪爬坡曲线。"""
    out, t = [], clip_start
    while t < clip_start + clip_len:
        sel = [b for b in bf if t <= b["t"] < t + bin_s]
        osel = [onset[int(b["t"] * 1000 / HOP_MS)] for b in sel
                if 0 <= int(b["t"] * 1000 / HOP_MS) < len(onset)]
        if sel:
            out.append({"t0": round(t - clip_start, 2), "t1": round(min(t + bin_s, clip_start + clip_len) - clip_start, 2),
                        "db": round(sum(b["db"] for b in sel) / len(sel), 2),
                        "onset": round(sum(osel) / len(osel), 3) if osel else 0.0,
                        "zcr": round(sum(b["zcr"] for b in sel) / len(sel), 4),
                        "bright": round(sum(b["bright"] for b in sel) / len(sel), 5)})
        t += bin_s
    return out


def _pearson(xs, ys) -> float:
    n = len(xs)
    if n < 3:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 1e-9 and dy > 1e-9 else 0.0


def ramp_verdict(bins: list[dict], open_ratio_max=0.55, min_gap_db=2.0, min_trend=0.25,
                 peak_pos_min=0.25) -> dict:
    """判定片段是否「开场平和 → 逐步推高 → 副歌/高潮达峰」。

    判据（三条同时满足才算通过）：
      ① 开场能量不超过峰值的 open_ratio_max 比例（换算成 dB 差：peak - open ≥ min_gap_db）；
      ② 全程 dB 与时间呈上升趋势（皮尔逊相关系数 ≥ min_trend）；
      ③ 峰值不落在片段最开头（峰值位置应在中后段）。
    """
    dbs = [b["db"] for b in bins]
    n = len(dbs)
    if n < 3:
        return {"verdict": "TOO_SHORT", "note": "片段过短，无法评估爬坡（建议 ≥ 8 s）"}
    peak = max(dbs)
    peak_at = dbs.index(peak)
    k = max(1, round(n * 0.20))                 # 开场 = 前 20%
    open_db = sum(dbs[:k]) / k
    gap = round(peak - open_db, 2)
    trend = round(_pearson(list(range(n)), dbs), 3)
    peak_pos = round(peak_at / (n - 1), 2)      # 0=最开头, 1=最末尾

    reasons = []
    if gap < min_gap_db:
        reasons.append(f"开场与峰值仅差 {gap} dB（< {min_gap_db}）——开场即高潮，缺铺垫")
    if trend < min_trend:
        reasons.append(f"全程未呈上升趋势（相关 {trend} < {min_trend}）")
    if peak_pos < peak_pos_min:
        reasons.append(f"峰值出现在片段 {peak_pos:.0%} 处——过早起峰")

    return {
        "verdict": "RAMP_OK" if not reasons else "RAMP_FAIL",
        "open_db": round(open_db, 2), "peak_db": round(peak, 2), "peak_at_s": bins[peak_at]["t0"],
        "peak_pos": peak_pos, "gap_db": gap, "trend": trend,
        "open_ratio": round(open_db / peak, 3) if peak else None,
        "reasons": reasons,
    }


def recommend_clip(segs: list[dict], chorus_start: float, lead_in=12.0, max_lead=28.0) -> dict:
    """推荐片段窗口：从副歌**上一段**的开头起（天然的铺垫段），至少留 lead_in 秒。"""
    prev = [s for s in segs if s["end_s"] <= chorus_start + 1.0]
    start = round(chorus_start - lead_in, 2)
    src = f"副歌起点前 {lead_in}s"
    if prev:
        p = prev[-1]
        if chorus_start - p["start_s"] <= max_lead:
            start = p["start_s"]
            src = f"上一段开头（{p['start_s']}–{p['end_s']}s，能量#{p.get('energy_rank', '?')}）"
    return {"clip_start_s": start, "lead_in_s": round(chorus_start - start, 2),
            "chorus_start_s": round(chorus_start, 2), "source": src}


# ------------------------------------------------------------------ 动效映射（约束3·画面灵动性）
def motion_cfg() -> dict:
    c = _cfg().get("motion_linking", {}) or {}
    w = c.get("weights", {}) or {}
    ct = c.get("calm_thresholds", {}) or {}
    return {
        "weights": {"energy": float(w.get("energy", 0.5)),
                    "onset": float(w.get("onset", 0.3)),
                    "lyric": float(w.get("lyric", 0.2))},
        "bin_s": float(c.get("bin_s", 1.0)),
        "levels": int(c.get("levels", 8)),
        "level_params": c.get("level_params", {}) or {},
        "open_level_max": int(ct.get("open_motion_level_max", 3)),
        "min_lyric_corr": float(ct.get("min_lyric_corr", 0.3)),
        "min_trend": float(ct.get("min_trend", 0.25)),
        "peak_pos_min": float(ct.get("peak_pos_min", 0.25)),
        "min_levels_used": int(ct.get("min_levels_used", 4)),
    }


def _norm(vals: list[float]) -> list[float]:
    """min-max 归一化到 0–1；全等时返回全 0.5（不制造假的极端值）。"""
    if not vals:
        return []
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        return [0.5] * len(vals)
    return [(v - lo) / (hi - lo) for v in vals]


def motion_bins(bins: list[dict], lyric_chars: list[tuple[float, int]] | None = None,
                bin_s: float = 1.0) -> list[dict]:
    """把 ramp_bins 的输出升级成「动效级别」序列。

    motion_raw = 0.5·能量分位 + 0.3·起音密度分位 + 0.2·歌词字数密度分位
    再线性映射到 1–8 级。这是**确定性映射**——同样的音频必然得到同样的级别序列，
    绝不允许各镜自行发挥或随机取值（配置见 config.json 的 motion_linking）。

    bin_s 与传入 bins 的实际宽度不一致时会**重新分箱**（按 db/onset 取均值），
    保证 motion_map 声明的窗宽与实际格数一致。
    """
    mc = motion_cfg()
    w = mc["weights"]
    if not bins:
        return []
    src_w = round(bins[0]["t1"] - bins[0]["t0"], 3)
    if abs(src_w - bin_s) > 1e-6:
        reb, t = [], 0.0
        end = bins[-1]["t1"]
        while t < end - 1e-6:
            t1 = min(t + bin_s, end)
            sel = [b for b in bins if b["t0"] < t1 - 1e-6 and b["t1"] > t + 1e-6]
            if sel:
                n = len(sel)
                reb.append({"t0": round(t, 2), "t1": round(t1, 2),
                            "db": round(sum(b["db"] for b in sel) / n, 2),
                            "onset": round(sum(b["onset"] for b in sel) / n, 3),
                            "zcr": round(sum(b["zcr"] for b in sel) / n, 4),
                            "bright": round(sum(b["bright"] for b in sel) / n, 5)})
            t = t1
        bins = reb

    # 歌词字数密度：把 (起唱时刻, 字数) 摊到每个 bin
    dens = [0.0] * len(bins)
    if lyric_chars:
        for t, n in lyric_chars:
            hit = False
            for i, b in enumerate(bins):
                if b["t0"] <= t < b["t1"]:
                    dens[i] += n
                    hit = True
                    break
            if not hit and t >= bins[-1]["t1"] - 1e-6:
                dens[-1] += n           # 落在末尾之后 → 归到最后一格
    e_n = _norm([b["db"] for b in bins])
    o_n = _norm([b["onset"] for b in bins])
    l_n = _norm(dens)

    out, lv = [], mc["levels"]
    for i, b in enumerate(bins):
        raw = w["energy"] * e_n[i] + w["onset"] * o_n[i] + w["lyric"] * l_n[i]
        level = 1 + round(raw * (lv - 1))
        level = max(1, min(lv, level))
        out.append({**b, "energy_n": round(e_n[i], 3), "onset_n": round(o_n[i], 3),
                    "lyric_n": round(l_n[i], 3), "lyric_chars": dens[i],
                    "motion_raw": round(raw, 3), "motion_level": level})
    return out


def motion_verdict(mbin: list[dict], open_level_max=3, min_lyric_corr=0.3,
                   min_trend=0.25, peak_pos_min=0.25, min_levels_used=4) -> dict:
    """判定动效是否「跟着歌词走」而不是随机。

    判据（四条同时满足）：
      ① 开场（前 20%）平均动效级别 ≤ open_level_max（不许一开场就满屏动）；
      ② 级别与歌词字数密度正相关 ≥ min_lyric_corr（证明是歌词驱动）；
      ③ 级别随时间呈上升趋势 ≥ min_trend；
      ④ 用到的不同级别数 ≥ min_levels_used（有层次，不是全程一个强度）。
    """
    if not mbin:
        return {"verdict": "TOO_SHORT", "note": "无动效序列"}
    lv = [b["motion_level"] for b in mbin]
    ly = [b["lyric_chars"] for b in mbin]
    n = len(lv)
    k = max(1, round(n * 0.20))
    open_lv = sum(lv[:k]) / k
    peak = max(lv)
    peak_at = lv.index(peak)
    peak_pos = round(peak_at / (n - 1), 2) if n > 1 else 0.0
    lyric_corr = round(_pearson(ly, lv), 3) if n >= 3 else 0.0
    trend = round(_pearson(list(range(n)), lv), 3) if n >= 3 else 0.0
    used = len(set(lv))

    reasons = []
    if open_lv > open_level_max:
        reasons.append(f"开场平均动效 {open_lv:.1f} 级 > {open_level_max}——一开场就满屏动")
    if lyric_corr < min_lyric_corr:
        reasons.append(f"动效与歌词密度相关仅 {lyric_corr}（< {min_lyric_corr}）——像随机而非歌词驱动")
    if trend < min_trend:
        reasons.append(f"动效未随情绪上升（趋势 {trend} < {min_trend}）")
    if used < min_levels_used:
        reasons.append(f"全片只用了 {used} 个级别（< {min_levels_used}）——缺乏动态层次")
    if peak_pos < peak_pos_min:
        reasons.append(f"动效峰值出现在片段 {peak_pos:.0%} 处——过早起峰")

    return {
        "verdict": "MOTION_OK" if not reasons else "MOTION_FAIL",
        "open_level": round(open_lv, 2), "peak_level": peak, "peak_at_s": mbin[peak_at]["t0"],
        "peak_pos": peak_pos, "lyric_corr": lyric_corr, "trend": trend, "levels_used": used,
        "thresholds": {"open_level_max": open_level_max, "min_lyric_corr": min_lyric_corr,
                       "min_trend": min_trend, "peak_pos_min": peak_pos_min,
                       "min_levels_used": min_levels_used},
        "level_seq": lv, "reasons": reasons,
    }


def level_params_for(level: int) -> dict:
    """取某级别的动效参数（供 JS 侧查表：位移 / 镜头速度 / 粒子 / 光影闪动）。"""
    mc = motion_cfg()
    t = mc["level_params"]
    return t.get(str(max(1, min(mc["levels"], int(level))))), t.get("4", {})





def sections(bm_raw, fm, times, bounds, breps, lyric_times=None) -> list[dict]:
    """按边界切段。重复判据 = 段落级重复块(kind='section') + 该段内出现重复歌词行。"""
    n = len(fm)
    lyric_times = lyric_times or []
    idx = [0] + [b for b in bounds] + [n]
    sec_reps = [r for r in breps if r.get("kind") == "section"]
    segs = []
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a < 2 or a >= n:
            continue
        dbs = [r[0] for r in bm_raw[a:min(b, n)]]
        s0, s1 = times[a], times[min(b, n - 1)]
        brev = [r for r in sec_reps if not (r["end_s"] < s0 or r["start_s"] > s1)]
        nly = sum(1 for t in lyric_times if s0 <= t <= s1)
        segs.append({"start_s": round(s0, 2), "end_s": round(s1, 2), "bars": b - a,
                     "mean_db": round(sum(dbs) / len(dbs), 2),
                     "sec_repeat": bool(brev),
                     "sec_repeat_sim": round(max((r["mean_sim"] for r in brev), default=0.0), 3),
                     "dup_lyric_lines": nly,
                     "repeat_flag": bool(brev) or nly > 0})
    if not segs:
        return segs
    for rank, s in enumerate(sorted(segs, key=lambda x: -x["mean_db"]), 1):
        s["energy_rank"] = rank
    half = max(3, len(segs) // 2)
    for s in segs:
        ev = (1 if s["sec_repeat"] else 0) + (1 if s["dup_lyric_lines"] > 0 else 0)
        if ev >= 2 and s["energy_rank"] <= half:
            s["guess"] = "副歌/高潮 ★（复现+重复歌词+高能量）"
        elif s["repeat_flag"] and s["energy_rank"] <= half:
            s["guess"] = "副歌候选（有重复证据）"
        elif s["repeat_flag"]:
            s["guess"] = "副歌候选（重复段，能量偏低）"
        elif s["energy_rank"] <= max(2, half // 2):
            s["guess"] = "主歌/预副歌（高能量区）"
        else:
            s["guess"] = "前奏/尾奏/过渡 或 低能量主歌"
    return segs


def lrc_lines(path: Path) -> list[dict]:
    """解析 LRC。兼容两种格式：
    ① 普通 LRC：[mm:ss.xx]歌词
    ② 逐字卡拉OK LRC：[mm:ss.xx]<mm:ss.xx>逐<mm:ss.xx>字 —— 内联尖括号标记会被剥离。
    """
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\[(\d+):(\d+(?:\.\d+)?)\](.*)", line.strip())
        if not m:
            continue
        text = re.sub(r"<\d+:\d+(?:\.\d+)?>", "", m.group(3)).strip()
        if text and not re.match(r"^(ar|ti|al|by|offset|total|sign|qq|hash)\s*:", m.group(3)):
            out.append({"t": round(int(m.group(1)) * 60 + float(m.group(2)), 3), "text": text})
    return out


def lyric_char_times(lrc: Path) -> list[tuple[float, int]]:
    """从逐字 LRC 抽 (起唱时刻, 该行字数)，用于算「歌词字数密度」。

    优先取第一个逐字内联时间戳（更贴近真实起唱时刻），没有则退回行首时间戳。
    偏移（clip_start）由调用方处理。
    """
    out = []
    for line in lrc.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\[(\d+):(\d+(?:\.\d+)?)\](.*)", line.strip())
        if not m:
            continue
        body = m.group(3)
        if re.match(r"^(ar|ti|al|by|offset|total|sign|qq|hash)\s*:", body):
            continue
        wm = re.search(r"<(\d+):(\d+(?:\.\d+)?)>", body)
        t = (int(wm.group(1)) * 60 + float(wm.group(2))) if wm else \
            (int(m.group(1)) * 60 + float(m.group(2)))
        text = re.sub(r"<\d+:\d+(?:\.\d+)?>", "", body).strip()
        if text:
            out.append((round(t, 3), len(text)))
    return out


def lyric_repeats(lines: list[dict], min_len=4) -> list[dict]:
    """重复歌词行 → 副歌最直接证据。"""
    if not lines:
        return []
    seen: dict[str, list[dict]] = {}
    for l in lines:
        if len(l["text"]) >= min_len:
            seen.setdefault(l["text"], []).append(l)
    return [{"text": t, "times": [x["t"] for x in v], "count": len(v)}
            for t, v in sorted(seen.items(), key=lambda kv: -len(kv[1])) if len(v) >= 2]


# ------------------------------------------------------------------ main
def analyze(path: str, lrc: str = "", clip_start: float | None = None,
            clip_len: float | None = None, chorus_start: float | None = None,
            lead_in: float | None = None, max_lead: float | None = None) -> dict:
    nc = narrative_cfg()
    lead_in = nc["lead_in"] if lead_in is None else lead_in
    max_lead = nc["max_lead"] if max_lead is None else max_lead
    x = decode(path)
    rms, zcr, br = frames(x)
    env = onset_env(rms)
    bpm, phase = tempo(env)
    B = 60.0 / bpm
    bf = beat_feats(rms, zcr, br, env, bpm, phase)
    bm, bt = bars(bf)
    fm = znorm(bm)

    peak_env = downsample(env, DS_HZ_ENV)
    lags = lag_peaks(peak_env)
    breps = bar_repeats(fm, bt)
    peaks = novelty_bounds(fm)

    lyric_lines_l, lyric_rep = [], []
    if lrc and Path(lrc).exists():
        lyric_lines_l = lrc_lines(Path(lrc))
        for l in lyric_lines_l:
            l["beat_index"] = round((l["t"] - phase) / B, 2)
        lyric_rep = lyric_repeats(lyric_lines_l)
    lyr_peak = [r["times"][0] for r in lyric_rep]

    segs = sections(bm, fm, bt, peaks, breps, lyr_peak)

    # —— 叙事节奏：片段窗口推荐 + 情绪爬坡判定 ——
    rec, ramp = None, None
    motion = None
    if chorus_start is not None:
        rec = recommend_clip(segs, chorus_start, lead_in=lead_in, max_lead=max_lead)
        if clip_start is None:
            clip_start = rec["clip_start_s"]
    if clip_start is not None and clip_len:
        bins = ramp_bins(bf, env, clip_start, clip_len)
        ramp = {"clip_start_s": clip_start, "clip_len_s": clip_len,
                "thresholds": {"min_gap_db": nc["min_gap_db"], "min_trend": nc["min_trend"],
                               "peak_position_min": nc["peak_pos_min"]},
                "bins": bins,
                "verdict": ramp_verdict(bins, min_gap_db=nc["min_gap_db"],
                                        min_trend=nc["min_trend"],
                                        peak_pos_min=nc["peak_pos_min"])}

        # —— 约束3：动效强度映射（确定性，非随机）——
        mc = motion_cfg()
        chars = []
        if lrc and Path(lrc).exists():
            chars = [(round(t - clip_start, 3), n) for t, n in lyric_char_times(Path(lrc))
                     if clip_start <= t < clip_start + clip_len]
        mbins = motion_bins(bins, chars, bin_s=mc["bin_s"])
        motion = {
            "clip_start_s": clip_start, "clip_len_s": clip_len, "bin_s": mc["bin_s"],
            "weights": mc["weights"],
            "levels": mbins,
            "level_params": mc["level_params"],
            "verdict": motion_verdict(mbins, open_level_max=mc["open_level_max"],
                                      min_lyric_corr=mc["min_lyric_corr"],
                                      min_trend=mc["min_trend"],
                                      peak_pos_min=mc["peak_pos_min"],
                                      min_levels_used=mc["min_levels_used"]),
        }

    pk = max(rms[1:-1]) if len(rms) > 2 else -20
    hot = [i for i, v in enumerate(rms) if v > pk - 3]
    climax = ({"t_s": round(hot[0] * HOP_MS / 1000, 2),
               "end_s": round(hot[-1] * HOP_MS / 1000, 2),
               "span_s": round((hot[-1] - hot[0]) * HOP_MS / 1000, 2), "db": round(pk, 2)} if hot else None)

    res = {
        "file": Path(path).name,
        "duration_s": round(len(x) / SR, 3),
        "bpm": round(bpm, 2), "half_time_bpm": round(bpm / 2, 2),
        "beat_s": round(B, 4), "first_beat_s": round(phase, 3), "beat_count": len(bf),
        "bar_s": round(B * BAR, 4), "bar_count": len(fm),
        "climax": climax,
        "autocorr_peaks_s": lags,
        "section_repeats": [r for r in breps if r.get("kind") == "section"],
        "phrase_repeats": [r for r in breps if r.get("kind") == "phrase"],
        "sections": segs,
        "lyric_lines": lyric_lines_l,
        "lyric_repeats": lyric_rep,
        "recommended_clip": rec,
        "clip_ramp": ramp,
        "motion_map": motion,
        "caveat": "全部为启发式候选；剪辑起点定案前必须按 round_protocol 2.1 做三重交叉验证"
                  "（① 重复段落帧级互相关 ② 多来源 LRC 句间隔共识 ③ 能量/齐奏锚点外推）。",
    }
    return res


def report(res: dict) -> None:
    print(f"时长 {res['duration_s']}s | BPM {res['bpm']}（半拍 {res['half_time_bpm']}）| 拍长 {res['beat_s']}s "
          f"| 小节 {res['bar_s']}s | 首个拍点 {res['first_beat_s']}s | 拍数 {res['beat_count']}")
    if res["climax"]:
        print(f"能量最高点 {res['climax']['t_s']}s（{res['climax']['db']} dB，{res['climax']['span_s']}s 内持续）")
    print("乐句周期性自相关峰（交叉验证 BPM/拍格用，非副歌间隔）："
          + "，".join(f"{l['lag_s']}s({l['score']})" for l in res["autocorr_peaks_s"]))
    if res["section_repeats"]:
        print("★ 段落级重复块（副歌再现的主证据）：")
        for r in res["section_repeats"][:6]:
            print(f"  滞后 {r['lag_s']:7.2f}s / {r['lag_bars']:3d} 小节　{r['start_s']:7.2f} → {r['end_s']:7.2f}s"
                  f"　{r['run_bars']} 小节　相似度 {r['mean_sim']}")
    else:
        print("★ 段落级重复块：未找到（副歌需靠重复歌词与能量判断）")
    if res["phrase_repeats"]:
        print("乐句级重复（仅参考，不作副歌判据）：")
        for r in res["phrase_repeats"][:4]:
            print(f"  滞后 {r['lag_s']:6.2f}s　{r['start_s']:7.2f} → {r['end_s']:7.2f}s　{r['run_bars']} 小节　{r['mean_sim']}")
    if res.get("lyric_repeats"):
        print("重复歌词行（副歌直接证据）：")
        for r in res["lyric_repeats"][:8]:
            print(f"  ×{r['count']}  {r['text'][:30]}  @ {r['times']}")
    print("结构分段（能量排名 + 重复证据 → 段落角色推断）：")
    for s in res["sections"]:
        print(f"  {s['start_s']:7.2f} → {s['end_s']:7.2f}s  {s['mean_db']:7.2f} dB  能量#{s['energy_rank']:<2} "
              f"段落重复={int(s['sec_repeat'])} 重复歌词={s['dup_lyric_lines']}  推断：{s['guess']}")
    if res.get("lyric_lines"):
        print(f"歌词行：{len(res['lyric_lines'])} 行（已附 beat_index）")

    if res.get("recommended_clip"):
        r = res["recommended_clip"]
        print(f"◆ 推荐片段窗口（叙事节奏优先：先铺垫后高潮）")
        print(f"  片段起点 {r['clip_start_s']}s　铺垫长度 {r['lead_in_s']}s　副歌起点 {r['chorus_start_s']}s")
        print(f"  起点依据：{r['source']}")
    if res.get("clip_ramp"):
        c = res["clip_ramp"]
        print(f"◆ 情绪爬坡（片段 {c['clip_start_s']}s 起，窗宽 2s）")
        bar = "".join("▁▂▃▄▅▆▇█"[min(7, max(0, int((b['db'] - min(x['db'] for x in c['bins'])) /
                          max(0.1, (max(x['db'] for x in c['bins']) - min(x['db'] for x in c['bins']))) * 8)))]
                      for b in c["bins"])
        print(f"  dB 曲线 {bar}")
        for b in c["bins"]:
            print(f"    {b['t0']:5.1f}–{b['t1']:5.1f}s  {b['db']:7.2f} dB  起音密度 {b['onset']:.3f}")
        v = c["verdict"]
        mark = "✔" if v["verdict"] == "RAMP_OK" else "✘"
        print(f"  {mark} {v['verdict']}　开场 {v.get('open_db')} dB / 峰值 {v.get('peak_db')} dB "
              f"（差 {v.get('gap_db')} dB，峰值在 {v.get('peak_at_s')}s = 片段 {v.get('peak_pos', 0):.0%} 处）"
              f"　上升趋势 {v.get('trend')}")
        for r_ in v.get("reasons", []):
            print(f"    · {r_}")
    if res.get("motion_map"):
        mo = res["motion_map"]
        print(f"◆ 动效强度映射（约束3·确定性，权重 能量{mo['weights']['energy']}/起音{mo['weights']['onset']}/歌词{mo['weights']['lyric']}，窗宽 {mo['bin_s']}s）")
        print("  级别序列 " + "".join(str(b["motion_level"]) for b in mo["levels"]))
        print("  逐格明细（时间 / dB / 起音 / 字数 / 级别）：")
        step = max(1, len(mo["levels"]) // 12)
        for b in mo["levels"][::step]:
            print(f"    {b['t0']:5.1f}–{b['t1']:5.1f}s  {b['db']:7.2f} dB  起音 {b['onset']:.3f}  "
                  f"字数 {b['lyric_chars']:.0f}  → 动效 {b['motion_level']} 级")
        v = mo["verdict"]
        th = v.get("thresholds", {})
        mark = "✔" if v["verdict"] == "MOTION_OK" else "✘"
        print(f"  {mark} {v['verdict']}　开场均级 {v.get('open_level')}（阈值 ≤{th.get('open_level_max')}）"
              f"　峰值 {v.get('peak_level')} 级 @ {v.get('peak_at_s')}s（片段 {v.get('peak_pos', 0):.0%}）"
              f"　歌词相关 {v.get('lyric_corr')}（阈值 ≥{th.get('min_lyric_corr')}）"
              f"　趋势 {v.get('trend')}（阈值 ≥{th.get('min_trend')}）　用了几级 {v.get('levels_used')}"
              f"（阈值 ≥{th.get('min_levels_used')}）")
        for r_ in v.get("reasons", []):
            print(f"    · {r_}")
        print("  查表参数（JS 侧必须按此驱动，不得自行发挥）：")
        for lv in sorted({b["motion_level"] for b in mo["levels"]}):
            p = mo["level_params"].get(str(lv), {})
            print(f"    {lv} 级 → 位移 {p.get('displacement')}　镜头速度 {p.get('camera_speed')}　"
                  f"粒子 {p.get('particle')}　光影闪动 {p.get('light_flicker')}　{p.get('note', '')}")
    print(f"⚠ {res['caveat']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("song")
    ap.add_argument("--out", default="")
    ap.add_argument("--lrc", default="")
    ap.add_argument("--chorus-start", type=float, default=None,
                    help="副歌/高潮起点（秒）；给出后会推荐带铺垫的片段窗口")
    ap.add_argument("--clip-start", type=float, default=None, help="手动指定片段起点（秒）")
    ap.add_argument("--clip-len", type=float, default=None, help="片段时长（秒）")
    ap.add_argument("--lead-in", type=float, default=None, help="副歌前至少保留的铺垫秒数（默认取 config.json）")
    ap.add_argument("--max-lead", type=float, default=None, help="铺垫最多回溯到上一段开头的秒数（默认取 config.json）")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    res = analyze(a.song, a.lrc, a.clip_start, a.clip_len, a.chorus_start, a.lead_in, a.max_lead)
    if a.out:
        o = Path(a.out)
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    report(res)
    if a.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
