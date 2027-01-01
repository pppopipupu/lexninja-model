"""Generate the 100M-sample A10 report for the 4-loop baseline and the two
6-loop inference mappings. Episode JSON is the only input: the 6-loop runs
have no trace, so this report deliberately does not invent card/relic stats.
"""
from __future__ import annotations

import html
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean, median

import build_summary_30m as b30

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "evaluation/a0-5m/heldout-a10"
OUT_DIR = ROOT / "evaluation/100m"
OUT_HTML = OUT_DIR / "summary-100m.html"
OUT_JSON = OUT_DIR / "summary-100m-data.json"

TAGS = {
    "e85": "rdt8m-85m-a10-ema-greedy",
    "e100": "rdt8m-100m-a10-ema-greedy",
    "mid": "rdt8m-100m-a10-ema-loop6-mid",
    "clamp": "rdt8m-100m-a10-ema-loop6-clamp",
}

LABELS = {
    "e85": "85M · 4 圈基线",
    "e100": "100M · 4 圈基线",
    "mid": "100M · 6 圈中间映射",
    "clamp": "100M · 6 圈双端映射",
}

COLORS = {
    "e85": "#34d399",
    "e100": "#94a3b8",
    "mid": "#38bdf8",
    "clamp": "#c084fc",
}


def pct(num: float, den: float) -> float:
    return round(100.0 * num / den, 2) if den else 0.0


def wilson(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def fmt_pct(v: float, digits: int = 2) -> str:
    return f"{v:.{digits}f}%"


def fmt_delta(v: float, unit: str = "pp") -> str:
    cls = "pos" if v > 0 else "neg" if v < 0 else "neu"
    return f'<span class="delta {cls}">{v:+.2f}{unit}</span>'


def fmt_int_delta(v: int) -> str:
    cls = "pos" if v > 0 else "neg" if v < 0 else "neu"
    return f'<span class="delta {cls}">{v:+d}</span>'


def norm_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def load_eval(key: str) -> dict:
    tag = TAGS[key]
    raw = json.loads((EVAL_DIR / f"{tag}.json").read_text(encoding="utf-8"))
    eps = raw["episodes"]
    n = len(eps)
    assert n == raw["expected_episodes"] == raw["completed_episodes"], (key, n, raw.get("expected_episodes"))
    assert not raw["partial"], key
    wins = sum(e["result"] == "win" for e in eps)
    losses = n - wins
    lo = raw["summary"]["all"]["lo"] * 100.0
    hi = raw["summary"]["all"]["hi"] * 100.0
    act2 = sum(e["act"] >= 1 for e in eps)
    act3 = sum(e["act"] >= 2 for e in eps)
    floors = [int(e["floor"]) for e in eps]
    losses_eps = [e for e in eps if e["result"] != "win"]

    strata = {}
    for skey, sval in raw.get("strata", {}).items():
        if skey.endswith("|stratified"):
            continue
        act1 = skey.rsplit("|", 1)[-1]
        strata[act1] = {
            "n": sval["n"],
            "wins": sval["wins"],
            "win_rate": round(sval["win_rate"] * 100.0, 2),
            "ci_lo": round(sval["lo"] * 100.0, 2),
            "ci_hi": round(sval["hi"] * 100.0, 2),
            "mean_floor": round(sval["mean_floor"], 2),
        }

    floor_bins = Counter()
    for f in floors:
        if f <= 17:
            floor_bins["≤17"] += 1
        elif f <= 35:
            floor_bins["18–35"] += 1
        elif f <= 48:
            floor_bins["36–48"] += 1
        else:
            floor_bins["49–51"] += 1

    policy = raw.get("policy", {})
    return {
        "key": key,
        "tag": tag,
        "label": LABELS[key],
        "policy": policy,
        "n": n,
        "wins": wins,
        "losses": losses,
        "win_rate": pct(wins, n),
        "ci_lo": round(lo, 2),
        "ci_hi": round(hi, 2),
        "mean_floor": round(raw["summary"]["all"]["mean_floor"], 2),
        "median_floor": round(float(median(floors)), 1),
        "max_floor": max(floors),
        "act2": act2,
        "act3": act3,
        "mean_elites": round(mean(e.get("elites_won", 0) for e in eps), 2),
        "mean_bosses": round(mean(e.get("bosses_won", 0) for e in eps), 2),
        "mean_combats": round(mean(e.get("combats_won", 0) for e in eps), 2),
        "mean_decisions": round(mean(e.get("decisions", 0) for e in eps), 1),
        "mean_seconds": round(mean(e.get("seconds", 0.0) for e in eps), 2),
        "room_deaths": dict(Counter(e.get("room", "?") for e in losses_eps).most_common()),
        "foes_at_loss": [
            [b30.enemy_label(k), v]
            for k, v in Counter("+".join(e.get("enemies") or []) for e in losses_eps).most_common(5)
        ],
        "floor_bins": {k: floor_bins.get(k, 0) for k in ("≤17", "18–35", "36–48", "49–51")},
        "strata": strata,
        "ep_map": {e["seed"]: {"result": e["result"], "floor": e["floor"]} for e in eps},
    }


def paired(base: dict, curr: dict) -> dict:
    m0 = base["ep_map"]
    m1 = curr["ep_map"]
    seeds = sorted(set(m0) & set(m1))
    assert len(seeds) == len(m0) == len(m1), (base["tag"], curr["tag"], len(seeds))
    both_win = only_curr = only_base = both_loss = 0
    for s in seeds:
        w0 = m0[s]["result"] == "win"
        w1 = m1[s]["result"] == "win"
        if w0 and w1:
            both_win += 1
        elif w1:
            only_curr += 1
        elif w0:
            only_base += 1
        else:
            both_loss += 1
    fl_diffs = [m1[s]["floor"] - m0[s]["floor"] for s in seeds]
    b, c = only_curr, only_base
    z = (b - c) / math.sqrt(b + c) if (b + c) > 0 else 0.0
    return {
        "base": base["tag"],
        "curr": curr["tag"],
        "base_label": base["label"],
        "curr_label": curr["label"],
        "n": len(seeds),
        "both_win": both_win,
        "only_curr_win": only_curr,
        "only_base_win": only_base,
        "both_loss": both_loss,
        "net_wins": only_curr - only_base,
        "mcnemar_z": round(z, 2),
        "p": round(norm_p(z), 4),
        "floor_diff_mean": round(mean(fl_diffs), 2),
        "floor_improved": sum(1 for d in fl_diffs if d > 0),
        "floor_regressed": sum(1 for d in fl_diffs if d < 0),
        "floor_tied": sum(1 for d in fl_diffs if d == 0),
    }


def svg_win_chart(evals: dict, order: list[str]) -> str:
    w, h = 800, 310
    pl, pr, pt, pb = 105, 30, 34, 50
    iw, ih = w - pl - pr, h - pt - pb
    max_y = 70.0
    y = lambda v: pt + ih - (v / max_y) * ih
    grid = []
    for g in range(0, 71, 10):
        yy = y(g)
        grid.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{w - pr}" y2="{yy:.1f}" stroke="#263042" stroke-width="1"/>')
        grid.append(f'<text x="{pl - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#8b9bb4" font-size="10">{g}%</text>')
    rows = []
    slot = iw / len(order)
    bar_w = 50
    for i, key in enumerate(order):
        e = evals[key]
        cx = pl + slot * (i + 0.5)
        top = y(e["win_rate"])
        lo = y(e["ci_lo"])
        hi = y(e["ci_hi"])
        color = COLORS[key]
        rows.append(f'<rect x="{cx - bar_w / 2:.1f}" y="{top:.1f}" width="{bar_w}" height="{pt + ih - top:.1f}" rx="4" fill="{color}" fill-opacity="0.85"/>')
        rows.append(f'<line x1="{cx:.1f}" y1="{lo:.1f}" x2="{cx:.1f}" y2="{hi:.1f}" stroke="#f8fafc" stroke-width="1.4"/>')
        rows.append(f'<line x1="{cx - 7:.1f}" y1="{lo:.1f}" x2="{cx + 7:.1f}" y2="{lo:.1f}" stroke="#f8fafc" stroke-width="1.4"/>')
        rows.append(f'<line x1="{cx - 7:.1f}" y1="{hi:.1f}" x2="{cx + 7:.1f}" y2="{hi:.1f}" stroke="#f8fafc" stroke-width="1.4"/>')
        rows.append(f'<text x="{cx:.1f}" y="{top - 8:.1f}" text-anchor="middle" fill="#f8fafc" font-size="12" font-weight="700">{e["win_rate"]:.2f}%</text>')
        rows.append(f'<text x="{cx:.1f}" y="{h - 28}" text-anchor="middle" fill="#e2e8f0" font-size="10">{html.escape(e["label"])}</text>')
        rows.append(f'<text x="{cx:.1f}" y="{h - 13}" text-anchor="middle" fill="#8b9bb4" font-size="10">{e["wins"]}/{e["n"]}</text>')
    return f'''<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="A10 胜率与 95% 置信区间">
  {''.join(grid)}
  {''.join(rows)}
  <line x1="{pl}" y1="{pt + ih}" x2="{w - pr}" y2="{pt + ih}" stroke="#475569" stroke-width="1"/>
  <text x="{pl}" y="18" fill="#cbd5e1" font-size="12" font-weight="600">A10 胜率与 95% Wilson 区间（同一组 1,000 个留出种子）</text>
</svg>'''


def svg_pair_chart(pairs: list[dict]) -> str:
    w, h = 800, 300
    pl, pr, pt = 155, 28, 56
    row_h = 43
    bar_w = w - pl - pr
    colors = {"both_win": "#34d399", "only_curr_win": "#38bdf8", "only_base_win": "#fb7185", "both_loss": "#475569"}
    parts = [
        f'<text x="20" y="22" fill="#cbd5e1" font-size="12" font-weight="600">同种子配对结果（每行 1,000 局）</text>',
        f'<text x="{pl}" y="41" fill="#8b9bb4" font-size="10">绿=双胜 · 蓝=仅后者胜 · 红=仅前者胜 · 灰=双败</text>',
    ]
    for i, p in enumerate(pairs):
        yy = pt + i * row_h
        parts.append(f'<text x="{pl - 8}" y="{yy + 16}" text-anchor="end" fill="#e2e8f0" font-size="10.5">{html.escape(p["short"])}</text>')
        x = pl
        for field in ("both_win", "only_curr_win", "only_base_win", "both_loss"):
            n = p[field]
            seg = bar_w * n / p["n"]
            if seg > 0:
                parts.append(f'<rect x="{x:.1f}" y="{yy}" width="{seg:.1f}" height="22" fill="{colors[field]}"><title>{field}: {n}</title></rect>')
                if seg >= 25:
                    parts.append(f'<text x="{x + seg / 2:.1f}" y="{yy + 15}" text-anchor="middle" fill="#08111f" font-size="9.5" font-weight="700">{n}</text>')
            x += seg
        parts.append(f'<text x="{w - pr + 4}" y="{yy + 15}" fill="#cbd5e1" font-size="10">{p["net_wins"]:+d}</text>')
    parts.append(f'<text x="{w - pr + 4}" y="42" fill="#8b9bb4" font-size="9">净胜</text>')
    return f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="同种子配对结果">{"".join(parts)}</svg>'


def build_html(evals: dict, pairs: list[dict]) -> str:
    e85, e100, mid, clamp = (evals[k] for k in ("e85", "e100", "mid", "clamp"))
    p85 = next(p for p in pairs if p["base"] == TAGS["e85"] and p["curr"] == TAGS["e100"])
    pmid = next(p for p in pairs if p["base"] == TAGS["e100"] and p["curr"] == TAGS["mid"])
    pclamp = next(p for p in pairs if p["base"] == TAGS["e100"] and p["curr"] == TAGS["clamp"])

    def kpi(e: dict, accent: str, extra: str = "") -> str:
        delta = e["win_rate"] - e100["win_rate"]
        delta_html = fmt_delta(delta) if e["key"] not in ("e100",) else '<span class="muted">基准</span>'
        return f'''<div class="kpi" style="border-color:{accent}55;background:linear-gradient(180deg,{accent}12 0%,var(--card) 100%)">
  <div class="label">{html.escape(e["label"])}</div>
  <div class="val">{e["win_rate"]:.2f}%</div>
  <div class="meta">{e["wins"]} / {e["n"]} 胜 · 95% CI [{e["ci_lo"]:.2f}%, {e["ci_hi"]:.2f}%]</div>
  <div class="meta">均层 {e["mean_floor"]:.2f} · 中位层 {e["median_floor"]:.0f} · 对 100M-4圈 {delta_html}{extra}</div>
</div>'''

    def result_row(e: dict, strong: bool = False) -> str:
        name = f'<b>{html.escape(e["label"])}</b>' if strong else html.escape(e["label"])
        policy = e["policy"]
        loops = policy.get("core_repeats", 4)
        mp = policy.get("loop_step_map")
        map_txt = "原生 4 圈" if not mp else "[" + ",".join(str(x) for x in mp) + "]"
        return f'''<tr>
  <td>{name}</td><td class="num">{loops} / {map_txt}</td><td class="num">{e["wins"]} / {e["n"]}</td>
  <td class="num"><b>{e["win_rate"]:.2f}%</b></td><td class="num">[{e["ci_lo"]:.2f}%, {e["ci_hi"]:.2f}%]</td>
  <td class="num">{e["mean_floor"]:.2f}</td><td class="num">{e["median_floor"]:.0f}</td>
  <td class="num">{e["act2"]}</td><td class="num">{e["act3"]}</td>
  <td class="num">{e["mean_elites"]:.2f}</td><td class="num">{e["mean_bosses"]:.2f}</td>
  <td class="num">{e["mean_decisions"]:.1f}</td>
</tr>'''

    def pair_row(p: dict) -> str:
        pcls = "pos" if p["p"] < 0.05 else "neu"
        return f'''<tr>
  <td>{html.escape(p["base_label"])} → {html.escape(p["curr_label"])}</td>
  <td class="num">{p["n"]}</td><td class="num">{p["both_win"]}</td>
  <td class="num">{p["only_curr_win"]}</td><td class="num">{p["only_base_win"]}</td>
  <td class="num">{p["both_loss"]}</td><td class="num">{fmt_int_delta(p["net_wins"])}</td>
  <td class="num">{p["mcnemar_z"]:+.2f}</td>
  <td class="num"><span class="delta {pcls}">{p["p"]:.4f}</span></td>
  <td class="num">{p["floor_diff_mean"]:+.2f}</td>
  <td class="num">{p["floor_improved"]} / {p["floor_regressed"]} / {p["floor_tied"]}</td>
</tr>'''

    def strata_rows(e: dict) -> str:
        out = []
        for act1 in ("OVERGROWTH", "UNDERDOCKS"):
            s = e["strata"].get(act1)
            if not s:
                continue
            out.append(f'''<tr><td>{html.escape(e["label"])}</td><td>{act1}</td>
  <td class="num">{s["n"]}</td><td class="num">{s["wins"]}</td><td class="num"><b>{s["win_rate"]:.2f}%</b></td>
  <td class="num">[{s["ci_lo"]:.2f}%, {s["ci_hi"]:.2f}%]</td><td class="num">{s["mean_floor"]:.2f}</td></tr>''')
        return "".join(out)

    def failure_cell(e: dict) -> str:
        room = " · ".join(f'{html.escape(k)} {v}' for k, v in e["room_deaths"].items())
        foes = " · ".join(f'{html.escape(k)} {v}' for k, v in e["foes_at_loss"])
        return f'<td>{e["losses"]}<br><span class="muted">{room}</span></td><td class="muted">{foes}</td>'

    def floor_rows(e: dict) -> str:
        cells = "".join(f'<td class="num">{e["floor_bins"][k]} <span class="muted">({pct(e["floor_bins"][k], e["n"]):.1f}%)</span></td>' for k in ("≤17", "18–35", "36–48", "49–51"))
        return f'<tr><td>{html.escape(e["label"])}</td>{cells}</tr>'

    chart_order = ["e85", "e100", "mid", "clamp"]
    pair_short = {
        (TAGS["e85"], TAGS["e100"]): "85M 4圈 → 100M 4圈",
        (TAGS["e100"], TAGS["mid"]): "100M 4圈 → 6圈 mid",
        (TAGS["e100"], TAGS["clamp"]): "100M 4圈 → 6圈 clamp",
        (TAGS["mid"], TAGS["clamp"]): "6圈 mid → 6圈 clamp",
    }
    for p in pairs:
        p["short"] = pair_short[(p["base"], p["curr"])]

    return f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>蕾忍 · 100M 检查点 A10 · 4 圈 / 6 圈 1,000 同种子评测报告</title>
<style>
:root {{
  --bg: #0b1120; --card: #111a2e; --card2: #16223a; --border: #22304d;
  --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; --green: #34d399;
  --amber: #f59e0b; --pink: #f472b6; --purple: #c084fc; --red: #fb7185;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); line-height: 1.55; }}
.wrap {{ max-width: 1400px; margin: 0 auto; padding: 28px 20px 64px; }}
header {{ background: linear-gradient(135deg, #132240 0%, #0f172a 50%, #31122f 100%); border: 1px solid var(--border); border-radius: 16px; padding: 26px 30px; margin-bottom: 22px; }}
h1 {{ margin: 0 0 8px; font-size: 26px; letter-spacing: 0.2px; }}
h2 {{ margin: 0 0 14px; font-size: 18px; border-left: 4px solid var(--accent); padding-left: 10px; }}
h3 {{ margin: 16px 0 10px; font-size: 15px; color: #cbd5e1; }}
.sub {{ color: var(--muted); font-size: 14px; margin: 0; }}
.badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; background: rgba(56,189,248,0.14); color: var(--accent); border: 1px solid rgba(56,189,248,0.3); margin-right: 8px; }}
.badge.green {{ background: rgba(52,211,153,0.14); color: var(--green); border-color: rgba(52,211,153,0.3); }}
.badge.purple {{ background: rgba(192,132,252,0.14); color: var(--purple); border-color: rgba(192,132,252,0.3); }}
.badge.pink {{ background: rgba(244,114,182,0.14); color: var(--pink); border-color: rgba(244,114,182,0.3); }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 14px; margin-bottom: 22px; }}
.kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px 20px; }}
.kpi .label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }}
.kpi .val {{ font-size: 28px; font-weight: 700; margin: 6px 0 4px; color: #f8fafc; }}
.kpi .meta {{ font-size: 12.5px; color: var(--muted); }}
.section {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 22px 24px; margin-bottom: 20px; }}
.grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 18px; }}
.chart-svg {{ width: 100%; height: auto; background: #0d1526; border-radius: 10px; border: 1px solid var(--border); }}
table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }}
th {{ color: #94a3b8; font-weight: 600; background: #0e1729; }}
td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
.muted {{ color: var(--muted); font-size: 12px; }}
.delta.pos {{ color: var(--green); font-weight: 600; }}
.delta.neg {{ color: var(--red); font-weight: 600; }}
.delta.neu {{ color: var(--muted); }}
.callout {{ background: #132238; border-left: 4px solid var(--green); border-radius: 8px; padding: 12px 16px; margin: 12px 0; font-size: 13.5px; }}
.callout.pink {{ border-left-color: var(--pink); background: #261428; }}
.callout.amber {{ border-left-color: var(--amber); background: #241d10; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 14px; color: var(--muted); font-size: 12px; margin-top: 8px; }}
.legend span::before {{ content: ""; display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 5px; background: currentColor; vertical-align: middle; }}
code, .mono {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }}
code {{ color: #cbd5e1; background: #0d1526; padding: 1px 5px; border-radius: 4px; }}
a {{ color: var(--accent); text-decoration: none; }}
a:hover {{ text-decoration: underline; }}
footer {{ color: var(--muted); font-size: 12px; margin-top: 18px; }}
@media (max-width: 600px) {{ .wrap {{ padding: 14px 10px 40px; }} header, .section {{ padding: 18px 16px; }} h1 {{ font-size: 21px; }} table {{ font-size: 12px; }} th, td {{ padding: 6px; }} }}
</style>
</head>
<body>
<div class="wrap">
<header>
  <div style="margin-bottom:8px;">
    <span class="badge green">100M 最终检查点</span>
    <span class="badge pink">A10 · 1,000 同种子</span>
    <span class="badge">6 圈推理实验</span>
    <span class="badge purple">EMA · greedy</span>
  </div>
  <h1>蕾忍 · 100M 检查点 A10 · 4 圈 / 6 圈 1,000 同种子评测报告</h1>
  <p class="sub">检查点：<code>lex-a0-rdt8m-20m-fix-20261222/ckpt/latest.pt</code>（version 12993，100,033,047 样本） · 模型 <code>lex-rdt-8m</code> · EMA 权重 · 贪心解码 · 相同 1,000 个留出种子，逐局配对 · 最多 5,000 决策</p>
</header>

<div class="kpi-grid">
  {kpi(e85, COLORS["e85"])}
  {kpi(e100, COLORS["e100"])}
  {kpi(mid, COLORS["mid"])}
  {kpi(clamp, COLORS["clamp"])}
</div>

<div class="section">
  <h2>结论先行</h2>
  <div class="callout">
    <b>100M 训练本身有效：</b>同一组 1,000 个种子上，100M 4 圈相对 85M 4 圈的净胜为 <b>{p85["net_wins"]:+d}</b> 局（{e100["win_rate"] - e85["win_rate"]:+.2f}pp，McNemar z={p85["mcnemar_z"]:+.2f}，p={p85["p"]:.4f}），平均楼层 {p85["floor_diff_mean"]:+.2f}。这是显著提升。
  </div>
  <div class="callout pink">
    <b>6 圈不是稳定提升：</b>6 圈中间映射相对 4 圈净胜 <b>{pmid["net_wins"]:+d}</b> 局（{mid["win_rate"] - e100["win_rate"]:+.2f}pp，z={pmid["mcnemar_z"]:+.2f}，p={pmid["p"]:.4f}）；6 圈双端映射净胜 <b>{pclamp["net_wins"]:+d}</b> 局（{clamp["win_rate"] - e100["win_rate"]:+.2f}pp，z={pclamp["mcnemar_z"]:+.2f}，p={pclamp["p"]:.4f}）。两者都落在抽样噪声范围内，不能视为优于 4 圈。
  </div>
  <div class="callout amber">
    <b>范围限制：</b>本报告只覆盖 <b>A10</b>；100M 的 A0/A8 尚未评测。6 圈运行只有 episode 级 JSON，没有 trace，因此没有卡牌、遗物、事件选择拆分。当前模组部署的是 <b>8 圈共享核心</b>，不是本报告的 6 圈；本报告不能替代模组 8 圈的运行时验证。
  </div>
</div>

<div class="section">
  <h2>1. 结果总表</h2>
  <table>
    <thead><tr>
      <th>方案</th><th class="num">圈数 / 映射</th><th class="num">胜场</th><th class="num">胜率</th>
      <th class="num">95% CI</th><th class="num">均层</th><th class="num">中位层</th>
      <th class="num">二幕到达</th><th class="num">三幕到达</th><th class="num">平均精英</th><th class="num">平均 Boss</th><th class="num">决策/局</th>
    </tr></thead>
    <tbody>
      {result_row(e85, False)}
      {result_row(e100, True)}
      {result_row(mid, True)}
      {result_row(clamp, True)}
    </tbody>
  </table>
  <p class="muted">“二幕/三幕到达”按 episode 的 <code>act≥1 / act≥2</code> 计数；4 圈为检查点原生循环，中间映射为 <code>[0,1,1,2,2,3]</code>，双端映射为 <code>[0,1,2,3,3,3]</code>。CI 为 Wilson 区间。</p>
</div>

<div class="section">
  <h2>2. 胜率与同种子配对</h2>
  <div class="grid-2">
    <div>{svg_win_chart(evals, chart_order)}</div>
    <div>{svg_pair_chart(pairs)}</div>
  </div>
  <table style="margin-top:16px;">
    <thead><tr>
      <th>对比</th><th class="num">种子</th><th class="num">双胜</th><th class="num">仅后者胜</th><th class="num">仅前者胜</th>
      <th class="num">双败</th><th class="num">净胜</th><th class="num">McNemar z</th><th class="num">p</th><th class="num">均层差</th><th class="num">层 +/ - /=</th>
    </tr></thead>
    <tbody>
      {''.join(pair_row(p) for p in pairs)}
    </tbody>
  </table>
  <p class="muted">McNemar z 使用 <code>(仅后者胜 − 仅前者胜) / sqrt(仅后者胜 + 仅前者胜)</code>，未做连续性校正；p 为双侧正态近似。</p>
</div>

<div class="section">
  <h2>3. 按第一幕分层</h2>
  <table>
    <thead><tr><th>方案</th><th>第一幕</th><th class="num">局数</th><th class="num">胜场</th><th class="num">胜率</th><th class="num">95% CI</th><th class="num">均层</th></tr></thead>
    <tbody>{''.join(strata_rows(e) for e in (e85, e100, mid, clamp))}</tbody>
  </table>
  <p class="muted">每幕 1,000 局中约 515 局 OVERGROWTH、485 局 UNDERDOCKS；分层后单格样本约 500，区间明显变宽。</p>
</div>

<div class="section">
  <h2>4. 失败画像与终局楼层</h2>
  <table>
    <thead><tr><th>方案</th><th class="num">败局</th><th>败因房间</th><th>败因敌人 Top 5</th></tr></thead>
    <tbody>
      {''.join(f'<tr><td>{html.escape(e["label"])}</td>{failure_cell(e)}</tr>' for e in (e85, e100, mid, clamp))}
    </tbody>
  </table>
  <table style="margin-top:16px;">
    <thead><tr><th>方案</th><th class="num">终局 ≤17 层</th><th class="num">18–35 层</th><th class="num">36–48 层</th><th class="num">49–51 层</th></tr></thead>
    <tbody>{''.join(floor_rows(e) for e in (e85, e100, mid, clamp))}</tbody>
  </table>
  <p class="muted">败因房间按失败局的 <code>room</code> 统计；敌人按失败局的 <code>enemies</code> 组合统计。楼层分段用于观察终局分布，不代表严格幕边界。</p>
</div>

<div class="section">
  <h2>5. 方法与数据</h2>
  <table>
    <tr><th style="width:160px;">检查点</th><td><code>src/SpireNet/runs/lex-a0-rdt8m-20m-fix-20261222/ckpt/latest.pt</code></td></tr>
    <tr><th>训练量</th><td>version 12993；100,033,047 样本；12,993 updates；训练预算 <code>max_samples=100,032,000</code></td></tr>
    <tr><th>推理</th><td>EMA 权重；贪心；<code>core_repeats=4</code> 为基线；6 圈使用 <code>mid [0,1,1,2,2,3]</code> 或 <code>clamp [0,1,2,3,3,3]</code>；<code>cycle_ban=true</code></td></tr>
    <tr><th>种子</th><td>1,000 个固定留出种子；四组结果使用同一组种子；所有运行均完整，无 partial</td></tr>
    <tr><th>状态</th><td>4 圈与 6 圈均为 A10；100M 的 A0/A8 未评测；6 圈没有 trace，只有 episode JSON</td></tr>
  </table>
  <h3>原始文件</h3>
  <ul>
    <li><a href="../a0-5m/heldout-a10/rdt8m-85m-a10-ema-greedy.json">85M · 4 圈 JSON</a></li>
    <li><a href="../a0-5m/heldout-a10/rdt8m-100m-a10-ema-greedy.json">100M · 4 圈 JSON</a>（含 trace）</li>
    <li><a href="../a0-5m/heldout-a10/rdt8m-100m-a10-ema-loop6-mid.json">100M · 6 圈中间映射 JSON</a></li>
    <li><a href="../a0-5m/heldout-a10/rdt8m-100m-a10-ema-loop6-clamp.json">100M · 6 圈双端映射 JSON</a></li>
    <li><a href="../85m/summary-85m.html">85M 汇总报告</a></li>
  </ul>
  <p class="muted">本页由 <code>tools/build_summary_100m.py</code> 从上述 JSON 生成；不读取训练过程，不修改评测标签。生成时间：{datetime.now().strftime("%Y-%m-%d %H:%M")}。</p>
</div>

<footer>
  蕾忍 · LexNinja2 · 100M 检查点 A10 评测 · 数据文件位于 <code>evaluation/a0-5m/heldout-a10/</code>
</footer>
</div>
</body>
</html>
'''


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    evals = {key: load_eval(key) for key in TAGS}
    pair_defs = [
        ("e85", "e100"),
        ("e100", "mid"),
        ("e100", "clamp"),
        ("mid", "clamp"),
    ]
    pairs = [paired(evals[a], evals[b]) for a, b in pair_defs]
    html_str = build_html(evals, pairs)

    compact = {
        "meta": {
            "checkpoint": "src/SpireNet/runs/lex-a0-rdt8m-20m-fix-20261222/ckpt/latest.pt",
            "version": 12993,
            "samples": 100033047,
            "ascension": 10,
            "seed_count": 1000,
            "generated": datetime.now().isoformat(timespec="seconds"),
            "note": "6-loop runs have episode JSON but no trace; no card/relic behavior tables.",
        },
        "evals": {
            k: {kk: vv for kk, vv in v.items() if kk != "ep_map"}
            for k, v in evals.items()
        },
        "pairs": pairs,
    }
    OUT_HTML.write_text(html_str, encoding="utf-8")
    OUT_JSON.write_text(json.dumps(compact, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {OUT_HTML} ({len(html_str):,} chars)")
    print(f"WROTE {OUT_JSON}")
    for key in TAGS:
        e = evals[key]
        print(
            f"  {e['label']}: {e['wins']}/{e['n']} ({e['win_rate']:.2f}%, "
            f"[{e['ci_lo']:.2f}, {e['ci_hi']:.2f}]), floor {e['mean_floor']:.2f}"
        )
    for p in pairs:
        print(
            f"  {p['base_label']} -> {p['curr_label']}: net {p['net_wins']:+d}, "
            f"z={p['mcnemar_z']:+.2f}, p={p['p']:.4f}, floor {p['floor_diff_mean']:+.2f}"
        )


if __name__ == "__main__":
    main()
