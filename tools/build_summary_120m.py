"""Generate the 120M-sample A10 report (85M -> 100M -> 120M 4/5/6-loop)
and the 50M -> 120M training slowdown diagnostic from real eval JSONs,
metrics.jsonl, and episodes.jsonl. No synthetic or unevaluated numbers.
"""
from __future__ import annotations

import html
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, median

import build_summary_30m as b30

ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = ROOT / "src/SpireNet/runs/lex-a0-rdt8m-20m-fix-20261222"
EVAL_DIR = ROOT / "evaluation/a0-5m/heldout-a10"
OUT_DIR = ROOT / "evaluation/120m"
OUT_HTML = OUT_DIR / "summary-120m.html"
OUT_JSON = OUT_DIR / "summary-120m-data.json"

TAGS = {
    "e85": "rdt8m-85m-a10-ema-greedy",
    "e100": "rdt8m-100m-a10-ema-greedy",
    "e120_4": "rdt8m-120m-a10-ema-loop4",
    "e120_5": "rdt8m-120m-a10-ema-loop5",
    "e120_6": "rdt8m-120m-a10-ema-loop6",
}

LABELS = {
    "e85": "85M · 4 圈",
    "e100": "100M · 4 圈",
    "e120_4": "120M · 4 圈",
    "e120_5": "120M · 5 圈相位",
    "e120_6": "120M · 6 圈相位",
}

COLORS = {
    "e85": "#94a3b8",
    "e100": "#38bdf8",
    "e120_4": "#34d399",
    "e120_5": "#f59e0b",
    "e120_6": "#c084fc",
}


def pct(num: float, den: float) -> float:
    return round(100.0 * num / den, 2) if den else 0.0


def norm_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def fmt_delta(v: float, unit: str = "pp") -> str:
    cls = "pos" if v > 0 else "neg" if v < 0 else "neu"
    return f'<span class="delta {cls}">{v:+.2f}{unit}</span>'


def fmt_int_delta(v: int) -> str:
    cls = "pos" if v > 0 else "neg" if v < 0 else "neu"
    return f'<span class="delta {cls}">{v:+d}</span>'


def load_eval(key: str) -> dict:
    tag = TAGS[key]
    raw = json.loads((EVAL_DIR / f"{tag}.json").read_text(encoding="utf-8"))
    eps = raw["episodes"]
    n = len(eps)
    assert n == raw["expected_episodes"] == raw["completed_episodes"], (key, n)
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

    act_room = Counter((e["act"] + 1, e.get("room", "?")) for e in losses_eps)
    act_room_dict = {f"A{a}-{r}": act_room.get((a, r), 0) for a in (1, 2, 3) for r in ("Monster", "Elite", "Boss")}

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
        "a3_conv": pct(wins, act3),
        "a1_loss": sum(1 for e in losses_eps if e["act"] == 0),
        "a2_loss": sum(1 for e in losses_eps if e["act"] == 1),
        "a3_loss": sum(1 for e in losses_eps if e["act"] >= 2),
        "mean_elites": round(mean(e.get("elites_won", 0) for e in eps), 2),
        "mean_bosses": round(mean(e.get("bosses_won", 0) for e in eps), 2),
        "mean_combats": round(mean(e.get("combats_won", 0) for e in eps), 2),
        "mean_decisions": round(mean(e.get("decisions", 0) for e in eps), 1),
        "mean_seconds": round(mean(e.get("seconds", 0.0) for e in eps), 2),
        "room_deaths": dict(Counter(e.get("room", "?") for e in losses_eps).most_common()),
        "act_room_deaths": act_room_dict,
        "foes_at_loss": [
            [b30.enemy_label(k), v]
            for k, v in Counter("+".join(e.get("enemies") or []) for e in losses_eps).most_common(5)
        ],
        "floor_bins": {k: floor_bins.get(k, 0) for k in ("≤17", "18–35", "36–48", "49–51")},
        "strata": strata,
        "ep_map": {e["seed"]: {"result": e["result"], "floor": e["floor"], "act": e["act"], "room": e.get("room", "?")} for e in eps},
    }


def paired(base: dict, curr: dict, short: str) -> dict:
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
        "short": short,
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
        "total_flips": only_curr + only_base,
        "mcnemar_z": round(z, 2),
        "p": round(norm_p(z), 4),
        "floor_diff_mean": round(mean(fl_diffs), 2),
        "floor_improved": sum(1 for d in fl_diffs if d > 0),
        "floor_regressed": sum(1 for d in fl_diffs if d < 0),
        "floor_tied": sum(1 for d in fl_diffs if d == 0),
    }


def load_training_diagnostics() -> dict:
    ver_to_s: dict[int, int] = {}
    m_5m: dict[int, list[dict]] = defaultdict(list)
    ent_kind_10m: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    ev_kind_10m: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    with (RUN_DIR / "metrics.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            u = r.get("updates", r.get("version", 0))
            s = r.get("samples_seen", 0)
            if u:
                ver_to_s[u] = s
            if s < 50_000_000:
                continue
            b5 = min(int((s - 50_000_000) // 5_000_000), 13)
            b10 = min(int((s - 50_000_000) // 10_000_000), 6)
            m_5m[b5].append(r)
            ek = r.get("entropy_by_kind")
            if isinstance(ek, dict):
                for k, v in ek.items():
                    if isinstance(v, (int, float)):
                        ent_kind_10m[b10][k].append(v)
            evk = r.get("explained_variance_by_kind")
            if isinstance(evk, dict):
                for k, v in evk.items():
                    if isinstance(v, (int, float)):
                        ev_kind_10m[b10][k].append(v)

    ep_5m: dict[int, list[dict]] = defaultdict(list)
    with (RUN_DIR / "episodes.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            e = json.loads(line)
            if e.get("ascension") != 10:
                continue
            v = e.get("version_last", 0)
            s = ver_to_s.get(v, ver_to_s.get(v - 1, ver_to_s.get(v + 1, 0)))
            if s < 50_000_000:
                continue
            b5 = min(int((s - 50_000_000) // 5_000_000), 13)
            ep_5m[b5].append(e)

    def mavg(rows: list[dict], key: str) -> float:
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return round(mean(vals), 6) if vals else 0.0

    bins_5m = []
    for b in range(14):
        rows = m_5m[b]
        eps = ep_5m[b]
        n_ep = len(eps)
        wins = sum(1 for e in eps if e.get("result") == "win")
        act2 = sum(1 for e in eps if e.get("act", 0) >= 1)
        act3 = sum(1 for e in eps if e.get("act", 0) >= 2)
        bins_5m.append({
            "label": f"{50 + b * 5}–{55 + b * 5}M",
            "mid_m": 52.5 + b * 5,
            "n_ep": n_ep,
            "win_rate": pct(wins, n_ep),
            "mean_floor": round(mean(e.get("floor", 0) for e in eps), 2) if eps else 0.0,
            "act2_pct": pct(act2, n_ep),
            "act3_pct": pct(act3, n_ep),
            "a3_conv": pct(wins, act3),
            "mean_dec": round(mean(e.get("decisions", 0) for e in eps), 1) if eps else 0.0,
            "dps": round(mavg(rows, "decisions_per_s"), 1),
            "lr": mavg(rows, "lr"),
            "kl": round(mavg(rows, "approx_kl"), 5),
            "entropy": round(mavg(rows, "entropy"), 3),
            "ev": round(mavg(rows, "explained_variance"), 3),
            "grad_norm": round(mavg(rows, "grad_norm"), 2),
            "staleness_mean": round(mavg(rows, "staleness_mean"), 2),
            "vtrace_clip_pct": round(mavg(rows, "vtrace_rho_clipped_frac") * 100.0, 2),
            "loss_pi": round(mavg(rows, "loss_pi"), 4),
            "loss_ent": round(mavg(rows, "loss_ent_bonus"), 5),
            "loss_uni": round(mavg(rows, "loss_uniform_ce"), 4),
            "loss_win": round(mavg(rows, "loss_win"), 4),
        })

    focus_kinds = ["COMBAT", "CARD_REWARD", "CARD_SELECT", "SHOP", "MAP", "REST", "EVENT"]
    by_kind_10m = []
    for b10 in range(7):
        row = {"label": f"{50 + b10 * 10}–{60 + b10 * 10}M", "ent": {}, "ev": {}}
        for k in focus_kinds:
            row["ent"][k] = round(mean(ent_kind_10m[b10][k]), 3) if ent_kind_10m[b10][k] else 0.0
            row["ev"][k] = round(mean(ev_kind_10m[b10][k]), 3) if ev_kind_10m[b10][k] else 0.0
        by_kind_10m.append(row)

    return {"bins_5m": bins_5m, "by_kind_10m": by_kind_10m, "focus_kinds": focus_kinds}


def svg_win_chart(evals: dict, order: list[str]) -> str:
    w, h = 820, 310
    pl, pr, pt, pb = 62, 24, 34, 52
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
    bar_w = 52
    for i, key in enumerate(order):
        e = evals[key]
        cx = pl + slot * (i + 0.5)
        top = y(e["win_rate"])
        lo = y(e["ci_lo"])
        hi = y(e["ci_hi"])
        color = COLORS[key]
        rows.append(f'<rect x="{cx - bar_w / 2:.1f}" y="{top:.1f}" width="{bar_w}" height="{pt + ih - top:.1f}" rx="4" fill="{color}" fill-opacity="0.86"/>')
        rows.append(f'<line x1="{cx:.1f}" y1="{lo:.1f}" x2="{cx:.1f}" y2="{hi:.1f}" stroke="#f8fafc" stroke-width="1.4"/>')
        rows.append(f'<line x1="{cx - 7:.1f}" y1="{lo:.1f}" x2="{cx + 7:.1f}" y2="{lo:.1f}" stroke="#f8fafc" stroke-width="1.4"/>')
        rows.append(f'<line x1="{cx - 7:.1f}" y1="{hi:.1f}" x2="{cx + 7:.1f}" y2="{hi:.1f}" stroke="#f8fafc" stroke-width="1.4"/>')
        rows.append(f'<text x="{cx:.1f}" y="{top - 8:.1f}" text-anchor="middle" fill="#f8fafc" font-size="12" font-weight="700">{e["win_rate"]:.2f}%</text>')
        rows.append(f'<text x="{cx:.1f}" y="{h - 28}" text-anchor="middle" fill="#e2e8f0" font-size="10.5">{html.escape(e["label"])}</text>')
        rows.append(f'<text x="{cx:.1f}" y="{h - 13}" text-anchor="middle" fill="#8b9bb4" font-size="10">{e["wins"]}/{e["n"]}</text>')
    return f'''<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="A10 胜率与 95% Wilson 区间">
  {''.join(grid)}
  {''.join(rows)}
  <line x1="{pl}" y1="{pt + ih}" x2="{w - pr}" y2="{pt + ih}" stroke="#475569" stroke-width="1"/>
  <text x="{pl}" y="18" fill="#cbd5e1" font-size="12" font-weight="600">A10 胜率与 95% Wilson 置信区间（同一组 1,000 个留出种子）</text>
</svg>'''


def svg_pair_chart(pairs: list[dict]) -> str:
    w, h = 820, 310
    pl, pr, pt = 175, 42, 54
    row_h = 46
    bar_w = w - pl - pr
    colors = {"both_win": "#34d399", "only_curr_win": "#38bdf8", "only_base_win": "#fb7185", "both_loss": "#475569"}
    parts = [
        f'<text x="18" y="22" fill="#cbd5e1" font-size="12" font-weight="600">同种子配对结果（每行 1,000 局）</text>',
        f'<text x="{pl}" y="40" fill="#8b9bb4" font-size="10">绿=双胜 · 蓝=仅后者胜 · 红=仅前者胜 · 灰=双败</text>',
    ]
    for i, p in enumerate(pairs):
        yy = pt + i * row_h
        parts.append(f'<text x="{pl - 8}" y="{yy + 16}" text-anchor="end" fill="#e2e8f0" font-size="10.5">{html.escape(p["short"])}</text>')
        x = pl
        for field in ("both_win", "only_curr_win", "only_base_win", "both_loss"):
            n = p[field]
            seg = bar_w * n / p["n"]
            if seg > 0:
                parts.append(f'<rect x="{x:.1f}" y="{yy}" width="{seg:.1f}" height="24" fill="{colors[field]}"><title>{field}: {n}</title></rect>')
                if seg >= 24:
                    parts.append(f'<text x="{x + seg / 2:.1f}" y="{yy + 16}" text-anchor="middle" fill="#08111f" font-size="9.5" font-weight="700">{n}</text>')
            x += seg
        parts.append(f'<text x="{w - pr + 6}" y="{yy + 16}" fill="#cbd5e1" font-size="10.5" font-weight="600">{p["net_wins"]:+d}</text>')
    parts.append(f'<text x="{w - pr + 6}" y="40" fill="#8b9bb4" font-size="9.5">净胜</text>')
    return f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="同种子配对结果">{"".join(parts)}</svg>'


def svg_training_curve(bins_5m: list[dict]) -> str:
    w, h = 820, 300
    pl, pr, pt, pb = 54, 54, 38, 44
    iw, ih = w - pl - pr, h - pt - pb
    x_pos = lambda i: pl + (i / (len(bins_5m) - 1)) * iw
    y_win = lambda v: pt + ih - ((v - 10.0) / 35.0) * ih  # 10% -> 45%
    y_fl = lambda v: pt + ih - ((v - 28.0) / 12.0) * ih   # 28 -> 40

    parts = [
        f'<text x="{pl}" y="20" fill="#cbd5e1" font-size="12" font-weight="600">50M → 120M 训练局内 A10 胜率（左轴，绿）与均层（右轴，蓝）</text>',
        f'<rect x="{x_pos(10):.1f}" y="{pt}" width="{x_pos(13) - x_pos(10):.1f}" height="{ih}" fill="#f59e0b" fill-opacity="0.08"/>',
        f'<text x="{(x_pos(10) + x_pos(13)) / 2:.1f}" y="{pt + 14}" text-anchor="middle" fill="#fbbf24" font-size="9.5">100M→120M 放缓区</text>',
    ]
    for g in (10, 15, 20, 25, 30, 35, 40, 45):
        yy = y_win(g)
        parts.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{w - pr}" y2="{yy:.1f}" stroke="#263042" stroke-width="1"/>')
        parts.append(f'<text x="{pl - 7}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#34d399" font-size="9.5">{g}%</text>')
    for g in (28, 31, 34, 37, 40):
        yy = y_fl(g)
        parts.append(f'<text x="{w - pr + 7}" y="{yy + 3.5:.1f}" text-anchor="start" fill="#38bdf8" font-size="9.5">{g}F</text>')

    pts_win = " ".join(f"{x_pos(i):.1f},{y_win(b['win_rate']):.1f}" for i, b in enumerate(bins_5m))
    pts_fl = " ".join(f"{x_pos(i):.1f},{y_fl(b['mean_floor']):.1f}" for i, b in enumerate(bins_5m))
    parts.append(f'<polyline fill="none" stroke="#34d399" stroke-width="2.4" points="{pts_win}"/>')
    parts.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.0" stroke-dasharray="5,3" points="{pts_fl}"/>')
    for i, b in enumerate(bins_5m):
        xx = x_pos(i)
        parts.append(f'<circle cx="{xx:.1f}" cy="{y_win(b["win_rate"]):.1f}" r="3.4" fill="#34d399"><title>{b["label"]}: win {b["win_rate"]:.2f}%</title></circle>')
        parts.append(f'<circle cx="{xx:.1f}" cy="{y_fl(b["mean_floor"]):.1f}" r="3.0" fill="#38bdf8"><title>{b["label"]}: floor {b["mean_floor"]:.2f}</title></circle>')
        if i % 2 == 0 or i == len(bins_5m) - 1:
            parts.append(f'<text x="{xx:.1f}" y="{h - 14}" text-anchor="middle" fill="#94a3b8" font-size="9.5">{int(50 + i * 5)}M</text>')
    return f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="50M至120M训练局内胜率与均层走势">{"".join(parts)}</svg>'


def svg_bottleneck_chart(bins_5m: list[dict]) -> str:
    w, h = 820, 300
    pl, pr, pt, pb = 54, 54, 38, 44
    iw, ih = w - pl - pr, h - pt - pb
    x_pos = lambda i: pl + (i / (len(bins_5m) - 1)) * iw
    y_vt = lambda v: pt + ih - (v / 18.0) * ih            # 0% -> 18%
    y_ent = lambda v: pt + ih - ((v - 0.62) / 0.16) * ih  # 0.62 -> 0.78

    parts = [
        f'<text x="{pl}" y="20" fill="#cbd5e1" font-size="12" font-weight="600">50M → 120M V-trace 截断率（左轴，红）与策略熵反弹（右轴，紫）</text>',
        f'<rect x="{x_pos(10):.1f}" y="{pt}" width="{x_pos(13) - x_pos(10):.1f}" height="{ih}" fill="#fb7185" fill-opacity="0.08"/>',
        f'<text x="{(x_pos(10) + x_pos(13)) / 2:.1f}" y="{pt + 14}" text-anchor="middle" fill="#fda4af" font-size="9.5">100M 后 V-trace 截断飙至 15%</text>',
    ]
    for g in (0, 3, 6, 9, 12, 15, 18):
        yy = y_vt(g)
        parts.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{w - pr}" y2="{yy:.1f}" stroke="#263042" stroke-width="1"/>')
        parts.append(f'<text x="{pl - 7}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#fb7185" font-size="9.5">{g}%</text>')
    for g in (0.62, 0.66, 0.70, 0.74, 0.78):
        yy = y_ent(g)
        parts.append(f'<text x="{w - pr + 7}" y="{yy + 3.5:.1f}" text-anchor="start" fill="#c084fc" font-size="9.5">{g:.2f}</text>')

    pts_vt = " ".join(f"{x_pos(i):.1f},{y_vt(b['vtrace_clip_pct']):.1f}" for i, b in enumerate(bins_5m))
    pts_ent = " ".join(f"{x_pos(i):.1f},{y_ent(b['entropy']):.1f}" for i, b in enumerate(bins_5m))
    parts.append(f'<polyline fill="none" stroke="#fb7185" stroke-width="2.4" points="{pts_vt}"/>')
    parts.append(f'<polyline fill="none" stroke="#c084fc" stroke-width="2.2" points="{pts_ent}"/>')
    for i, b in enumerate(bins_5m):
        xx = x_pos(i)
        parts.append(f'<circle cx="{xx:.1f}" cy="{y_vt(b["vtrace_clip_pct"]):.1f}" r="3.4" fill="#fb7185"><title>{b["label"]}: vt_clip {b["vtrace_clip_pct"]:.2f}%</title></circle>')
        parts.append(f'<circle cx="{xx:.1f}" cy="{y_ent(b["entropy"]):.1f}" r="3.2" fill="#c084fc"><title>{b["label"]}: ent {b["entropy"]:.3f}</title></circle>')
        if i % 2 == 0 or i == len(bins_5m) - 1:
            parts.append(f'<text x="{xx:.1f}" y="{h - 14}" text-anchor="middle" fill="#94a3b8" font-size="9.5">{int(50 + i * 5)}M</text>')
    return f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="V-trace截断率与策略熵反弹">{"".join(parts)}</svg>'


def build_html(evals: dict, pairs: list[dict], diag: dict, seed3: dict) -> str:
    e85, e100, e120_4, e120_5, e120_6 = (evals[k] for k in ("e85", "e100", "e120_4", "e120_5", "e120_6"))
    p_85_100 = next(p for p in pairs if p["base"] == TAGS["e85"] and p["curr"] == TAGS["e100"])
    p_100_120 = next(p for p in pairs if p["base"] == TAGS["e100"] and p["curr"] == TAGS["e120_4"])
    p_85_120 = next(p for p in pairs if p["base"] == TAGS["e85"] and p["curr"] == TAGS["e120_4"])
    p_4_5 = next(p for p in pairs if p["base"] == TAGS["e120_4"] and p["curr"] == TAGS["e120_5"])
    p_4_6 = next(p for p in pairs if p["base"] == TAGS["e120_4"] and p["curr"] == TAGS["e120_6"])

    def kpi(e: dict, accent: str, ref: dict) -> str:
        delta = e["win_rate"] - ref["win_rate"]
        delta_html = fmt_delta(delta) if e["key"] != ref["key"] else '<span class="muted">100M 基线</span>'
        return f'''<div class="kpi" style="border-color:{accent}55;background:linear-gradient(180deg,{accent}14 0%,var(--card) 100%)">
  <div class="label">{html.escape(e["label"])}</div>
  <div class="val">{e["win_rate"]:.2f}%</div>
  <div class="meta">{e["wins"]} / {e["n"]} 胜 · 95% CI [{e["ci_lo"]:.2f}%, {e["ci_hi"]:.2f}%]</div>
  <div class="meta">均层 {e["mean_floor"]:.2f} · 三幕转化 {e["a3_conv"]:.2f}% · 较 100M {delta_html}</div>
</div>'''

    def result_row(e: dict, strong: bool = False) -> str:
        name = f'<b>{html.escape(e["label"])}</b>' if strong else html.escape(e["label"])
        pol = e["policy"]
        loops = pol.get("core_repeats", 4)
        mp = pol.get("loop_step_map")
        map_txt = "原生 4 圈" if not mp else ("相位插值" if any(isinstance(x, float) for x in mp) else "[" + ",".join(str(x) for x in mp) + "]")
        return f'''<tr>
  <td>{name}</td><td class="num">{loops} / {map_txt}</td><td class="num">{e["wins"]} / {e["n"]}</td>
  <td class="num"><b>{e["win_rate"]:.2f}%</b></td><td class="num">[{e["ci_lo"]:.2f}%, {e["ci_hi"]:.2f}%]</td>
  <td class="num">{e["mean_floor"]:.2f}</td><td class="num">{e["act2"]}</td><td class="num">{e["act3"]}</td>
  <td class="num"><b>{e["a3_conv"]:.2f}%</b></td><td class="num">{e["mean_elites"]:.2f}</td>
  <td class="num">{e["mean_bosses"]:.2f}</td><td class="num">{e["mean_decisions"]:.1f}</td>
</tr>'''

    def pair_row(p: dict) -> str:
        pcls = "pos" if p["p"] < 0.05 else "neu"
        return f'''<tr>
  <td>{html.escape(p["short"])}</td>
  <td class="num">{p["both_win"]}</td><td class="num">{p["only_curr_win"]}</td>
  <td class="num">{p["only_base_win"]}</td><td class="num">{p["both_loss"]}</td>
  <td class="num">{p["total_flips"]}</td><td class="num">{fmt_int_delta(p["net_wins"])}</td>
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

    def act_room_row(e: dict) -> str:
        ar = e["act_room_deaths"]
        return f'''<tr>
  <td>{html.escape(e["label"])}</td>
  <td class="num">{ar["A1-Monster"]}</td><td class="num">{ar["A1-Elite"]}</td><td class="num"><b>{ar["A1-Boss"]}</b></td>
  <td class="num">{ar["A2-Monster"]}</td><td class="num">{ar["A2-Elite"]}</td><td class="num"><b>{ar["A2-Boss"]}</b></td>
  <td class="num">{ar["A3-Monster"]}</td><td class="num">{ar["A3-Elite"]}</td><td class="num"><b>{ar["A3-Boss"]}</b></td>
  <td class="num">{e["losses"]}</td>
</tr>'''

    def failure_cell(e: dict) -> str:
        room = " · ".join(f'{html.escape(k)} {v}' for k, v in e["room_deaths"].items())
        foes = " · ".join(f'{html.escape(k)} {v}' for k, v in e["foes_at_loss"])
        return f'<td>{e["losses"]}<br><span class="muted">{room}</span></td><td class="muted">{foes}</td>'

    def bin5_row(b: dict) -> str:
        hi_vt = ' style="color:var(--red);font-weight:700"' if b["vtrace_clip_pct"] >= 12.0 else ""
        hi_ent = ' style="color:var(--purple);font-weight:700"' if b["entropy"] >= 0.70 and b["mid_m"] >= 95 else ""
        return f'''<tr>
  <td>{b["label"]}</td><td class="num">{b["n_ep"]:,}</td><td class="num"><b>{b["win_rate"]:.2f}%</b></td>
  <td class="num">{b["mean_floor"]:.2f}</td><td class="num">{b["act3_pct"]:.1f}%</td>
  <td class="num">{b["a3_conv"]:.1f}%</td><td class="num">{b["mean_dec"]:.0f}</td>
  <td class="num">{b["lr"]:.2e}</td><td class="num">{b["staleness_mean"]:.2f}</td>
  <td class="num"{hi_vt}>{b["vtrace_clip_pct"]:.1f}%</td>
  <td class="num"{hi_ent}>{b["entropy"]:.3f}</td><td class="num">{b["ev"]:.3f}</td>
  <td class="num">{b["grad_norm"]:.2f}</td>
</tr>'''

    def kind_rows(metric_key: str) -> str:
        out = []
        for row in diag["by_kind_10m"]:
            cells = "".join(f'<td class="num">{row[metric_key][k]:.3f}</td>' for k in diag["focus_kinds"])
            out.append(f'<tr><td>{row["label"]}</td>{cells}</tr>')
        return "".join(out)

    chart_order = ["e85", "e100", "e120_4", "e120_5", "e120_6"]
    kind_headers = "".join(f'<th class="num">{k}</th>' for k in diag["focus_kinds"])

    return f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>蕾忍 · 120M 检查点 A10 评测与 80M→120M 增速放缓诊断报告</title>
<style>
:root {{
  --bg: #0b1120; --card: #111a2e; --card2: #16223a; --border: #22304d;
  --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; --green: #34d399;
  --amber: #f59e0b; --pink: #f472b6; --purple: #c084fc; --red: #fb7185;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); line-height: 1.55; }}
.wrap {{ max-width: 1440px; margin: 0 auto; padding: 28px 20px 64px; }}
header {{ background: linear-gradient(135deg, #102a43 0%, #0f172a 55%, #2b1433 100%); border: 1px solid var(--border); border-radius: 16px; padding: 26px 30px; margin-bottom: 22px; }}
h1 {{ margin: 0 0 8px; font-size: 26px; letter-spacing: 0.2px; }}
h2 {{ margin: 0 0 14px; font-size: 18px; border-left: 4px solid var(--accent); padding-left: 10px; }}
h3 {{ margin: 18px 0 10px; font-size: 15px; color: #cbd5e1; }}
.sub {{ color: var(--muted); font-size: 14px; margin: 0; }}
.badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; background: rgba(56,189,248,0.14); color: var(--accent); border: 1px solid rgba(56,189,248,0.3); margin-right: 8px; }}
.badge.green {{ background: rgba(52,211,153,0.14); color: var(--green); border-color: rgba(52,211,153,0.3); }}
.badge.amber {{ background: rgba(245,158,11,0.14); color: var(--amber); border-color: rgba(245,158,11,0.3); }}
.badge.purple {{ background: rgba(192,132,252,0.14); color: var(--purple); border-color: rgba(192,132,252,0.3); }}
.badge.red {{ background: rgba(251,113,133,0.14); color: var(--red); border-color: rgba(251,113,133,0.3); }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; margin-bottom: 22px; }}
.kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px; }}
.kpi .label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }}
.kpi .val {{ font-size: 28px; font-weight: 700; margin: 6px 0 4px; color: #f8fafc; }}
.kpi .meta {{ font-size: 12px; color: var(--muted); }}
.section {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 22px 24px; margin-bottom: 20px; }}
.grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 18px; }}
.chart-svg {{ width: 100%; height: auto; background: #0d1526; border-radius: 10px; border: 1px solid var(--border); }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th, td {{ padding: 8px 9px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }}
th {{ color: #94a3b8; font-weight: 600; background: #0e1729; }}
td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
.muted {{ color: var(--muted); font-size: 12px; }}
.delta.pos {{ color: var(--green); font-weight: 600; }}
.delta.neg {{ color: var(--red); font-weight: 600; }}
.delta.neu {{ color: var(--muted); }}
.callout {{ background: #132238; border-left: 4px solid var(--green); border-radius: 8px; padding: 12px 16px; margin: 12px 0; font-size: 13.5px; }}
.callout.amber {{ border-left-color: var(--amber); background: #241d10; }}
.callout.red {{ border-left-color: var(--red); background: #29131e; }}
.callout.purple {{ border-left-color: var(--purple); background: #1f1630; }}
.diag-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; margin-top: 14px; }}
.diag-card {{ background: var(--card2); border: 1px solid var(--border); border-radius: 12px; padding: 15px 17px; }}
.diag-card h4 {{ margin: 0 0 6px; font-size: 14.5px; color: #f8fafc; }}
.diag-card p {{ margin: 0; font-size: 13px; color: #cbd5e1; }}
code {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; color: #cbd5e1; background: #0d1526; padding: 1px 5px; border-radius: 4px; }}
a {{ color: var(--accent); text-decoration: none; }}
a:hover {{ text-decoration: underline; }}
footer {{ color: var(--muted); font-size: 12px; margin-top: 18px; }}
@media (max-width: 600px) {{ .wrap {{ padding: 14px 10px 40px; }} header, .section {{ padding: 18px 16px; }} h1 {{ font-size: 21px; }} table {{ font-size: 11.5px; }} th, td {{ padding: 5px; }} }}
</style>
</head>
<body>
<div class="wrap">
<header>
  <div style="margin-bottom:8px;">
    <span class="badge green">120M 最终检查点</span>
    <span class="badge">A10 · 1,000 同种子</span>
    <span class="badge amber">4/5/6 圈混圈微调</span>
    <span class="badge red">80M→120M 放缓归因</span>
    <span class="badge purple">EMA · greedy</span>
  </div>
  <h1>蕾忍 · 120M 检查点 A10 评测与最近 40M 胜率增速放缓诊断报告</h1>
  <p class="sub">检查点：<code>lex-a0-rdt8m-20m-fix-20261222/ckpt/latest.pt</code>（u=15400，120,032,757 样本；115M 备份 <code>backup-115m.pt</code>） · 模型 <code>lex-rdt-8m</code>（7.91M 参数） · EMA 贪心 · 同一组 1,000 个留出种子</p>
</header>

<div class="kpi-grid">
  {kpi(e85, COLORS["e85"], e100)}
  {kpi(e100, COLORS["e100"], e100)}
  {kpi(e120_4, COLORS["e120_4"], e100)}
  {kpi(e120_5, COLORS["e120_5"], e100)}
  {kpi(e120_6, COLORS["e120_6"], e100)}
</div>

<div class="section">
  <h2>结论先行</h2>
  <div class="callout">
    <b>120M 4 圈创 A10 新高（56.20%），但单位样本增速腰斩：</b>较 85M 净胜 <b>{p_85_120["net_wins"]:+d}</b> 局（+7.90pp，z={p_85_120["mcnemar_z"]:+.2f}，p={p_85_120["p"]:.4f}）；但后段 100M→120M（+20M）仅净胜 <b>{p_100_120["net_wins"]:+d}</b> 局（+2.70pp，折合 <b>+1.35pp/10M</b>，z={p_100_120["mcnemar_z"]:+.2f}），远低于 85M→100M（+15M 净胜 +52 局，<b>+3.47pp/10M</b>）。
  </div>
  <div class="callout purple">
    <b>4/5/6 圈混圈微调未带来推理白嫖：</b>120M 5 圈相位（55.60%，较 4 圈 {p_4_5["net_wins"]:+d}，z={p_4_5["mcnemar_z"]:+.2f}）与 6 圈相位（55.50%，较 4 圈 {p_4_6["net_wins"]:+d}，z={p_4_6["mcnemar_z"]:+.2f}）均略低于 4 圈且推理耗时增加 10%–21%。这直接说明<b>当前瓶颈不在循环深度/单步算力，而在 PPO 优化动态与宏观信用分配</b>。
  </div>
  <div class="callout red">
    <b>80M→120M 放缓的五大硬证据：</b>① 100M 后 <code>staleness_mean</code> 升至 4.00、<b>V-trace 截断率飙升近 4 倍（4.0% → 15.4%）</b>；② 固定熵奖与均匀探索底噪未衰减，<b>策略熵在 75M 触底（0.657）后连涨 45M 至 0.722</b>，训练/贪心胜率鸿沟达 17.6pp；③ <b>宏观 Critic 解释方差卡死在 ~0.40</b>（COMBAT 已达 0.860），无法准确归因抓牌/路线/商店；④ <b>一二幕 Boss 死亡反弹 +35 局</b>（A1-Boss 71→93、A2-Boss 38→51），抵消了三幕 Boss 大减 36 局的红利；⑤ <code>lr</code> 锁死在 1.5e-5 且 <code>grad_norm≈2.4–2.6</code>，导致 100M→120M <b>357/1000 局翻转</b>（赢 192 丢 165），而 3 个检查点合并已攻克 <b>{seed3["ever_won"]}/1000</b> 个种子。
  </div>
</div>

<div class="section">
  <h2>1. 留出 1,000 种子 A10 结果总表</h2>
  <table>
    <thead><tr>
      <th>方案</th><th class="num">圈数 / 映射</th><th class="num">胜场</th><th class="num">胜率</th>
      <th class="num">95% CI</th><th class="num">均层</th><th class="num">二幕</th>
      <th class="num">三幕</th><th class="num">三幕转化</th><th class="num">均精英</th>
      <th class="num">均 Boss</th><th class="num">决策/局</th>
    </tr></thead>
    <tbody>
      {result_row(e85, False)}
      {result_row(e100, False)}
      {result_row(e120_4, True)}
      {result_row(e120_5, False)}
      {result_row(e120_6, False)}
    </tbody>
  </table>
  <p class="muted">所有 5 组均为同一 1,000 个固定 A10 留出种子、EMA 权重、贪心解码、5,000 决策上限、0 失败局。三幕转化 = 胜场 / 三幕到达。</p>
</div>

<div class="section">
  <h2>2. 胜率对比与同种子配对 McNemar 检验</h2>
  <div class="grid-2">
    <div>{svg_win_chart(evals, chart_order)}</div>
    <div>{svg_pair_chart(pairs)}</div>
  </div>
  <table style="margin-top:16px;">
    <thead><tr>
      <th>对比</th><th class="num">双胜</th><th class="num">仅后者胜</th><th class="num">仅前者胜</th>
      <th class="num">双败</th><th class="num">总翻转</th><th class="num">净胜</th>
      <th class="num">McNemar z</th><th class="num">p</th><th class="num">均层差</th><th class="num">层 + / - / =</th>
    </tr></thead>
    <tbody>
      {''.join(pair_row(p) for p in pairs)}
    </tbody>
  </table>
  <p class="muted">三检查点（85M / 100M / 120M-4圈）种子稳定性：<b>三者全胜 {seed3["always_won"]}</b> · <b>至少一版胜 {seed3["ever_won"]}</b> · <b>三者全败 {seed3["never_won"]}</b>。8M 模型能力天花板远高于当前 56.2%，大量种子是在版本间反复“学新忘旧”。</p>
</div>

<div class="section">
  <h2>3. 败因拆解：Act × Room 矩阵与第一幕分层</h2>
  <h3>3.1 幕 × 房间败因矩阵（最关键的负抵消来源）</h3>
  <table>
    <thead><tr>
      <th>方案</th>
      <th class="num">A1 小怪</th><th class="num">A1 精英</th><th class="num">A1 Boss</th>
      <th class="num">A2 小怪</th><th class="num">A2 精英</th><th class="num">A2 Boss</th>
      <th class="num">A3 小怪</th><th class="num">A3 精英</th><th class="num">A3 Boss</th>
      <th class="num">总败局</th>
    </tr></thead>
    <tbody>
      {''.join(act_room_row(e) for e in (e85, e100, e120_4, e120_5, e120_6))}
    </tbody>
  </table>
  <div class="callout amber">
    <b>结构性撕裂：</b>100M → 120M-4圈中，<b>A3 Boss 死亡暴跌 36 局（183 → 147）</b>、A1/A2 精英合计少死 23 局（121 → 98），说明后期卡组展开与精英处理明显变强；但 <b>A1 Boss 死亡暴涨 +22 局（71 → 93）、A2 Boss 暴涨 +13 局（38 → 51）</b>，硬生生吃掉了 35 局净胜，把均层从 41.50 拉回 41.19。这典型对应 <code>shaping_end_scale=0.15</code> 后期过度偏向终局胜率、早期过渡抓牌与血量保守度不足。
  </div>

  <h3>3.2 第一幕地图分层与主要致死敌人</h3>
  <div class="grid-2">
    <div>
      <table>
        <thead><tr><th>方案</th><th>第一幕</th><th class="num">局数</th><th class="num">胜场</th><th class="num">胜率</th><th class="num">均层</th></tr></thead>
        <tbody>{''.join(strata_rows(e) for e in (e85, e100, e120_4, e120_5, e120_6))}</tbody>
      </table>
    </div>
    <div>
      <table>
        <thead><tr><th>方案</th><th>败局与房间</th><th>败因敌人 Top 5</th></tr></thead>
        <tbody>{''.join(f'<tr><td>{html.escape(e["label"])}</td>{failure_cell(e)}</tr>' for e in (e85, e100, e120_4, e120_5, e120_6))}</tbody>
      </table>
    </div>
  </div>
</div>

<div class="section">
  <h2>4. 最近 40M（80M → 120M）胜率增速放缓深度归因</h2>
  <div class="grid-2">
    <div>{svg_training_curve(diag["bins_5m"])}</div>
    <div>{svg_bottleneck_chart(diag["bins_5m"])}</div>
  </div>

  <h3>4.1 50M → 120M 训练过程 5M 分箱指标全表</h3>
  <table>
    <thead><tr>
      <th>区间</th><th class="num">A10 局数</th><th class="num">局内胜率</th><th class="num">均层</th>
      <th class="num">进三幕</th><th class="num">三幕转化</th><th class="num">决策/局</th>
      <th class="num">LR</th><th class="num">Staleness</th><th class="num">V-trace 截断</th>
      <th class="num">Entropy</th><th class="num">EV</th><th class="num">GradNorm</th>
    </tr></thead>
    <tbody>
      {''.join(bin5_row(b) for b in diag["bins_5m"])}
    </tbody>
  </table>

  <h3>4.2 分决策类型熵反弹（Entropy）与 Critic 解释方差（EV）</h3>
  <div class="grid-2">
    <div>
      <table>
        <thead><tr><th>区间 (Entropy)</th>{kind_headers}</tr></thead>
        <tbody>{kind_rows("ent")}</tbody>
      </table>
      <p class="muted">70–80M 为熵最低点；随后 COMBAT 从 0.761 反弹至 0.830，CARD_REWARD 从 0.396 反弹至 0.445，REST 从 0.236 涨至 0.276。</p>
    </div>
    <div>
      <table>
        <thead><tr><th>区间 (EV)</th>{kind_headers}</tr></thead>
        <tbody>{kind_rows("ev")}</tbody>
      </table>
      <p class="muted">COMBAT EV 已高达 0.860（战术出牌估值很准），但所有宏观界面（CARD_REWARD / MAP / REST / SHOP / EVENT）全部卡死在 0.40–0.42。</p>
    </div>
  </div>

  <h3>4.3 五大核心根因与可执行改进建议</h3>
  <div class="diag-grid">
    <div class="diag-card">
      <h4>1. Off-policy 滞后与 V-trace 截断激增（4.0% → 15.4%）</h4>
      <p>单局决策数从 336 升至 423，100M 后 <code>staleness_mean</code> 从 2.7 飙升至 4.00（max 7.1），大量样本撞上 <code>vtrace_min_staleness=5</code> 与 <code>rho_bar=1.0</code> 截断上限，直接削弱高优势关键步的梯度信号。<b>建议：</b>收紧 <code>backlog_high_iterations</code>（1.25→1.05）或降 <code>max_staleness</code>（8→6），必要时提高 <code>vtrace_rho_bar</code> 至 1.2。</p>
    </div>
    <div class="diag-card">
      <h4>2. 探索/熵正则未衰减导致策略熵倒挂</h4>
      <p><code>ent_coef=0.005</code>、<code>ent_coef_by_kind</code>（0.015–0.03）、<code>exploration_by_kind</code> 与 <code>uniform_kl</code> 长期锁死，<code>loss_ent_bonus (0.00469) + loss_uni (0.0022)</code> 已达 <code>loss_pi (0.0014)</code> 的 <b>5 倍</b>！训练局内胜率仅 38.6%（较贪心低 17.6pp）。<b>建议：</b>后段将 <code>ent_coef</code> 降至 0.0015–0.002、<code>ent_coef_by_kind</code> 与 <code>exploration_by_kind</code> 减半，缩小采样与贪心分布差。</p>
    </div>
    <div class="diag-card">
      <h4>3. 宏观 Critic 瓶颈（EV ≈ 0.40 停滞）</h4>
      <p><code>COMBAT EV = 0.860</code> 但抓牌/路线/商店/火堆 EV 仅 0.40–0.42，且 <code>loss_win</code> 停在 0.561 不动。<code>epochs=1</code> + <code>vf_coef=0.5</code> + 高噪声探索轨迹让 Critic 无法看清前期构筑对 Boss 战的远期因果。<b>建议：</b>将 <code>vf_coef</code> 提至 0.75–1.0（或接入 <code>experiment_ppg.py</code> 的周期性辅助 Critic 精调阶段），配合降探索噪声提升宏观信用分配。</p>
    </div>
    <div class="diag-card">
      <h4>4. 一二幕 Boss 死亡反弹（+35 局）</h4>
      <p><code>shaping_end_scale=0.15</code> 让策略过度追逐三幕胜率，牺牲了前两幕 Boss 的即战力与血量容错。<b>建议：</b>适度提高 Boss 奖励或保留 <code>shaping_end_scale=0.25–0.30</code>（或小幅提升 <code>hp_coef</code> 至 0.002），先守住二幕/三幕到达率（拉回 85%+ / 74%+），再叠加现有 77.3% 三幕转化率即可直冲 60%+。</p>
    </div>
    <div class="diag-card">
      <h4>5. LR 锁底 1.5e-5 与高梯度噪声引发版本遗忘</h4>
      <p>近 60M 样本 <code>lr</code> 一直卡在 <code>min_lr_frac=0.3</code>（1.5e-5），<code>grad_norm</code> 长期 2.4–2.6 持续撞 <code>grad_clip=1.0</code>，100M→120M 翻转 357 局。<b>建议：</b>后段退火 <code>min_lr_frac</code> 至 0.1（5e-6）并适度增大有效 batch（如 <code>iteration_samples=12288</code> 或 <code>ema_decay=0.999</code>），把“学新忘旧”的抖动压下来。</p>
    </div>
  </div>
</div>

<div class="section">
  <h2>5. 方法、数据与原始文件</h2>
  <table>
    <tr><th style="width:160px;">检查点</th><td><code>src/SpireNet/runs/lex-a0-rdt8m-20m-fix-20261222/ckpt/latest.pt</code>（u=15400，120,032,757 样本；115M 备份 <code>ckpt/backup-115m.pt</code>）</td></tr>
    <tr><th>训练阶段</th><td>A0(0–30M) → A3(30–33M) → A5(33–36.7M) → A8(36.7–50M) → A10 4圈(50–115M) → A10 4/5/6圈混圈微调(115–120M，4:20% / 5:40% / 6:40%，Actor 5圈)</td></tr>
    <tr><th>评测口径</th><td>EMA 权重、贪心解码、<code>cycle_ban=true</code>、同一组 1,000 个 A10 留出种子、5,000 决策上限；100M/120M 未重测 A0/A8；120M 无 trace 文件，因此不虚构卡组/遗物统计</td></tr>
  </table>
  <h3>原始文件</h3>
  <ul>
    <li><a href="../a0-5m/heldout-a10/rdt8m-85m-a10-ema-greedy.json">85M · 4 圈 JSON</a></li>
    <li><a href="../a0-5m/heldout-a10/rdt8m-100m-a10-ema-greedy.json">100M · 4 圈 JSON</a></li>
    <li><a href="../a0-5m/heldout-a10/rdt8m-120m-a10-ema-loop4.json">120M · 4 圈 JSON</a></li>
    <li><a href="../a0-5m/heldout-a10/rdt8m-120m-a10-ema-loop5.json">120M · 5 圈相位 JSON</a></li>
    <li><a href="../a0-5m/heldout-a10/rdt8m-120m-a10-ema-loop6.json">120M · 6 圈相位 JSON</a></li>
    <li><a href="../100m/summary-100m.html">100M 汇总报告</a> · <a href="../85m/summary-85m.html">85M 汇总报告</a></li>
  </ul>
  <p class="muted">本页由 <code>tools/build_summary_120m.py</code> 从上述评测 JSON 与训练日志实时生成，未修改任何既有评测标签。生成时间：{datetime.now().strftime("%Y-%m-%d %H:%M")}。</p>
</div>

<footer>
  蕾忍 · LexNinja2 · 120M 检查点 A10 评测与 40M 增速放缓诊断 · 数据位于 <code>evaluation/a0-5m/heldout-a10/</code> 与 <code>src/SpireNet/runs/lex-a0-rdt8m-20m-fix-20261222/</code>
</footer>
</div>
</body>
</html>
'''


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    evals = {key: load_eval(key) for key in TAGS}
    pair_defs = [
        ("e85", "e100", "85M 4圈 → 100M 4圈"),
        ("e100", "e120_4", "100M 4圈 → 120M 4圈"),
        ("e85", "e120_4", "85M 4圈 → 120M 4圈"),
        ("e120_4", "e120_5", "120M 4圈 → 5圈相位"),
        ("e120_4", "e120_6", "120M 4圈 → 6圈相位"),
    ]
    pairs = [paired(evals[a], evals[b], short) for a, b, short in pair_defs]

    seeds = sorted(evals["e120_4"]["ep_map"].keys())
    c3 = Counter(
        (
            int(evals["e85"]["ep_map"][s]["result"] == "win"),
            int(evals["e100"]["ep_map"][s]["result"] == "win"),
            int(evals["e120_4"]["ep_map"][s]["result"] == "win"),
        )
        for s in seeds
    )
    seed3 = {
        "always_won": c3[(1, 1, 1)],
        "never_won": c3[(0, 0, 0)],
        "ever_won": sum(v for k, v in c3.items() if any(k)),
        "pattern_counts": {"".join(str(x) for x in k): v for k, v in sorted(c3.items())},
    }

    diag = load_training_diagnostics()
    html_str = build_html(evals, pairs, diag, seed3)

    compact = {
        "meta": {
            "checkpoint": "src/SpireNet/runs/lex-a0-rdt8m-20m-fix-20261222/ckpt/latest.pt",
            "version": 15400,
            "samples": 120032757,
            "ascension": 10,
            "seed_count": 1000,
            "generated": datetime.now().isoformat(timespec="seconds"),
            "note": "120M runs have episode JSON without trace; A0/A8 not re-evaluated at 100M/120M.",
        },
        "evals": {k: {kk: vv for kk, vv in v.items() if kk != "ep_map"} for k, v in evals.items()},
        "pairs": pairs,
        "seed3": seed3,
        "diagnostics": diag,
    }
    OUT_HTML.write_text(html_str, encoding="utf-8")
    OUT_JSON.write_text(json.dumps(compact, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {OUT_HTML} ({len(html_str):,} chars)")
    print(f"WROTE {OUT_JSON}")
    for key in TAGS:
        e = evals[key]
        print(f"  {e['label']}: {e['wins']}/{e['n']} ({e['win_rate']:.2f}%, [{e['ci_lo']:.2f}, {e['ci_hi']:.2f}]), fl={e['mean_floor']:.2f}, a3->w={e['a3_conv']:.2f}%")
    for p in pairs:
        print(f"  {p['short']}: net {p['net_wins']:+d}, flips={p['total_flips']}, z={p['mcnemar_z']:+.2f}, p={p['p']:.4f}, fl={p['floor_diff_mean']:+.2f}")


if __name__ == "__main__":
    main()
