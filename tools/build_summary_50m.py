"""Generate comprehensive 5M -> 50M (A0 + A8 same-seed) LexNinja evaluation & summary HTML report
with A3 -> A5 -> A8 ascension progression, paired McNemar comparison, A0 vs A8 behavioral habits,
cards, relics, shop, and events/ancients interactive tables."""
from __future__ import annotations

import html
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import build_summary_30m as b30

ROOT = b30.ROOT
RUN5 = b30.RUN5
RUN15 = b30.RUN15
RUN20 = b30.RUN20
EVAL_A0_DIR = ROOT / "evaluation/a0-5m/heldout-a0"
EVAL_A8_DIR = ROOT / "evaluation/a0-5m/heldout-a8"
OUT_DIR = ROOT / "evaluation/50m"
OUT_HTML = OUT_DIR / "summary-50m.html"
OUT_JSON = OUT_DIR / "summary-50m-data.json"


def deep_trace_stats_dir(eval_dir: Path, tag: str, include_rich: bool = False) -> dict:
    orig = b30.EVAL_DIR
    try:
        b30.EVAL_DIR = eval_dir
        return b30.deep_trace_stats(tag, include_rich=include_rich)
    finally:
        b30.EVAL_DIR = orig


def load_training_curve_50m() -> dict:
    """Build 0 -> 50M training curve binned by 500K samples, plus A3/A5/A8 per-ascension stats."""
    m_bins = defaultdict(lambda: {"sps": [], "kl": [], "ent": [], "ev": [], "lr": [], "stale": []})
    for rdir in (RUN5, RUN15, RUN20):
        mp = rdir / "metrics.jsonl"
        if not mp.exists():
            continue
        with mp.open(encoding="utf-8") as f:
            for line in f:
                if '"kind": "learner"' not in line:
                    continue
                d = json.loads(line)
                s = d.get("samples_seen", 0)
                b = min(50.0, round(s / 500_000) * 0.5)
                if b <= 0:
                    b = 0.5
                mb = m_bins[b]
                mb["sps"].append(d.get("samples_per_s", 0.0))
                mb["kl"].append(d.get("approx_kl", 0.0))
                mb["ent"].append(d.get("entropy", 0.0))
                mb["ev"].append(d.get("explained_variance", 0.0))
                mb["lr"].append(d.get("lr", 0.0))
                mb["stale"].append(d.get("staleness_mean", 0.0))

    ep_points = []
    for rdir, s_lo, s_hi, n_bins in ((RUN5, 0.0, 5.0, 10), (RUN15, 5.0, 15.0, 20), (RUN20, 15.0, 50.0, 70)):
        ep_p = rdir / "episodes.jsonl"
        if not ep_p.exists():
            continue
        eps = []
        with ep_p.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    e = json.loads(line)
                    if e.get("result") in ("win", "loss", "turn_cap", "aborted"):
                        eps.append(e)
        step = max(1, len(eps) // n_bins)
        for i in range(n_bins):
            chunk = eps[i * step : (i + 1) * step if i < n_bins - 1 else len(eps)]
            if not chunk:
                continue
            x = s_lo + (s_hi - s_lo) * (i + 0.5) / n_bins
            wins = sum(1 for e in chunk if e.get("result") == "win")
            fl = mean(e.get("floor", 0) for e in chunk)
            ep_points.append({
                "m": round(x, 2),
                "n": len(chunk),
                "win_rate": round(100.0 * wins / len(chunk), 2),
                "mean_floor": round(fl, 2),
            })

    metric_points = []
    for b in sorted(m_bins):
        mb = m_bins[b]
        metric_points.append({
            "m": b,
            "kl": round(mean(mb["kl"]), 5),
            "ent": round(mean(mb["ent"]), 3),
            "ev": round(mean(mb["ev"]), 3),
            "lr": mb["lr"][-1],
            "stale": round(mean(mb["stale"]), 2),
            "learner_sps": round(mean(mb["sps"]), 0),
        })

    asc_summary = []
    ep_p20 = RUN20 / "episodes.jsonl"
    by_asc = defaultdict(list)
    with ep_p20.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            e = json.loads(line)
            if e.get("result") in ("win", "loss"):
                a = e.get("ascension", 0)
                if a in (3, 5, 8, 10):
                    by_asc[a].append(e)
    for a in sorted(by_asc):
        rows = by_asc[a]
        tail = rows[-2000:]
        asc_summary.append({
            "ascension": a,
            "total_games": len(rows),
            "all_win_rate": round(100.0 * sum(1 for e in rows if e["result"] == "win") / len(rows), 2),
            "all_mean_floor": round(mean(e.get("floor", 0) for e in rows), 2),
            "tail_n": len(tail),
            "tail_win_rate": round(100.0 * sum(1 for e in tail if e["result"] == "win") / len(tail), 2),
            "tail_mean_floor": round(mean(e.get("floor", 0) for e in tail), 2),
        })

    return {"episodes": ep_points, "metrics": metric_points, "ascensions": asc_summary}


def svg_line_chart_50m(
    points: list[dict],
    x_key: str,
    y_key: str,
    y_label: str,
    color: str,
    y_max: float | None = None,
    y_min: float = 0.0,
    vlines: list[tuple[float, str, str]] | None = None,
) -> str:
    w, h = 560, 220
    pl, pr, pt, pb = 50, 18, 18, 32
    iw, ih = w - pl - pr, h - pt - pb
    xs = [p[x_key] for p in points]
    ys = [p[y_key] for p in points]
    xmin, xmax = 0.0, max(50.0, max(xs) if xs else 50.0)
    ymax = y_max if y_max is not None else max(ys) * 1.15 if ys else 1.0
    if ymax <= y_min:
        ymax = y_min + 1.0

    def sx(x):
        return pl + (x - xmin) / (xmax - xmin) * iw

    def sy(y):
        return pt + ih - (y - y_min) / (ymax - y_min) * ih

    grid = []
    for i in range(5):
        yv = y_min + (ymax - y_min) * i / 4.0
        yy = sy(yv)
        grid.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{w-pr}" y2="{yy:.1f}" stroke="#263042" stroke-width="1"/>')
        y_txt = f"{yv:.4f}" if ymax < 0.05 else (f"{yv:.2f}" if ymax < 2.0 else f"{yv:.1f}")
        grid.append(f'<text x="{pl-6}" y="{yy+4:.1f}" text-anchor="end" fill="#8b9bb4" font-size="10">{y_txt}</text>')
    for xv in (0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50):
        xx = sx(xv)
        grid.append(f'<text x="{xx:.1f}" y="{h-10}" text-anchor="middle" fill="#8b9bb4" font-size="10">{xv:g}M</text>')

    vline_svg = []
    if vlines:
        for idx, (vx_val, v_label, v_col) in enumerate(vlines):
            vx = sx(vx_val)
            ly = pt + 11 + (idx % 3) * 12
            vline_svg.append(
                f'<line x1="{vx:.1f}" y1="{pt}" x2="{vx:.1f}" y2="{h-pb}" stroke="{v_col}" stroke-dasharray="4 3" stroke-width="1.15"/>'
                f'<text x="{vx+3:.1f}" y="{ly}" fill="{v_col}" font-size="9.5">{html.escape(v_label)}</text>'
            )

    poly_pts = " ".join(f"{sx(p[x_key]):.1f},{sy(p[y_key]):.1f}" for p in points)
    area_pts = (
        f"{sx(points[0][x_key]):.1f},{sy(y_min):.1f} "
        + poly_pts
        + f" {sx(points[-1][x_key]):.1f},{sy(y_min):.1f}"
        if points
        else ""
    )
    dots = "".join(
        f'<circle cx="{sx(p[x_key]):.1f}" cy="{sy(p[y_key]):.1f}" r="2.0" fill="{color}"><title>{p[x_key]}M: {p[y_key]}</title></circle>'
        for p in points
    )

    return f'''<svg viewBox="0 0 {w} {h}" class="chart-svg">
      {"".join(grid)}
      {"".join(vline_svg)}
      <polygon points="{area_pts}" fill="{color}" fill-opacity="0.12"/>
      <polyline fill="none" stroke="{color}" stroke-width="2.2" points="{poly_pts}"/>
      {dots}
      <text x="{pl}" y="12" fill="#cbd5e1" font-size="11" font-weight="600">{html.escape(y_label)}</text>
    </svg>'''


def merge_cards(curr_cards: list[dict], base_cards: list[dict]) -> list[dict]:
    base_map = {c["id"]: c for c in base_cards}
    out = []
    for c in curr_cards:
        b = base_map.get(c["id"], {})
        pr_b = b.get("pick_rate", 0.0)
        wr_b = b.get("win_rate_picked", 0.0)
        out.append({
            "id": c["id"],
            "name": c["name"],
            "offered": c["offered"],
            "picked": c["picked"],
            "pick_rate": c["pick_rate"],
            "base_pick_rate": pr_b,
            "pick_delta": round(c["pick_rate"] - pr_b, 2),
            "ep_picked": c["ep_picked"],
            "win_rate": c["win_rate_picked"],
            "base_win_rate": wr_b,
            "win_delta": round(c["win_rate_picked"] - wr_b, 2),
            "avg_floor": c["avg_floor_picked"],
            "plays": c["plays"],
            "play_rate": c["play_when_playable"],
        })
    return out


def build_html_50m(data: dict) -> str:
    ev = data["evals"]
    e5 = ev["rdt8m-5m-ema-greedy"]
    e15 = ev["rdt8m-15m-ema-greedy"]
    e20 = ev["rdt8m-20m-ema-greedy"]
    e30 = ev["rdt8m-30m-ema-greedy"]
    e40 = ev["rdt8m-40m-ema-greedy"]
    e50 = ev["rdt8m-50m-ema-greedy"]
    o40 = ev["rdt8m-40m-online-greedy"]
    o50 = ev["rdt8m-50m-online-greedy"]
    a8e = ev["rdt8m-50m-a8-ema-greedy"]
    a8o = ev["rdt8m-50m-a8-online-greedy"]

    pe_40_50 = data["paired_ema_40_50"]
    po_40_50 = data["paired_online_40_50"]
    pe_a0_a8 = data["paired_ema_a0_a8"]
    po_a0_a8 = data["paired_online_a0_a8"]
    curve = data["training_curve"]

    rich_a0 = e50["rich"]
    rich_a8 = a8e["rich"]

    cards_a0 = merge_cards(e50["cards"], e40["cards"])
    cards_a8 = merge_cards(a8e["cards"], e50["cards"])

    freq_a0 = [c for c in cards_a0 if c["offered"] >= 50]
    top_pick_a0 = sorted(freq_a0, key=lambda c: -c["pick_rate"])[:12]
    top_wr_a0 = sorted([c for c in cards_a0 if c["ep_picked"] >= 40], key=lambda c: -c["win_rate"])[:12]
    shift_up_40_50 = sorted(freq_a0, key=lambda c: -c["pick_delta"])[:8]
    shift_dn_40_50 = sorted(freq_a0, key=lambda c: c["pick_delta"])[:8]

    freq_a8 = [c for c in cards_a8 if c["offered"] >= 50]
    top_pick_a8 = sorted(freq_a8, key=lambda c: -c["pick_rate"])[:12]
    top_wr_a8 = sorted([c for c in cards_a8 if c["ep_picked"] >= 40], key=lambda c: -c["win_rate"])[:12]
    a8_vs_a0_up = sorted(freq_a8, key=lambda c: -c["pick_delta"])[:8]
    a8_vs_a0_dn = sorted(freq_a8, key=lambda c: c["pick_delta"])[:8]

    vlines = [
        (15.0, "15M 调参", "#34d399"),
        (30.0, "30M A3", "#f59e0b"),
        (33.0, "33M A5", "#fb7185"),
        (36.7, "36.7M A8", "#c084fc"),
        (38.4, "显存优化", "#38bdf8"),
        (45.0, "45M 续训", "#94a3b8"),
    ]
    win_svg = svg_line_chart_50m(
        curve["episodes"], "m", "win_rate", "训练期分段胜率 (%) — 0→50M (A0→A3→A5→A8)", "#38bdf8",
        y_max=max(55.0, max(p["win_rate"] for p in curve["episodes"]) * 1.12), vlines=vlines,
    )
    fl_svg = svg_line_chart_50m(curve["episodes"], "m", "mean_floor", "训练期分段平均楼层 (0→50M)", "#34d399", y_max=45.0, y_min=8.0, vlines=vlines)
    kl_svg = svg_line_chart_50m(curve["metrics"], "m", "kl", "近似 KL (approx_kl)", "#f472b6", vlines=vlines)
    ent_svg = svg_line_chart_50m(curve["metrics"], "m", "ent", "策略熵 (entropy)", "#a78bfa", y_max=1.3, y_min=0.45, vlines=vlines)

    def fmt_delta(v: float, suffix: str = "%") -> str:
        cls = "pos" if v > 0 else ("neg" if v < 0 else "neu")
        sign = "+" if v > 0 else ""
        return f'<span class="delta {cls}">{sign}{v:.2f}{suffix}</span>'

    b30_b, b40, b50, ba8 = e30["behavior"], e40["behavior"], e50["behavior"], a8e["behavior"]
    beh_rows = [
        ("一字切先于打击（≥2 蕾克拉且双出）", b30_b["cut_before_strike"], b40["cut_before_strike"], b50["cut_before_strike"], ba8["cut_before_strike"], f"A0 {b50['cut_before_strike_n']:,} / A8 {ba8['cut_before_strike_n']:,}"),
        ("首回合打击先于握握手（双出）", b30_b["strike_before_shake"], b40["strike_before_shake"], b50["strike_before_shake"], ba8["strike_before_shake"], f"A0 {b50['strike_before_shake_n']:,} / A8 {ba8['strike_before_shake_n']:,}"),
        ("≥2 蕾克拉且可用一字切时的出牌率", b30_b["can_cut_chose"], b40["can_cut_chose"], b50["can_cut_chose"], ba8["can_cut_chose"], f"A0 {b50['can_cut_n']:,} / A8 {ba8['can_cut_n']:,}"),
        ("一字切打出时资源充足比例", b30_b["cut_with_kela"], b40["cut_with_kela"], b50["cut_with_kela"], ba8["cut_with_kela"], f"A0 {b50['cut_plays']:,} / A8 {ba8['cut_plays']:,} 次"),
        ("打击集火最低血+格挡目标比例", b30_b["weak_target"], b40["weak_target"], b50["weak_target"], ba8["weak_target"], f"A0 {b50['weak_target_n']:,} / A8 {ba8['weak_target_n']:,}"),
        ("剩 1 费（0 入伤）选防御比例", b30_b["e1_zero_defend"], b40["e1_zero_defend"], b50["e1_zero_defend"], ba8["e1_zero_defend"], f"A0 {b50['e1_zero_n']:,} / A8 {ba8['e1_zero_n']:,}"),
        ("剩 1 费（格挡已够）选防御比例", b30_b["e1_covered_defend"], b40["e1_covered_defend"], b50["e1_covered_defend"], ba8["e1_covered_defend"], f"A0 {b50['e1_covered_n']:,} / A8 {ba8['e1_covered_n']:,}"),
        ("剩 1 费（格挡不足）选防御比例", b30_b["e1_danger_defend"], b40["e1_danger_defend"], b50["e1_danger_defend"], ba8["e1_danger_defend"], f"A0 {b50['e1_danger_n']:,} / A8 {ba8['e1_danger_n']:,}"),
        ("营火可选休息/升级：选择休息（HEAL）", b30_b["rest_heal"], b40["rest_heal"], b50["rest_heal"], ba8["rest_heal"], f"A0 {b50['rest_choice_n']:,} / A8 {ba8['rest_choice_n']:,} 次"),
        ("营火可选休息/升级：选择升级（SMITH）", b30_b["rest_smith"], b40["rest_smith"], b50["rest_smith"], ba8["rest_smith"], f"A0 {b50['rest_smith_total']:,} / A8 {ba8['rest_smith_total']:,} 次"),
        ("营火可选休息/升级：恢复 Wuppy（RESTORE）", b30_b["rest_restore"], b40["rest_restore"], b50["rest_restore"], ba8["rest_restore"], "与 HEAL/SMITH/其他合计 100%"),
        ("有可用药水回合的实际使用率（全部战斗）", b30_b["potion_turn_rate"], b40["potion_turn_rate"], b50["potion_turn_rate"], ba8["potion_turn_rate"], f"A0 {b50['potion_used']:,} / A8 {ba8['potion_used']:,} 次"),
        ("  ├─ 普通怪（Monster）有药水回合使用率", b30_b["potion_monster_rate"], b40["potion_monster_rate"], b50["potion_monster_rate"], ba8["potion_monster_rate"], f"A0 {b50['potion_monster_n']:,} / A8 {ba8['potion_monster_n']:,}"),
        ("  ├─ 精英怪（Elite）有药水回合使用率", b30_b["potion_elite_rate"], b40["potion_elite_rate"], b50["potion_elite_rate"], ba8["potion_elite_rate"], f"A0 {b50['potion_elite_n']:,} / A8 {ba8['potion_elite_n']:,}"),
        ("  └─ Boss 战（Boss）有药水回合使用率", b30_b["potion_boss_rate"], b40["potion_boss_rate"], b50["potion_boss_rate"], ba8["potion_boss_rate"], f"A0 {b50['potion_boss_n']:,} / A8 {ba8['potion_boss_n']:,}"),
        ("地图可选精英时的进精英比例", b30_b["elite_pick_rate"], b40["elite_pick_rate"], b50["elite_pick_rate"], ba8["elite_pick_rate"], f"A0 {b50['elite_option_n']:,} / A8 {ba8['elite_option_n']:,}"),
        ("选牌界面拿牌率（非跳过）", b30_b["card_pick_rate"], b40["card_pick_rate"], b50["card_pick_rate"], ba8["card_pick_rate"], f"A0 {b50['reward_prompts']:,} / A8 {ba8['reward_prompts']:,}"),
    ]
    beh_html = "\n".join(
        f"<tr><td>{html.escape(name)}</td><td class='num'>{v30:.2f}%</td><td class='num'>{v40:.2f}%</td>"
        f"<td class='num'><b>{v50:.2f}%</b> {fmt_delta(v50-v40,'pp')}</td>"
        f"<td class='num'><b>{va8:.2f}%</b> {fmt_delta(va8-v50,'pp')}</td>"
        f"<td class='muted'>{html.escape(note)}</td></tr>"
        for name, v30, v40, v50, va8, note in beh_rows
    )

    asc_rows_html = "".join(
        f"<tr><td><b>A{a['ascension']}</b></td><td class='num'>{a['total_games']:,}</td>"
        f"<td class='num'>{a['all_win_rate']:.2f}%</td><td class='num'>{a['all_mean_floor']:.2f}</td>"
        f"<td class='num'><b>{a['tail_win_rate']:.2f}%</b> <span class='muted'>(近 {a['tail_n']} 局)</span></td>"
        f"<td class='num'><b>{a['tail_mean_floor']:.2f}</b></td>"
        f"<td>{'已达标 (>45%) · 可升 A10' if a['ascension'] == 8 and a['tail_win_rate'] > 45.0 else ('已达标 (>45%) · 已升下一阶' if a['tail_win_rate'] > 45.0 else '爬升中')}</td></tr>"
        for a in curve["ascensions"]
    )

    def bar_rows(items: list[dict], key: str, max_v: float, color: str, extra_fn, name_key: str = "name", id_key: str = "id") -> str:
        out = []
        for c in items:
            v = c[key]
            w_pct = min(100.0, max(2.0, v / max(max_v, 1e-6) * 100.0))
            out.append(
                f'<div class="bar-row"><div class="bar-label" title="{html.escape(str(c[id_key]))}">{html.escape(str(c[name_key]))}</div>'
                f'<div class="bar-track"><div class="bar-fill" style="width:{w_pct:.1f}%;background:{color}"></div></div>'
                f'<div class="bar-val">{v:.1f}% <span class="muted">{extra_fn(c)}</span></div></div>'
            )
        return "\n".join(out)

    top_pick_a0_html = bar_rows(top_pick_a0, "pick_rate", 100.0, "#38bdf8", lambda c: f"({c['picked']}/{c['offered']}, 胜率 {c['win_rate']:.1f}%)")
    top_wr_a0_html = bar_rows(top_wr_a0, "win_rate", 100.0, "#34d399", lambda c: f"(抓 {c['ep_picked']} 局, 抓率 {c['pick_rate']:.1f}%)")
    top_pick_a8_html = bar_rows(top_pick_a8, "pick_rate", 100.0, "#c084fc", lambda c: f"({c['picked']}/{c['offered']}, 胜率 {c['win_rate']:.1f}%)")
    top_wr_a8_html = bar_rows(top_wr_a8, "win_rate", 100.0, "#f59e0b", lambda c: f"(抓 {c['ep_picked']} 局, 抓率 {c['pick_rate']:.1f}%)")

    shift_up_40_50_html = "".join(
        f"<tr><td>{html.escape(c['name'])}</td><td class='num'>{c['base_pick_rate']:.1f}%</td><td class='num'><b>{c['pick_rate']:.1f}%</b></td><td class='num'>{fmt_delta(c['pick_delta'],'pp')}</td><td class='num'>{c['win_rate']:.1f}%</td></tr>"
        for c in shift_up_40_50
    )
    shift_dn_40_50_html = "".join(
        f"<tr><td>{html.escape(c['name'])}</td><td class='num'>{c['base_pick_rate']:.1f}%</td><td class='num'><b>{c['pick_rate']:.1f}%</b></td><td class='num'>{fmt_delta(c['pick_delta'],'pp')}</td><td class='num'>{c['win_rate']:.1f}%</td></tr>"
        for c in shift_dn_40_50
    )
    a8_up_html = "".join(
        f"<tr><td>{html.escape(c['name'])}</td><td class='num'>{c['base_pick_rate']:.1f}%</td><td class='num'><b>{c['pick_rate']:.1f}%</b></td><td class='num'>{fmt_delta(c['pick_delta'],'pp')}</td><td class='num'>{c['win_rate']:.1f}%</td></tr>"
        for c in a8_vs_a0_up
    )
    a8_dn_html = "".join(
        f"<tr><td>{html.escape(c['name'])}</td><td class='num'>{c['base_pick_rate']:.1f}%</td><td class='num'><b>{c['pick_rate']:.1f}%</b></td><td class='num'>{fmt_delta(c['pick_delta'],'pp')}</td><td class='num'>{c['win_rate']:.1f}%</td></tr>"
        for c in a8_vs_a0_dn
    )

    boss_a0_html = "".join(
        f"<tr><td>{html.escape(name)}</td><td class='num'>{cnt}</td><td class='num'>{b30.pct(cnt, e50['results'].get('loss',1)):.1f}%</td></tr>"
        for name, cnt in e50["foes_at_loss"]
    )
    boss_a8_html = "".join(
        f"<tr><td>{html.escape(name)}</td><td class='num'>{cnt}</td><td class='num'>{b30.pct(cnt, a8e['results'].get('loss',1)):.1f}%</td></tr>"
        for name, cnt in a8e["foes_at_loss"]
    )
    plays_a0_html = "".join(
        f"<tr><td>{html.escape(name)}</td><td class='num'>{cnt:,}</td><td class='num'>{b30.pct(cnt, e50['behavior']['plays']):.2f}%</td></tr>"
        for name, cnt in e50["top_plays"][:12]
    )
    plays_a8_html = "".join(
        f"<tr><td>{html.escape(name)}</td><td class='num'>{cnt:,}</td><td class='num'>{b30.pct(cnt, a8e['behavior']['plays']):.2f}%</td></tr>"
        for name, cnt in a8e["top_plays"][:12]
    )

    non_starter_a0 = [r for r in rich_a0["relics"] if not r["is_starter"]]
    non_starter_a8 = [r for r in rich_a8["relics"] if not r["is_starter"]]
    top_rel_wr_a0 = sorted([r for r in non_starter_a0 if r["ep_n"] >= 25], key=lambda r: -r["win_rate"])[:12]
    top_rel_wr_a8 = sorted([r for r in non_starter_a8 if r["ep_n"] >= 25], key=lambda r: -r["win_rate"])[:12]
    top_rel_wr_a0_html = bar_rows(top_rel_wr_a0, "win_rate", 100.0, "#34d399", lambda r: f"(持有 {r['ep_n']} 局, 均层 {r['avg_floor']})")
    top_rel_wr_a8_html = bar_rows(top_rel_wr_a8, "win_rate", 100.0, "#c084fc", lambda r: f"(持有 {r['ep_n']} 局, 均层 {r['avg_floor']})")

    shop_cat_labels = [
        ("RELIC", "购买遗物"),
        ("CHARACTER_CARD", "购买角色卡"),
        ("COLORLESS_CARD", "购买无色卡"),
        ("POTION", "购买药水"),
        ("CARD_REMOVAL", "删牌服务"),
        ("PROCEED", "离开商店"),
    ]
    shop_tot_a0 = max(1, rich_a0["shop_decisions"])
    shop_tot_a8 = max(1, rich_a8["shop_decisions"])
    shop_cat_html = "".join(
        f"<tr><td>{lbl}</td><td class='num'>{rich_a0['shop_action_cat'].get(k,0):,} ({b30.pct(rich_a0['shop_action_cat'].get(k,0), shop_tot_a0):.2f}%)</td>"
        f"<td class='num'>{rich_a8['shop_action_cat'].get(k,0):,} ({b30.pct(rich_a8['shop_action_cat'].get(k,0), shop_tot_a8):.2f}%)</td>"
        f"<td class='num'>{fmt_delta(b30.pct(rich_a8['shop_action_cat'].get(k,0), shop_tot_a8)-b30.pct(rich_a0['shop_action_cat'].get(k,0), shop_tot_a0),'pp')}</td></tr>"
        for k, lbl in shop_cat_labels
    )

    shop_rel_a0 = sorted([r for r in non_starter_a0 if r["shop_off"] >= 15], key=lambda r: (-r["shop_rate"], -r["shop_buy"]))[:10]
    shop_rel_a8 = sorted([r for r in non_starter_a8 if r["shop_off"] >= 15], key=lambda r: (-r["shop_rate"], -r["shop_buy"]))[:10]
    shop_rel_a0_html = "".join(
        f"<tr><td title='{html.escape(r['id'])}'><b>{html.escape(r['name'])}</b></td><td class='num'>{r['shop_buy']}/{r['shop_off']}</td><td class='num'><b>{r['shop_rate']:.1f}%</b></td><td class='num'>{r['win_rate']:.1f}%</td></tr>"
        for r in shop_rel_a0
    )
    shop_rel_a8_html = "".join(
        f"<tr><td title='{html.escape(r['id'])}'><b>{html.escape(r['name'])}</b></td><td class='num'>{r['shop_buy']}/{r['shop_off']}</td><td class='num'><b>{r['shop_rate']:.1f}%</b></td><td class='num'>{r['win_rate']:.1f}%</td></tr>"
        for r in shop_rel_a8
    )

    top_anc_pick_a0 = sorted([a for a in rich_a0["ancient_choices"] if a["offered"] >= 20], key=lambda a: (-a["pick_rate"], -a["picked"]))[:12]
    top_anc_pick_a8 = sorted([a for a in rich_a8["ancient_choices"] if a["offered"] >= 20], key=lambda a: (-a["pick_rate"], -a["picked"]))[:12]
    top_anc_pick_a0_html = bar_rows(top_anc_pick_a0, "pick_rate", 100.0, "#38bdf8", lambda a: f"({a['picked']}/{a['offered']}, 胜率 {a['win_rate']:.1f}%)", name_key="relic", id_key="relic_id")
    top_anc_pick_a8_html = bar_rows(top_anc_pick_a8, "pick_rate", 100.0, "#c084fc", lambda a: f"({a['picked']}/{a['offered']}, 胜率 {a['win_rate']:.1f}%)", name_key="relic", id_key="relic_id")

    datasets_json = json.dumps({
        "a0": {
            "cards": cards_a0,
            "relics": non_starter_a0,
            "events": rich_a0["event_choices"],
            "ancients": rich_a0["ancient_choices"],
            "delta_label": "较 40M A0",
        },
        "a8": {
            "cards": cards_a8,
            "relics": non_starter_a8,
            "events": rich_a8["event_choices"],
            "ancients": rich_a8["ancient_choices"],
            "delta_label": "较 50M A0",
        },
    }, ensure_ascii=False)

    net_40_50_sign = "+" if pe_40_50["net_wins"] >= 0 else ""
    net_a0_a8_sign = "+" if pe_a0_a8["net_wins"] >= 0 else ""

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>蕾忍 · 50M 检查点 A0 & A8 双难度 1,000 留出种子深度评测报告</title>
<style>
:root {{
  --bg: #0b1120; --card: #111a2e; --card2: #16223a; --border: #22304d;
  --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; --green: #34d399;
  --amber: #f59e0b; --pink: #f472b6; --purple: #c084fc; --red: #fb7185;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); line-height: 1.55; }}
.wrap {{ max-width: 1360px; margin: 0 auto; padding: 28px 20px 64px; }}
header {{ background: linear-gradient(135deg, #132240 0%, #0f172a 55%, #23163d 100%); border: 1px solid var(--border); border-radius: 16px; padding: 26px 30px; margin-bottom: 22px; }}
h1 {{ margin: 0 0 8px; font-size: 26px; letter-spacing: 0.2px; }}
.sub {{ color: var(--muted); font-size: 14px; margin: 0; }}
.badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; background: rgba(56,189,248,0.14); color: var(--accent); border: 1px solid rgba(56,189,248,0.3); margin-right: 8px; }}
.badge.green {{ background: rgba(52,211,153,0.14); color: var(--green); border-color: rgba(52,211,153,0.3); }}
.badge.purple {{ background: rgba(192,132,252,0.14); color: var(--purple); border-color: rgba(192,132,252,0.3); }}
.badge.amber {{ background: rgba(245,158,11,0.14); color: var(--amber); border-color: rgba(245,158,11,0.3); }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; margin-bottom: 22px; }}
.kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px 20px; }}
.kpi.a8 {{ border-color: rgba(192,132,252,0.45); background: linear-gradient(180deg, #161a33 0%, #111a2e 100%); }}
.kpi .label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }}
.kpi .val {{ font-size: 28px; font-weight: 700; margin: 6px 0 4px; color: #f8fafc; }}
.kpi .meta {{ font-size: 12.5px; color: var(--muted); }}
.section {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 22px 24px; margin-bottom: 20px; }}
.section h2 {{ margin: 0 0 14px; font-size: 18px; border-left: 4px solid var(--accent); padding-left: 10px; }}
.section h3 {{ margin: 16px 0 10px; font-size: 15px; color: #cbd5e1; }}
.grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 18px; }}
.grid-3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; }}
.chart-svg {{ width: 100%; height: auto; background: #0d1526; border-radius: 10px; border: 1px solid var(--border); }}
table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
th {{ color: #94a3b8; font-weight: 600; background: #0e1729; position: sticky; top: 0; z-index: 1; }}
th.sortable {{ cursor: pointer; user-select: none; }}
th.sortable:hover {{ color: var(--accent); }}
td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
.muted {{ color: var(--muted); font-size: 12px; }}
.delta.pos {{ color: var(--green); font-weight: 600; }}
.delta.neg {{ color: var(--red); font-weight: 600; }}
.delta.neu {{ color: var(--muted); }}
.bar-row {{ display: grid; grid-template-columns: 155px 1fr 205px; gap: 10px; align-items: center; margin-bottom: 8px; font-size: 13px; }}
.bar-label {{ white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: #e2e8f0; }}
.bar-track {{ height: 10px; background: #1e293b; border-radius: 999px; overflow: hidden; }}
.bar-fill {{ height: 100%; border-radius: 999px; }}
.bar-val {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
.controls {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; align-items: center; }}
input[type=text], select {{ background: #0d1526; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 12px; font-size: 13px; }}
.table-scroll {{ max-height: 480px; overflow-y: auto; border: 1px solid var(--border); border-radius: 10px; }}
.callout {{ background: #132238; border-left: 4px solid var(--green); border-radius: 8px; padding: 12px 16px; margin: 12px 0; font-size: 13.5px; }}
.callout.purple {{ border-left-color: var(--purple); background: #1a1836; }}
ul.tight {{ margin: 8px 0; padding-left: 20px; }}
ul.tight li {{ margin-bottom: 6px; font-size: 13.5px; }}
.mini-kpi {{ background: #0d1526; border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
.mini-kpi .l {{ font-size: 12px; color: var(--muted); }}
.mini-kpi .v {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
.mode-bar {{ display: inline-flex; background: #0d1526; border: 1px solid var(--border); border-radius: 10px; padding: 3px; gap: 4px; }}
.mode-btn {{ border: none; background: transparent; color: var(--muted); padding: 6px 14px; border-radius: 7px; font-size: 13px; font-weight: 600; cursor: pointer; }}
.mode-btn.active {{ background: var(--accent); color: #0b1120; }}
.mode-btn.active.a8 {{ background: var(--purple); color: #0b1120; }}
tr.a8-row {{ background: rgba(192,132,252,0.07); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div style="margin-bottom:8px;">
      <span class="badge">LexNinja2 · 单人</span>
      <span class="badge">lex-rdt-8m (8M 循环 Transformer)</span>
      <span class="badge green">50M 检查点 · A0 留出集</span>
      <span class="badge purple">50M 检查点 · A8 留出集（同种子）</span>
      <span class="badge amber">A8 训练期滚动胜率 46.30% 已达标</span>
    </div>
    <h1>蕾忍 · 5,000 万样本 A0 &amp; A8 双难度 1,000 同种子深度评测与行为分析报告</h1>
    <p class="sub">模型检查点：<code>lex-a0-rdt8m-20m-fix-20261222/ckpt/latest.pt</code>（版本 u=6971，累计 50,024,989 样本） · 相同 1,000 独立留出种子（A0 与 A8 逐局同种子配对，防菜单循环开启）</p>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="label">50M EMA 贪心胜率 · A0</div>
      <div class="val">{e50['win_rate']:.2f}%</div>
      <div class="meta">{e50['wins']} / 1,000 胜 · 95% CI [{e50['ci_lo']:.2f}%, {e50['ci_hi']:.2f}%] · 较 40M {fmt_delta(e50['win_rate']-e40['win_rate'],'pp')}</div>
    </div>
    <div class="kpi a8">
      <div class="label">50M EMA 贪心胜率 · A8</div>
      <div class="val">{a8e['win_rate']:.2f}%</div>
      <div class="meta">{a8e['wins']} / 1,000 胜 · 95% CI [{a8e['ci_lo']:.2f}%, {a8e['ci_hi']:.2f}%] · 较 A0 {fmt_delta(a8e['win_rate']-e50['win_rate'],'pp')}</div>
    </div>
    <div class="kpi">
      <div class="label">50M 在线权重贪心胜率 (A0 / A8)</div>
      <div class="val">{o50['win_rate']:.2f}% / {a8o['win_rate']:.2f}%</div>
      <div class="meta">A0 {o50['wins']}/1000（较 40M {fmt_delta(o50['win_rate']-o40['win_rate'],'pp')}） · A8 {a8o['wins']}/1000</div>
    </div>
    <div class="kpi">
      <div class="label">均层 / 三幕率 (A0 vs A8 EMA)</div>
      <div class="val">{e50['mean_floor']:.2f} vs {a8e['mean_floor']:.2f}</div>
      <div class="meta">三幕到达率：A0 {e50['act3']/10:.1f}% vs A8 {a8e['act3']/10:.1f}% · 中位楼层 {e50['median_floor']:.0f} vs {a8e['median_floor']:.0f}</div>
    </div>
  </div>

  <div class="section">
    <h2>1. 5M → 50M（A0 纵向演化）与 50M A0 vs A8（同种子横向对照）</h2>
    <table>
      <thead>
        <tr>
          <th>模型 / 难度 / 权重策略</th><th class="num">样本量</th><th class="num">胜场 / 胜率</th><th class="num">95% Wilson CI</th>
          <th class="num">进二幕</th><th class="num">进三幕</th><th class="num">平均楼层</th><th class="num">中位楼层</th>
          <th class="num">均精英胜</th><th class="num">异常/上限</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>5M · A0 · EMA 贪心</td><td class="num">5.00M</td><td class="num">{e5['wins']} ({e5['win_rate']:.2f}%)</td>
          <td class="num">[{e5['ci_lo']:.2f}%, {e5['ci_hi']:.2f}%]</td><td class="num">{e5['act2']}</td><td class="num">{e5['act3']}</td>
          <td class="num">{e5['mean_floor']:.2f}</td><td class="num">{e5['median_floor']:.0f}</td><td class="num">{e5['elite_wins']:.2f}</td>
          <td class="num">{e5['results'].get('turn_cap',0)} cap / {e5['results'].get('aborted',0)} abort</td>
        </tr>
        <tr>
          <td>15M · A0 · EMA 贪心</td><td class="num">15.01M</td><td class="num">{e15['wins']} ({e15['win_rate']:.2f}%)</td>
          <td class="num">[{e15['ci_lo']:.2f}%, {e15['ci_hi']:.2f}%]</td><td class="num">{e15['act2']}</td><td class="num">{e15['act3']}</td>
          <td class="num">{e15['mean_floor']:.2f}</td><td class="num">{e15['median_floor']:.0f}</td><td class="num">{e15['elite_wins']:.2f}</td>
          <td class="num">{e15['results'].get('turn_cap',0)} cap / {e15['results'].get('aborted',0)} abort</td>
        </tr>
        <tr>
          <td>20M · A0 · EMA 贪心</td><td class="num">20.01M</td><td class="num">{e20['wins']} ({e20['win_rate']:.2f}%)</td>
          <td class="num">[{e20['ci_lo']:.2f}%, {e20['ci_hi']:.2f}%]</td><td class="num">{e20['act2']}</td><td class="num">{e20['act3']}</td>
          <td class="num">{e20['mean_floor']:.2f}</td><td class="num">{e20['median_floor']:.0f}</td><td class="num">{e20['elite_wins']:.2f}</td>
          <td class="num">{e20['results'].get('decision_cap',0)} cap / {e20['results'].get('aborted',0)} abort</td>
        </tr>
        <tr>
          <td>30M · A0 · EMA 贪心</td><td class="num">30.02M</td><td class="num">{e30['wins']} ({e30['win_rate']:.2f}%)</td>
          <td class="num">[{e30['ci_lo']:.2f}%, {e30['ci_hi']:.2f}%]</td><td class="num">{e30['act2']}</td><td class="num">{e30['act3']}</td>
          <td class="num">{e30['mean_floor']:.2f}</td><td class="num">{e30['median_floor']:.0f}</td><td class="num">{e30['elite_wins']:.2f}</td>
          <td class="num">{e30['results'].get('decision_cap',0)} cap / {e30['results'].get('aborted',0)} abort</td>
        </tr>
        <tr>
          <td>40M · A0 · EMA 贪心</td><td class="num">40.02M</td><td class="num">{e40['wins']} ({e40['win_rate']:.2f}%)</td>
          <td class="num">[{e40['ci_lo']:.2f}%, {e40['ci_hi']:.2f}%]</td><td class="num">{e40['act2']}</td><td class="num">{e40['act3']}</td>
          <td class="num">{e40['mean_floor']:.2f}</td><td class="num">{e40['median_floor']:.0f}</td><td class="num">{e40['elite_wins']:.2f}</td>
          <td class="num">{e40['results'].get('decision_cap',0)} cap / {e40['results'].get('aborted',0)} abort</td>
        </tr>
        <tr>
          <td><b>50M · A0 · EMA 贪心</b></td><td class="num">50.02M</td><td class="num"><b>{e50['wins']} ({e50['win_rate']:.2f}%)</b> {fmt_delta(e50['win_rate']-e40['win_rate'],'pp')}</td>
          <td class="num">[{e50['ci_lo']:.2f}%, {e50['ci_hi']:.2f}%]</td><td class="num"><b>{e50['act2']}</b></td><td class="num"><b>{e50['act3']}</b></td>
          <td class="num"><b>{e50['mean_floor']:.2f}</b></td><td class="num"><b>{e50['median_floor']:.0f}</b></td><td class="num">{e50['elite_wins']:.2f}</td>
          <td class="num">{e50['results'].get('turn_cap',0)+e50['results'].get('decision_cap',0)} cap / {e50['results'].get('aborted',0)} abort</td>
        </tr>
        <tr>
          <td><b>50M · A0 · 在线权重贪心</b></td><td class="num">50.02M</td><td class="num"><b>{o50['wins']} ({o50['win_rate']:.2f}%)</b> {fmt_delta(o50['win_rate']-o40['win_rate'],'pp')}</td>
          <td class="num">[{o50['ci_lo']:.2f}%, {o50['ci_hi']:.2f}%]</td><td class="num">{o50['act2']}</td><td class="num">{o50['act3']}</td>
          <td class="num">{o50['mean_floor']:.2f}</td><td class="num">{o50['median_floor']:.0f}</td><td class="num">{o50['elite_wins']:.2f}</td>
          <td class="num">{o50['results'].get('turn_cap',0)+o50['results'].get('decision_cap',0)} cap / {o50['results'].get('aborted',0)} abort</td>
        </tr>
        <tr class="a8-row">
          <td><b>50M · A8 · EMA 贪心</b></td><td class="num">50.02M</td><td class="num"><b>{a8e['wins']} ({a8e['win_rate']:.2f}%)</b></td>
          <td class="num">[{a8e['ci_lo']:.2f}%, {a8e['ci_hi']:.2f}%]</td><td class="num"><b>{a8e['act2']}</b></td><td class="num"><b>{a8e['act3']}</b></td>
          <td class="num"><b>{a8e['mean_floor']:.2f}</b></td><td class="num"><b>{a8e['median_floor']:.0f}</b></td><td class="num">{a8e['elite_wins']:.2f}</td>
          <td class="num">{a8e['results'].get('turn_cap',0)+a8e['results'].get('decision_cap',0)} cap / {a8e['results'].get('aborted',0)} abort</td>
        </tr>
        <tr class="a8-row">
          <td><b>50M · A8 · 在线权重贪心</b></td><td class="num">50.02M</td><td class="num"><b>{a8o['wins']} ({a8o['win_rate']:.2f}%)</b></td>
          <td class="num">[{a8o['ci_lo']:.2f}%, {a8o['ci_hi']:.2f}%]</td><td class="num">{a8o['act2']}</td><td class="num">{a8o['act3']}</td>
          <td class="num">{a8o['mean_floor']:.2f}</td><td class="num">{a8o['median_floor']:.0f}</td><td class="num">{a8o['elite_wins']:.2f}</td>
          <td class="num">{a8o['results'].get('turn_cap',0)+a8o['results'].get('decision_cap',0)} cap / {a8o['results'].get('aborted',0)} abort</td>
        </tr>
      </tbody>
    </table>
    <div class="callout">
      <b>A0 40M → 50M 同种子配对验证：</b>EMA 贪心从 40M 的 <b>{e40['win_rate']:.2f}%</b> 变化至 <b>{e50['win_rate']:.2f}%</b>（同种子净胜 <b>{net_40_50_sign}{pe_40_50['net_wins']} 局</b>：双胜 {pe_40_50['both_win']}、仅 50M 胜 {pe_40_50['only_curr_win']}、仅 40M 胜 {pe_40_50['only_base_win']}、双败 {pe_40_50['both_loss']}，McNemar z = {pe_40_50['mcnemar_z']}）；在线权重净胜 <b>{'+' if po_40_50['net_wins']>=0 else ''}{po_40_50['net_wins']} 局</b>（McNemar z = {po_40_50['mcnemar_z']}）。
    </div>
    <div class="callout purple">
      <b>50M 同种子 A0 vs A8 配对交叉验证：</b>在完全相同的 1,000 个种子上，EMA 贪心 <b>双胜 {pe_a0_a8['both_win']} 局</b>、仅 A0 胜 {pe_a0_a8['only_base_win']} 局、仅 A8 胜 {pe_a0_a8['only_curr_win']} 局、双败 {pe_a0_a8['both_loss']} 局（净差 <b>{net_a0_a8_sign}{pe_a0_a8['net_wins']} 局</b>，A8 相比 A0 均层差 {a8e['mean_floor']-e50['mean_floor']:+.2f} 层）；在线权重双胜 {po_a0_a8['both_win']} 局、仅 A0 胜 {po_a0_a8['only_base_win']} 局、仅 A8 胜 {po_a0_a8['only_curr_win']} 局。
    </div>
  </div>

  <div class="section">
    <h2>2. 0 → 50M 训练曲线与 A3 → A5 → A8 进阶爬坡里程碑</h2>
    <table style="margin-bottom:16px;">
      <thead>
        <tr><th>进阶</th><th class="num">累计完成局数</th><th class="num">全程局内胜率</th><th class="num">全程均层</th><th class="num">末段滚动胜率</th><th class="num">末段均层</th><th>状态</th></tr>
      </thead>
      <tbody>{asc_rows_html}</tbody>
    </table>
    <div class="grid-2">
      <div>{win_svg}</div>
      <div>{fl_svg}</div>
      <div>{kl_svg}</div>
      <div>{ent_svg}</div>
    </div>
  </div>

  <div class="section">
    <h2>3. 模型打牌习惯、营火与药水策略（A0 演进 vs 50M A8 对比）</h2>
    <table>
      <thead>
        <tr>
          <th>行为偏好指标</th>
          <th class="num">30M A0</th>
          <th class="num">40M A0</th>
          <th class="num">50M A0 (较40M)</th>
          <th class="num">50M A8 (较A0)</th>
          <th>50M 观测样本量</th>
        </tr>
      </thead>
      <tbody>{beh_html}</tbody>
    </table>
    <div class="grid-2" style="margin-top:18px;">
      <div>
        <h3>50M A0 败局主要死因（Top 8，共 {e50['results'].get('loss',0)} 败）</h3>
        <table>
          <thead><tr><th>敌人 / Boss</th><th class="num">败局数</th><th class="num">占败局比例</th></tr></thead>
          <tbody>{boss_a0_html}</tbody>
        </table>
      </div>
      <div>
        <h3>50M A8 败局主要死因（Top 8，共 {a8e['results'].get('loss',0)} 败）</h3>
        <table>
          <thead><tr><th>敌人 / Boss</th><th class="num">败局数</th><th class="num">占败局比例</th></tr></thead>
          <tbody>{boss_a8_html}</tbody>
        </table>
      </div>
    </div>
    <div class="grid-2" style="margin-top:18px;">
      <div>
        <h3>50M A0 高频出牌 Top 12</h3>
        <table>
          <thead><tr><th>卡牌</th><th class="num">打出次数</th><th class="num">占比</th></tr></thead>
          <tbody>{plays_a0_html}</tbody>
        </table>
      </div>
      <div>
        <h3>50M A8 高频出牌 Top 12</h3>
        <table>
          <thead><tr><th>卡牌</th><th class="num">打出次数</th><th class="num">占比</th></tr></thead>
          <tbody>{plays_a8_html}</tbody>
        </table>
      </div>
    </div>
  </div>

  <div class="section">
    <h2>4. 卡牌抓率排行、高胜率核心卡与 A0/A8 口味差异</h2>
    <div class="grid-2">
      <div>
        <h3>50M A0 抓率最高 Top 12（被提供 ≥ 50 次）</h3>
        {top_pick_a0_html}
      </div>
      <div>
        <h3>50M A8 抓率最高 Top 12（被提供 ≥ 50 次）</h3>
        {top_pick_a8_html}
      </div>
    </div>
    <div class="grid-2" style="margin-top:18px;">
      <div>
        <h3>50M A0 抓后胜率最高 Top 12（抓取 ≥ 40 局）</h3>
        {top_wr_a0_html}
      </div>
      <div>
        <h3>50M A8 抓后胜率最高 Top 12（抓取 ≥ 40 局）</h3>
        {top_wr_a8_html}
      </div>
    </div>
    <div class="grid-2" style="margin-top:18px;">
      <div>
        <h3>A0 40M → 50M 抓率上升最多</h3>
        <table>
          <thead><tr><th>卡牌</th><th class="num">40M</th><th class="num">50M</th><th class="num">变化</th><th class="num">50M 胜率</th></tr></thead>
          <tbody>{shift_up_40_50_html}</tbody>
        </table>
      </div>
      <div>
        <h3>A0 40M → 50M 抓率下降最多</h3>
        <table>
          <thead><tr><th>卡牌</th><th class="num">40M</th><th class="num">50M</th><th class="num">变化</th><th class="num">50M 胜率</th></tr></thead>
          <tbody>{shift_dn_40_50_html}</tbody>
        </table>
      </div>
    </div>
    <div class="grid-2" style="margin-top:18px;">
      <div>
        <h3>50M A8 相比 A0 抓率更高的卡牌 Top 8</h3>
        <table>
          <thead><tr><th>卡牌</th><th class="num">50M A0</th><th class="num">50M A8</th><th class="num">差值</th><th class="num">A8 胜率</th></tr></thead>
          <tbody>{a8_up_html}</tbody>
        </table>
      </div>
      <div>
        <h3>50M A8 相比 A0 抓率更低的卡牌 Top 8</h3>
        <table>
          <thead><tr><th>卡牌</th><th class="num">50M A0</th><th class="num">50M A8</th><th class="num">差值</th><th class="num">A8 胜率</th></tr></thead>
          <tbody>{a8_dn_html}</tbody>
        </table>
      </div>
    </div>
  </div>

  <div class="section">
    <h2>5. 遗物获取、商店消费结构与购遗物偏好（50M A0 vs A8）</h2>
    <div class="grid-3" style="margin-bottom:16px;">
      <div class="mini-kpi"><div class="l">局均持有遗物数（含初始藕盒）</div><div class="v">A0 {rich_a0['avg_relics_per_run']:.2f} vs A8 {rich_a8['avg_relics_per_run']:.2f}</div></div>
      <div class="mini-kpi"><div class="l">宝箱遗物拿取率</div><div class="v">A0 {rich_a0['treasure_pick_rate']:.2f}% vs A8 {rich_a8['treasure_pick_rate']:.2f}%</div></div>
      <div class="mini-kpi"><div class="l">商店可买遗物购买率</div><div class="v">A0 {rich_a0['shop_relic_buy_rate']:.2f}% vs A8 {rich_a8['shop_relic_buy_rate']:.2f}%</div></div>
    </div>
    <div class="grid-2">
      <div>
        <h3>50M A0 持有胜率最高遗物 Top 12（≥ 25 局）</h3>
        {top_rel_wr_a0_html}
      </div>
      <div>
        <h3>50M A8 持有胜率最高遗物 Top 12（≥ 25 局）</h3>
        {top_rel_wr_a8_html}
      </div>
    </div>
    <div class="grid-3" style="margin-top:18px;">
      <div>
        <h3>商店消费去向对比（A0 {rich_a0['shop_visits']:,} 次 / A8 {rich_a8['shop_visits']:,} 次）</h3>
        <table>
          <thead><tr><th>商店动作</th><th class="num">50M A0</th><th class="num">50M A8</th><th class="num">A8-A0</th></tr></thead>
          <tbody>{shop_cat_html}</tbody>
        </table>
      </div>
      <div>
        <h3>50M A0 商店最爱买遗物 Top 10（≥15次）</h3>
        <table>
          <thead><tr><th>遗物</th><th class="num">买/可买</th><th class="num">购买率</th><th class="num">胜率</th></tr></thead>
          <tbody>{shop_rel_a0_html}</tbody>
        </table>
      </div>
      <div>
        <h3>50M A8 商店最爱买遗物 Top 10（≥15次）</h3>
        <table>
          <thead><tr><th>遗物</th><th class="num">买/可买</th><th class="num">购买率</th><th class="num">胜率</th></tr></thead>
          <tbody>{shop_rel_a8_html}</tbody>
        </table>
      </div>
    </div>
  </div>

  <div class="section">
    <h2>6. 先古赐福（Ancients）与常规事件偏好（50M A0 vs A8）</h2>
    <div class="grid-2">
      <div>
        <h3>50M A0 先古赐福抓率 Top 12（出现 ≥ 20 次）</h3>
        {top_anc_pick_a0_html}
      </div>
      <div>
        <h3>50M A8 先古赐福抓率 Top 12（出现 ≥ 20 次）</h3>
        {top_anc_pick_a8_html}
      </div>
    </div>
  </div>

  <div class="section">
    <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:12px;margin-bottom:14px;">
      <h2 style="margin:0;">7. 全量交互明细表（卡牌 · 遗物 · 先古 · 常规事件）</h2>
      <div class="mode-bar" id="globalModeBar">
        <button class="mode-btn active" data-mode="a0">50M A0 数据集</button>
        <button class="mode-btn" data-mode="a8">50M A8 数据集</button>
      </div>
    </div>

    <h3>7.1 全部卡牌完整抓率与胜率明细</h3>
    <div class="controls">
      <input type="text" id="search" placeholder="搜索卡牌中文名或 ID..." style="width:240px;"/>
      <label class="muted">最少被提供次数：<select id="minOff"><option value="0">全部</option><option value="20" selected>≥ 20</option><option value="50">≥ 50</option><option value="100">≥ 100</option></select></label>
      <span class="muted" id="rowCount"></span>
    </div>
    <div class="table-scroll">
      <table id="cardTable">
        <thead>
          <tr>
            <th class="sortable" data-k="name">卡牌名称</th>
            <th class="num sortable" data-k="offered">提供次数</th>
            <th class="num sortable" data-k="picked">抓取次数</th>
            <th class="num sortable" data-k="pick_rate">抓率</th>
            <th class="num sortable" data-k="pick_delta" id="cardDeltaTh">较 40M A0</th>
            <th class="num sortable" data-k="ep_picked">抓取局数</th>
            <th class="num sortable" data-k="win_rate">抓后胜率</th>
            <th class="num sortable" data-k="win_delta">胜率差</th>
            <th class="num sortable" data-k="avg_floor">抓后均层</th>
            <th class="num sortable" data-k="plays">总打出</th>
            <th class="num sortable" data-k="play_rate">可打即出率</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>

    <h3 style="margin-top:24px;">7.2 全部遗物完整明细（不含初始藕盒）</h3>
    <div class="controls">
      <input type="text" id="relicSearch" placeholder="搜索遗物名称或 ID..." style="width:240px;"/>
      <label class="muted">最少持有局数：<select id="relicMinEp"><option value="0">全部</option><option value="10" selected>≥ 10</option><option value="25">≥ 25</option><option value="50">≥ 50</option></select></label>
      <span class="muted" id="relicCount"></span>
    </div>
    <div class="table-scroll">
      <table id="relicTable">
        <thead>
          <tr>
            <th class="sortable" data-rk="name">遗物名称</th>
            <th class="num sortable" data-rk="ep_n">持有局数</th>
            <th class="num sortable" data-rk="win_rate">持有胜率</th>
            <th class="num sortable" data-rk="avg_floor">平均楼层</th>
            <th class="num sortable" data-rk="anc_off">先古出现</th>
            <th class="num sortable" data-rk="anc_rate">先古抓率</th>
            <th class="num sortable" data-rk="shop_off">商店可买</th>
            <th class="num sortable" data-rk="shop_rate">商店购买率</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>

    <div class="grid-2" style="margin-top:24px;">
      <div>
        <h3>7.3 先古赐福明细表</h3>
        <div class="controls">
          <input type="text" id="ancSearch" placeholder="搜索先古或遗物..." style="width:220px;"/>
          <span class="muted" id="ancCount"></span>
        </div>
        <div class="table-scroll" style="max-height:380px;">
          <table id="ancTable">
            <thead>
              <tr>
                <th class="sortable" data-ak="ancient">先古</th>
                <th class="sortable" data-ak="relic">赐福遗物</th>
                <th class="num sortable" data-ak="offered">出现</th>
                <th class="num sortable" data-ak="picked">选择</th>
                <th class="num sortable" data-ak="pick_rate">抓率</th>
                <th class="num sortable" data-ak="win_rate">选后胜率</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
      <div>
        <h3>7.4 常规事件选项明细表</h3>
        <div class="controls">
          <input type="text" id="evSearch" placeholder="搜索事件名、选项名或 ID..." style="width:220px;"/>
          <label class="muted">最少出现：<select id="evMinEnc"><option value="0">全部</option><option value="20" selected>≥ 20</option><option value="50">≥ 50</option></select></label>
          <span class="muted" id="evCount"></span>
        </div>
        <div class="table-scroll" style="max-height:380px;">
          <table id="eventTable">
            <thead>
              <tr>
                <th class="sortable" data-ek="event">事件名称</th>
                <th class="sortable" data-ek="option">选项</th>
                <th class="num sortable" data-ek="offered">可选</th>
                <th class="num sortable" data-ek="picked">选择</th>
                <th class="num sortable" data-ek="pick_rate">选择率</th>
                <th class="num sortable" data-ek="win_rate">胜率</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
const DATASETS = {datasets_json};
let curMode = 'a0';

function fmtD(v) {{
  const cls = v > 0 ? 'pos' : (v < 0 ? 'neg' : 'neu');
  return `<span class="delta ${{cls}}">${{v > 0 ? '+' : ''}}${{v.toFixed(1)}}pp</span>`;
}}

let sortKey = 'pick_rate', sortAsc = false;
const tbody = document.querySelector('#cardTable tbody');
const searchEl = document.getElementById('search');
const minOffEl = document.getElementById('minOff');
const countEl = document.getElementById('rowCount');
const cardDeltaTh = document.getElementById('cardDeltaTh');

function renderCards() {{
  const CARDS = DATASETS[curMode].cards;
  cardDeltaTh.textContent = DATASETS[curMode].delta_label;
  const q = searchEl.value.trim().toLowerCase();
  const minOff = parseInt(minOffEl.value, 10) || 0;
  let rows = CARDS.filter(c => c.offered >= minOff && (!q || c.name.toLowerCase().includes(q) || c.id.toLowerCase().includes(q)));
  rows.sort((a, b) => {{
    const va = a[sortKey], vb = b[sortKey];
    return typeof va === 'string' ? (sortAsc ? va.localeCompare(vb) : vb.localeCompare(va)) : (sortAsc ? va - vb : vb - va);
  }});
  countEl.textContent = `[${{curMode.toUpperCase()}}] 显示 ${{rows.length}} / ${{CARDS.length}} 张卡牌`;
  tbody.innerHTML = rows.map(c => `<tr>
    <td title="${{c.id}}"><b>${{c.name}}</b></td>
    <td class="num">${{c.offered}}</td>
    <td class="num">${{c.picked}}</td>
    <td class="num"><b>${{c.pick_rate.toFixed(1)}}%</b></td>
    <td class="num">${{fmtD(c.pick_delta)}}</td>
    <td class="num">${{c.ep_picked}}</td>
    <td class="num"><b>${{c.win_rate.toFixed(1)}}%</b></td>
    <td class="num">${{fmtD(c.win_delta)}}</td>
    <td class="num">${{c.avg_floor.toFixed(1)}}</td>
    <td class="num">${{c.plays.toLocaleString()}}</td>
    <td class="num">${{c.play_rate.toFixed(1)}}%</td>
  </tr>`).join('');
}}

let rKey = 'ep_n', rAsc = false;
const rTbody = document.querySelector('#relicTable tbody');
const rSearch = document.getElementById('relicSearch');
const rMinEp = document.getElementById('relicMinEp');
const rCount = document.getElementById('relicCount');
function renderRelics() {{
  const RELICS = DATASETS[curMode].relics;
  const q = rSearch.value.trim().toLowerCase();
  const minEp = parseInt(rMinEp.value, 10) || 0;
  let rows = RELICS.filter(r => r.ep_n >= minEp && (!q || r.name.toLowerCase().includes(q) || r.id.toLowerCase().includes(q)));
  rows.sort((a, b) => {{
    const va = a[rKey], vb = b[rKey];
    return typeof va === 'string' ? (rAsc ? va.localeCompare(vb) : vb.localeCompare(va)) : (rAsc ? va - vb : vb - va);
  }});
  rCount.textContent = `[${{curMode.toUpperCase()}}] 显示 ${{rows.length}} / ${{RELICS.length}} 件遗物`;
  rTbody.innerHTML = rows.map(r => `<tr>
    <td title="${{r.id}}"><b>${{r.name}}</b></td>
    <td class="num">${{r.ep_n}}</td>
    <td class="num"><b>${{r.win_rate.toFixed(1)}}%</b></td>
    <td class="num">${{r.avg_floor.toFixed(1)}}</td>
    <td class="num">${{r.anc_off}}</td>
    <td class="num">${{r.anc_off ? r.anc_rate.toFixed(1) + '%' : '-'}}</td>
    <td class="num">${{r.shop_off}}</td>
    <td class="num">${{r.shop_off ? r.shop_rate.toFixed(1) + '%' : '-'}}</td>
  </tr>`).join('');
}}

let aKey = 'picked', aAsc = false;
const aTbody = document.querySelector('#ancTable tbody');
const aSearch = document.getElementById('ancSearch');
const aCount = document.getElementById('ancCount');
function renderAncients() {{
  const ANCIENTS = DATASETS[curMode].ancients;
  const q = aSearch.value.trim().toLowerCase();
  let rows = ANCIENTS.filter(a => !q || a.ancient.toLowerCase().includes(q) || a.relic.toLowerCase().includes(q) || a.relic_id.toLowerCase().includes(q));
  rows.sort((a, b) => {{
    const va = a[aKey], vb = b[aKey];
    return typeof va === 'string' ? (aAsc ? va.localeCompare(vb) : vb.localeCompare(va)) : (aAsc ? va - vb : vb - va);
  }});
  aCount.textContent = `[${{curMode.toUpperCase()}}] 显示 ${{rows.length}} 条`;
  aTbody.innerHTML = rows.map(a => `<tr>
    <td>${{a.ancient}}</td>
    <td title="${{a.relic_id}}"><b>${{a.relic}}</b></td>
    <td class="num">${{a.offered}}</td>
    <td class="num">${{a.picked}}</td>
    <td class="num"><b>${{a.pick_rate.toFixed(1)}}%</b></td>
    <td class="num">${{a.picked ? a.win_rate.toFixed(1) + '%' : '-'}}</td>
  </tr>`).join('');
}}

let eKey = 'offered', eAsc = false;
const eTbody = document.querySelector('#eventTable tbody');
const eSearch = document.getElementById('evSearch');
const eMinEnc = document.getElementById('evMinEnc');
const eCount = document.getElementById('evCount');
function renderEvents() {{
  const EVENTS = DATASETS[curMode].events;
  const q = eSearch.value.trim().toLowerCase();
  const minEnc = parseInt(eMinEnc.value, 10) || 0;
  let rows = EVENTS.filter(e => e.encounters >= minEnc && (!q || e.event.toLowerCase().includes(q) || e.option.toLowerCase().includes(q) || e.event_id.toLowerCase().includes(q)));
  rows.sort((a, b) => {{
    const va = a[eKey], vb = b[eKey];
    return typeof va === 'string' ? (eAsc ? va.localeCompare(vb) : vb.localeCompare(va)) : (eAsc ? va - vb : vb - va);
  }});
  eCount.textContent = `[${{curMode.toUpperCase()}}] 显示 ${{rows.length}} / ${{EVENTS.length}} 个选项`;
  eTbody.innerHTML = rows.map(e => `<tr>
    <td title="${{e.event_id}}"><b>${{e.event}}</b> <span class="muted">(${{e.encounters}}次)</span></td>
    <td title="${{e.opt_id}}">${{e.option}}</td>
    <td class="num">${{e.offered}}</td>
    <td class="num">${{e.picked}}</td>
    <td class="num"><b>${{e.pick_rate.toFixed(1)}}%</b></td>
    <td class="num">${{e.picked ? e.win_rate.toFixed(1) + '%' : '-'}}</td>
  </tr>`).join('');
}}

function renderAll() {{
  renderCards();
  renderRelics();
  renderAncients();
  renderEvents();
}}

document.querySelectorAll('#globalModeBar .mode-btn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    curMode = btn.dataset.mode;
    document.querySelectorAll('#globalModeBar .mode-btn').forEach(b => b.classList.remove('active', 'a8'));
    btn.classList.add('active');
    if (curMode === 'a8') btn.classList.add('a8');
    renderAll();
  }});
}});

document.querySelectorAll('#cardTable th.sortable').forEach(th => {{
  th.addEventListener('click', () => {{
    const k = th.dataset.k;
    if (sortKey === k) sortAsc = !sortAsc; else {{ sortKey = k; sortAsc = (k === 'name'); }}
    renderCards();
  }});
}});
searchEl.addEventListener('input', renderCards);
minOffEl.addEventListener('change', renderCards);

document.querySelectorAll('#relicTable th.sortable').forEach(th => {{
  th.addEventListener('click', () => {{
    const k = th.dataset.rk;
    if (rKey === k) rAsc = !rAsc; else {{ rKey = k; rAsc = (k === 'name'); }}
    renderRelics();
  }});
}});
rSearch.addEventListener('input', renderRelics);
rMinEp.addEventListener('change', renderRelics);

document.querySelectorAll('#ancTable th.sortable').forEach(th => {{
  th.addEventListener('click', () => {{
    const k = th.dataset.ak;
    if (aKey === k) aAsc = !aAsc; else {{ aKey = k; aAsc = (k === 'ancient' || k === 'relic'); }}
    renderAncients();
  }});
}});
aSearch.addEventListener('input', renderAncients);

document.querySelectorAll('#eventTable th.sortable').forEach(th => {{
  th.addEventListener('click', () => {{
    const k = th.dataset.ek;
    if (eKey === k) eAsc = !eAsc; else {{ eKey = k; eAsc = (k === 'event' || k === 'option'); }}
    renderEvents();
  }});
}});
eSearch.addEventListener('input', renderEvents);
eMinEnc.addEventListener('change', renderEvents);

renderAll();
</script>
</body>
</html>
"""


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    a0_tags = [
        ("rdt8m-5m-ema-greedy", False),
        ("rdt8m-15m-ema-greedy", False),
        ("rdt8m-20m-ema-greedy", False),
        ("rdt8m-30m-ema-greedy", False),
        ("rdt8m-40m-ema-greedy", False),
        ("rdt8m-40m-online-greedy", False),
        ("rdt8m-50m-ema-greedy", True),
        ("rdt8m-50m-online-greedy", False),
    ]
    a8_tags = [
        ("rdt8m-50m-a8-ema-greedy", True),
        ("rdt8m-50m-a8-online-greedy", False),
    ]
    evals = {}
    for t, rich in a0_tags:
        evals[t] = deep_trace_stats_dir(EVAL_A0_DIR, t, include_rich=rich)
    for t, rich in a8_tags:
        evals[t] = deep_trace_stats_dir(EVAL_A8_DIR, t, include_rich=rich)

    curve = load_training_curve_50m()
    data = {
        "evals": evals,
        "paired_ema_40_50": b30.paired_compare(evals["rdt8m-40m-ema-greedy"], evals["rdt8m-50m-ema-greedy"]),
        "paired_online_40_50": b30.paired_compare(evals["rdt8m-40m-online-greedy"], evals["rdt8m-50m-online-greedy"]),
        "paired_ema_a0_a8": b30.paired_compare(evals["rdt8m-50m-ema-greedy"], evals["rdt8m-50m-a8-ema-greedy"]),
        "paired_online_a0_a8": b30.paired_compare(evals["rdt8m-50m-online-greedy"], evals["rdt8m-50m-a8-online-greedy"]),
        "training_curve": curve,
    }
    html_str = build_html_50m(data)
    OUT_HTML.write_text(html_str, encoding="utf-8")
    compact = {
        "paired_ema_40_50": data["paired_ema_40_50"],
        "paired_online_40_50": data["paired_online_40_50"],
        "paired_ema_a0_a8": data["paired_ema_a0_a8"],
        "paired_online_a0_a8": data["paired_online_a0_a8"],
        "ascensions": curve["ascensions"],
        "evals": {k: {kk: vv for kk, vv in v.items() if kk != "ep_map"} for k, v in evals.items()},
    }
    OUT_JSON.write_text(json.dumps(compact, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {OUT_HTML} ({len(html_str):,} chars)")
    for t in (
        "rdt8m-40m-ema-greedy",
        "rdt8m-50m-ema-greedy",
        "rdt8m-40m-online-greedy",
        "rdt8m-50m-online-greedy",
        "rdt8m-50m-a8-ema-greedy",
        "rdt8m-50m-a8-online-greedy",
    ):
        s = evals[t]
        print(
            f"  {t}: {s['wins']}/{s['n']} ({s['win_rate']:.2f}%, CI [{s['ci_lo']:.2f}%, {s['ci_hi']:.2f}%]) "
            f"act2={s['act2']} act3={s['act3']} floor={s['mean_floor']}/{s['median_floor']} elites={s['elite_wins']}"
        )
    print("Paired EMA A0 40->50:", data["paired_ema_40_50"])
    print("Paired Online A0 40->50:", data["paired_online_40_50"])
    print("Paired EMA 50M A0->A8:", data["paired_ema_a0_a8"])
    print("Paired Online 50M A0->A8:", data["paired_online_a0_a8"])
    b40 = evals["rdt8m-40m-ema-greedy"]["behavior"]
    b50 = evals["rdt8m-50m-ema-greedy"]["behavior"]
    ba8 = evals["rdt8m-50m-a8-ema-greedy"]["behavior"]
    for k in (
        "rest_heal",
        "rest_smith",
        "potion_turn_rate",
        "potion_monster_rate",
        "potion_elite_rate",
        "potion_boss_rate",
        "elite_pick_rate",
        "card_pick_rate",
        "cut_before_strike",
        "strike_before_shake",
    ):
        print(f"  beh {k}: 40M_A0={b40[k]}% -> 50M_A0={b50[k]}% | 50M_A8={ba8[k]}%")
    for lbl, e in (("50M_A0", evals["rdt8m-50m-ema-greedy"]), ("50M_A8", evals["rdt8m-50m-a8-ema-greedy"])):
        r = e["rich"]
        print(f"  rich {lbl}: avg_relics={r['avg_relics_per_run']}, treasure_pick={r['treasure_pick_rate']}%, shop_relic_buy={r['shop_relic_buy_rate']}%, shop_visits={r['shop_visits']}")
        top_c = sorted([c for c in e["cards"] if c["offered"] >= 50], key=lambda c: -c["pick_rate"])[:5]
        print(f"    top_pick {lbl}: " + ", ".join(f"{c['name']}({c['pick_rate']}%, wr {c['win_rate_picked']}%)" for c in top_c))
        top_r = sorted([x for x in r["relics"] if not x["is_starter"] and x["ep_n"] >= 25], key=lambda x: -x["win_rate"])[:5]
        print(f"    top_relic_wr {lbl}: " + ", ".join(f"{x['name']}({x['win_rate']}%, n={x['ep_n']})" for x in top_r))
        top_a = sorted([x for x in r["ancient_choices"] if x["offered"] >= 20], key=lambda x: -x["pick_rate"])[:5]
        print(f"    top_anc {lbl}: " + ", ".join(f"{x['relic']}({x['pick_rate']}%, wr {x['win_rate']}%)" for x in top_a))


if __name__ == "__main__":
    main()
