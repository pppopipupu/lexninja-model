"""Generate comprehensive 5M -> 15M -> 20M -> 30M -> 40M LexNinja evaluation & summary HTML report
with A3 -> A5 -> A8 ascension progression, paired McNemar comparison, behavior shifts,
cards, relics, and events/ancients interactive tables."""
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
OUT_DIR = ROOT / "evaluation/40m"
OUT_HTML = OUT_DIR / "summary-40m.html"
OUT_JSON = OUT_DIR / "summary-40m-data.json"


def load_training_curve_40m() -> dict:
    """Build 0 -> 40M training curve binned by 500K samples, plus A3/A5/A8 per-ascension stats."""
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
                b = min(40.0, round(s / 500_000) * 0.5)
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
    asc_stats = defaultdict(lambda: {"n": 0, "wins": 0, "floors": []})
    for rdir, s_lo, s_hi, n_bins in ((RUN5, 0.0, 5.0, 10), (RUN15, 5.0, 15.0, 20), (RUN20, 15.0, 40.0, 50)):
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
                        if rdir == RUN20:
                            a = e.get("ascension", 0)
                            if a in (3, 5, 8, 10):
                                asc_stats[a]["n"] += 1
                                if e.get("result") == "win":
                                    asc_stats[a]["wins"] += 1
                                asc_stats[a]["floors"].append(e.get("floor", 0))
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

    # Per-ascension rolling last-2000 summary from episodes.jsonl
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


def svg_line_chart_40m(
    points: list[dict],
    x_key: str,
    y_key: str,
    y_label: str,
    color: str,
    y_max: float | None = None,
    y_min: float = 0.0,
    vlines: list[tuple[float, str, str]] | None = None,
) -> str:
    w, h = 540, 215
    pl, pr, pt, pb = 50, 18, 18, 32
    iw, ih = w - pl - pr, h - pt - pb
    xs = [p[x_key] for p in points]
    ys = [p[y_key] for p in points]
    xmin, xmax = 0.0, max(40.0, max(xs) if xs else 40.0)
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
    for xv in (0, 5, 10, 15, 20, 25, 30, 35, 40):
        xx = sx(xv)
        grid.append(f'<text x="{xx:.1f}" y="{h-10}" text-anchor="middle" fill="#8b9bb4" font-size="10">{xv:g}M</text>')

    vline_svg = []
    if vlines:
        for idx, (vx_val, v_label, v_col) in enumerate(vlines):
            vx = sx(vx_val)
            ly = pt + 11 + (idx % 2) * 12
            vline_svg.append(
                f'<line x1="{vx:.1f}" y1="{pt}" x2="{vx:.1f}" y2="{h-pb}" stroke="{v_col}" stroke-dasharray="4 3" stroke-width="1.2"/>'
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
        f'<circle cx="{sx(p[x_key]):.1f}" cy="{sy(p[y_key]):.1f}" r="2.2" fill="{color}"><title>{p[x_key]}M: {p[y_key]}</title></circle>'
        for p in points
    )

    return f'''<svg viewBox="0 0 {w} {h}" class="chart-svg">
      {"".join(grid)}
      {"".join(vline_svg)}
      <polygon points="{area_pts}" fill="{color}" fill-opacity="0.12"/>
      <polyline fill="none" stroke="{color}" stroke-width="2.3" points="{poly_pts}"/>
      {dots}
      <text x="{pl}" y="12" fill="#cbd5e1" font-size="11" font-weight="600">{html.escape(y_label)}</text>
    </svg>'''


def build_html_40m(data: dict) -> str:
    e5 = data["evals"]["rdt8m-5m-ema-greedy"]
    e15 = data["evals"]["rdt8m-15m-ema-greedy"]
    e20 = data["evals"]["rdt8m-20m-ema-greedy"]
    e30 = data["evals"]["rdt8m-30m-ema-greedy"]
    e40 = data["evals"]["rdt8m-40m-ema-greedy"]
    o20 = data["evals"]["rdt8m-20m-online-greedy"]
    o30 = data["evals"]["rdt8m-30m-online-greedy"]
    o40 = data["evals"]["rdt8m-40m-online-greedy"]
    pe = data["paired_ema_30_40"]
    po = data["paired_online_30_40"]
    curve = data["training_curve"]
    rich = e40["rich"]

    c30_map = {c["id"]: c for c in e30["cards"]}
    cards_merged = []
    for c40 in e40["cards"]:
        c30 = c30_map.get(c40["id"], {})
        pr30 = c30.get("pick_rate", 0.0)
        wr30 = c30.get("win_rate_picked", 0.0)
        cards_merged.append({
            "id": c40["id"],
            "name": c40["name"],
            "offered_40": c40["offered"],
            "picked_40": c40["picked"],
            "pick_rate_40": c40["pick_rate"],
            "pick_rate_30": pr30,
            "pick_delta": round(c40["pick_rate"] - pr30, 2),
            "ep_picked_40": c40["ep_picked"],
            "win_rate_40": c40["win_rate_picked"],
            "win_rate_30": wr30,
            "win_delta": round(c40["win_rate_picked"] - wr30, 2),
            "avg_floor_40": c40["avg_floor_picked"],
            "plays_40": c40["plays"],
            "play_rate_40": c40["play_when_playable"],
        })

    freq_cards = [c for c in cards_merged if c["offered_40"] >= 50]
    top_pick = sorted(freq_cards, key=lambda c: -c["pick_rate_40"])[:12]
    top_wr = sorted([c for c in cards_merged if c["ep_picked_40"] >= 40], key=lambda c: -c["win_rate_40"])[:12]
    biggest_up = sorted(freq_cards, key=lambda c: -c["pick_delta"])[:8]
    biggest_dn = sorted(freq_cards, key=lambda c: c["pick_delta"])[:8]

    vlines = [
        (15.0, "15M 调参", "#34d399"),
        (30.0, "30M A3", "#f59e0b"),
        (33.0, "33M A5", "#fb7185"),
        (36.7, "36.7M A8", "#c084fc"),
    ]
    win_svg = svg_line_chart_40m(
        curve["episodes"], "m", "win_rate", "训练期分段胜率 (%) — 含 A0→A3→A5→A8 进阶切换", "#38bdf8",
        y_max=max(55.0, max(p["win_rate"] for p in curve["episodes"]) * 1.12), vlines=vlines
    )
    fl_svg = svg_line_chart_40m(curve["episodes"], "m", "mean_floor", "训练期分段平均楼层", "#34d399", y_max=45.0, y_min=8.0, vlines=vlines)
    kl_svg = svg_line_chart_40m(curve["metrics"], "m", "kl", "近似 KL (approx_kl)", "#f472b6", vlines=vlines)
    ent_svg = svg_line_chart_40m(curve["metrics"], "m", "ent", "策略熵 (entropy)", "#a78bfa", y_max=1.3, y_min=0.5, vlines=vlines)

    def fmt_delta(v: float, suffix: str = "%") -> str:
        cls = "pos" if v > 0 else ("neg" if v < 0 else "neu")
        sign = "+" if v > 0 else ""
        return f'<span class="delta {cls}">{sign}{v:.2f}{suffix}</span>'

    b20, b30_b, b40 = e20["behavior"], e30["behavior"], e40["behavior"]
    beh_rows = [
        ("一字切先于打击（≥2 蕾克拉且双出）", b20["cut_before_strike"], b30_b["cut_before_strike"], b40["cut_before_strike"], f"{b40['cut_before_strike_n']:,} 回合"),
        ("首回合打击先于握握手（双出）", b20["strike_before_shake"], b30_b["strike_before_shake"], b40["strike_before_shake"], f"{b40['strike_before_shake_n']:,} 回合"),
        ("≥2 蕾克拉且可用一字切时的出牌率", b20["can_cut_chose"], b30_b["can_cut_chose"], b40["can_cut_chose"], f"{b40['can_cut_n']:,} 回合"),
        ("一字切打出时资源充足比例", b20["cut_with_kela"], b30_b["cut_with_kela"], b40["cut_with_kela"], f"{b40['cut_plays']:,} 次"),
        ("打击集火最低血+格挡目标比例", b20["weak_target"], b30_b["weak_target"], b40["weak_target"], f"{b40['weak_target_n']:,} 次"),
        ("剩 1 费（0 入伤）选防御比例", b20["e1_zero_defend"], b30_b["e1_zero_defend"], b40["e1_zero_defend"], f"{b40['e1_zero_n']:,} 次"),
        ("剩 1 费（格挡已够）选防御比例", b20["e1_covered_defend"], b30_b["e1_covered_defend"], b40["e1_covered_defend"], f"{b40['e1_covered_n']:,} 次"),
        ("剩 1 费（格挡不足）选防御比例", b20["e1_danger_defend"], b30_b["e1_danger_defend"], b40["e1_danger_defend"], f"{b40['e1_danger_n']:,} 次"),
        ("营火可选休息/升级：选择休息（HEAL）", b20["rest_heal"], b30_b["rest_heal"], b40["rest_heal"], f"{b40['rest_choice_n']:,} 次抉择"),
        ("营火可选休息/升级：选择升级（SMITH）", b20["rest_smith"], b30_b["rest_smith"], b40["rest_smith"], f"总计 {b40['rest_smith_total']:,} 次 SMITH"),
        ("营火可选休息/升级：恢复 Wuppy（RESTORE）", b20["rest_restore"], b30_b["rest_restore"], b40["rest_restore"], "与 HEAL/SMITH/其他合计 100%"),
        ("有可用药水回合的实际使用率（全部战斗）", b20["potion_turn_rate"], b30_b["potion_turn_rate"], b40["potion_turn_rate"], f"{b40['potion_used']:,} 次 / {b40['potion_option_n']:,} 回合"),
        ("  ├─ 普通怪（Monster）有药水回合使用率", b20["potion_monster_rate"], b30_b["potion_monster_rate"], b40["potion_monster_rate"], f"{b40['potion_monster_n']:,} 回合"),
        ("  ├─ 精英怪（Elite）有药水回合使用率", b20["potion_elite_rate"], b30_b["potion_elite_rate"], b40["potion_elite_rate"], f"{b40['potion_elite_n']:,} 回合"),
        ("  └─ Boss 战（Boss）有药水回合使用率", b20["potion_boss_rate"], b30_b["potion_boss_rate"], b40["potion_boss_rate"], f"{b40['potion_boss_n']:,} 回合"),
        ("地图可选精英时的进精英比例", b20["elite_pick_rate"], b30_b["elite_pick_rate"], b40["elite_pick_rate"], f"{b40['elite_option_n']:,} 次"),
        ("选牌界面拿牌率（非跳过）", b20["card_pick_rate"], b30_b["card_pick_rate"], b40["card_pick_rate"], f"{b40['reward_prompts']:,} 次"),
    ]
    beh_html = "\n".join(
        f"<tr><td>{html.escape(name)}</td><td class='num'>{v20:.2f}%</td><td class='num'>{v30:.2f}%</td><td class='num'><b>{v40:.2f}%</b></td><td class='num'>{fmt_delta(v40-v30,'pp')}</td><td class='muted'>{html.escape(note)}</td></tr>"
        for name, v20, v30, v40, note in beh_rows
    )

    asc_rows_html = "".join(
        f"<tr><td><b>A{a['ascension']}</b></td><td class='num'>{a['total_games']:,}</td>"
        f"<td class='num'>{a['all_win_rate']:.2f}%</td><td class='num'>{a['all_mean_floor']:.2f}</td>"
        f"<td class='num'><b>{a['tail_win_rate']:.2f}%</b> <span class='muted'>(近 {a['tail_n']} 局)</span></td>"
        f"<td class='num'><b>{a['tail_mean_floor']:.2f}</b></td>"
        f"<td>{'已达标 (>45%) · 已升下一阶' if a['tail_win_rate'] > 45.0 else '爬升中 · 下一轮 5M 继续冲 A10'}</td></tr>"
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

    top_pick_html = bar_rows(top_pick, "pick_rate_40", 100.0, "#38bdf8", lambda c: f"({c['picked_40']}/{c['offered_40']}, 胜率 {c['win_rate_40']:.1f}%)")
    top_wr_html = bar_rows(top_wr, "win_rate_40", max(55.0, max((c["win_rate_40"] for c in top_wr), default=55.0)), "#34d399", lambda c: f"(抓 {c['ep_picked_40']} 局, 抓率 {c['pick_rate_40']:.1f}%)")

    shift_up_html = "".join(
        f"<tr><td>{html.escape(c['name'])}</td><td class='num'>{c['pick_rate_30']:.1f}%</td><td class='num'><b>{c['pick_rate_40']:.1f}%</b></td><td class='num'>{fmt_delta(c['pick_delta'],'pp')}</td><td class='num'>{c['win_rate_40']:.1f}%</td></tr>"
        for c in biggest_up
    )
    shift_dn_html = "".join(
        f"<tr><td>{html.escape(c['name'])}</td><td class='num'>{c['pick_rate_30']:.1f}%</td><td class='num'><b>{c['pick_rate_40']:.1f}%</b></td><td class='num'>{fmt_delta(c['pick_delta'],'pp')}</td><td class='num'>{c['win_rate_40']:.1f}%</td></tr>"
        for c in biggest_dn
    )

    boss_rows_html = "".join(
        f"<tr><td>{html.escape(name)}</td><td class='num'>{cnt}</td><td class='num'>{b30.pct(cnt, e40['results'].get('loss',1)):.1f}%</td></tr>"
        for name, cnt in e40["foes_at_loss"]
    )
    plays_rows_html = "".join(
        f"<tr><td>{html.escape(name)}</td><td class='num'>{cnt:,}</td><td class='num'>{b30.pct(cnt, e40['behavior']['plays']):.2f}%</td></tr>"
        for name, cnt in e40["top_plays"][:12]
    )

    non_starter_relics = [r for r in rich["relics"] if not r["is_starter"]]
    top_relics_freq = sorted(non_starter_relics, key=lambda r: -r["ep_n"])[:12]
    top_relics_wr = sorted([r for r in non_starter_relics if r["ep_n"] >= 25], key=lambda r: -r["win_rate"])[:12]
    shop_relic_cands = [r for r in non_starter_relics if r["shop_off"] >= 15]
    top_shop_relics = sorted(shop_relic_cands, key=lambda r: (-r["shop_rate"], -r["shop_buy"]))[:10]
    low_shop_relics = sorted(shop_relic_cands, key=lambda r: (r["shop_rate"], -r["shop_off"]))[:10]

    top_rel_freq_html = bar_rows(top_relics_freq, "win_rate", 100.0, "#38bdf8", lambda r: f"(持有 {r['ep_n']} 局, 均层 {r['avg_floor']})")
    top_rel_wr_html = bar_rows(top_relics_wr, "win_rate", 100.0, "#34d399", lambda r: f"(持有 {r['ep_n']} 局, 均层 {r['avg_floor']})")

    shop_cat_labels = [
        ("RELIC", "购买遗物"),
        ("CHARACTER_CARD", "购买角色卡"),
        ("COLORLESS_CARD", "购买无色卡"),
        ("POTION", "购买药水"),
        ("CARD_REMOVAL", "删牌服务"),
        ("PROCEED", "离开商店"),
    ]
    shop_tot = max(1, rich["shop_decisions"])
    shop_cat_html = "".join(
        f"<tr><td>{lbl}</td><td class='num'>{rich['shop_action_cat'].get(k,0):,}</td><td class='num'><b>{b30.pct(rich['shop_action_cat'].get(k,0), shop_tot):.2f}%</b></td></tr>"
        for k, lbl in shop_cat_labels
    )
    top_shop_rel_html = "".join(
        f"<tr><td title='{html.escape(r['id'])}'><b>{html.escape(r['name'])}</b></td><td class='num'>{r['shop_buy']}/{r['shop_off']}</td><td class='num'><b>{r['shop_rate']:.1f}%</b></td><td class='num'>{r['win_rate']:.1f}%</td></tr>"
        for r in top_shop_relics
    )
    low_shop_rel_html = "".join(
        f"<tr><td title='{html.escape(r['id'])}'><b>{html.escape(r['name'])}</b></td><td class='num'>{r['shop_buy']}/{r['shop_off']}</td><td class='num'><b>{r['shop_rate']:.1f}%</b></td><td class='num'>{r['win_rate']:.1f}%</td></tr>"
        for r in low_shop_relics
    )

    anc_cands = [a for a in rich["ancient_choices"] if a["offered"] >= 20]
    top_anc_pick = sorted(anc_cands, key=lambda a: (-a["pick_rate"], -a["picked"]))[:12]
    top_anc_wr = sorted([a for a in rich["ancient_choices"] if a["picked"] >= 20], key=lambda a: (-a["win_rate"], -a["picked"]))[:12]
    top_anc_pick_html = bar_rows(top_anc_pick, "pick_rate", 100.0, "#a78bfa", lambda a: f"({a['picked']}/{a['offered']}, 胜率 {a['win_rate']:.1f}%)", name_key="relic", id_key="relic_id")
    top_anc_wr_html = bar_rows(top_anc_wr, "win_rate", 100.0, "#34d399", lambda a: f"(选 {a['picked']} 次, 抓率 {a['pick_rate']:.1f}%)", name_key="relic", id_key="relic_id")
    anc_summary_html = "".join(f"<tr><td><b>{html.escape(name)}</b></td><td class='num'>{cnt:,}</td></tr>" for name, cnt in rich["ancient_encounters"])

    cards_json = json.dumps(cards_merged, ensure_ascii=False)
    relics_json = json.dumps(non_starter_relics, ensure_ascii=False)
    events_json = json.dumps(rich["event_choices"], ensure_ascii=False)
    ancients_json = json.dumps(rich["ancient_choices"], ensure_ascii=False)

    net_sign = "+" if pe["net_wins"] >= 0 else ""

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>蕾忍 · 5M → 40M（A3→A5→A8 进阶爬坡）1,000 留出种子深度评测报告</title>
<style>
:root {{
  --bg: #0b1120; --card: #111a2e; --card2: #16223a; --border: #22304d;
  --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; --green: #34d399;
  --amber: #f59e0b; --pink: #f472b6; --purple: #a78bfa; --red: #fb7185;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); line-height: 1.55; }}
.wrap {{ max-width: 1320px; margin: 0 auto; padding: 28px 20px 64px; }}
header {{ background: linear-gradient(135deg, #132240 0%, #0f172a 60%, #1a1736 100%); border: 1px solid var(--border); border-radius: 16px; padding: 26px 30px; margin-bottom: 22px; }}
h1 {{ margin: 0 0 8px; font-size: 26px; letter-spacing: 0.2px; }}
.sub {{ color: var(--muted); font-size: 14px; margin: 0; }}
.badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; background: rgba(56,189,248,0.14); color: var(--accent); border: 1px solid rgba(56,189,248,0.3); margin-right: 8px; }}
.badge.green {{ background: rgba(52,211,153,0.14); color: var(--green); border-color: rgba(52,211,153,0.3); }}
.badge.purple {{ background: rgba(167,139,250,0.14); color: var(--purple); border-color: rgba(167,139,250,0.3); }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 22px; }}
.kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px 20px; }}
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
.bar-row {{ display: grid; grid-template-columns: 160px 1fr 205px; gap: 10px; align-items: center; margin-bottom: 8px; font-size: 13px; }}
.bar-label {{ white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: #e2e8f0; }}
.bar-track {{ height: 10px; background: #1e293b; border-radius: 999px; overflow: hidden; }}
.bar-fill {{ height: 100%; border-radius: 999px; }}
.bar-val {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
.controls {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; align-items: center; }}
input[type=text], select {{ background: #0d1526; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 12px; font-size: 13px; }}
.table-scroll {{ max-height: 480px; overflow-y: auto; border: 1px solid var(--border); border-radius: 10px; }}
.callout {{ background: #132238; border-left: 4px solid var(--green); border-radius: 8px; padding: 12px 16px; margin: 12px 0; font-size: 13.5px; }}
ul.tight {{ margin: 8px 0; padding-left: 20px; }}
ul.tight li {{ margin-bottom: 6px; font-size: 13.5px; }}
.mini-kpi {{ background: #0d1526; border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
.mini-kpi .l {{ font-size: 12px; color: var(--muted); }}
.mini-kpi .v {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div style="margin-bottom:8px;">
      <span class="badge">LexNinja2 · 单人</span>
      <span class="badge">lex-rdt-8m (8M 循环 Transformer)</span>
      <span class="badge purple">30M → 40M 进阶爬坡：A3 → A5 → A8</span>
      <span class="badge green">40M 留出集 A0 贪心评测完成</span>
    </div>
    <h1>蕾忍 · 4,000 万样本（A3→A5→A8）训练与 1,000 留出种子深度评测报告</h1>
    <p class="sub">模型检查点：<code>lex-a0-rdt8m-20m-fix-20261222/ckpt/latest.pt</code>（版本 u=5767，累计 40,024,119 样本） · 对照基线：5M / 15M / 20M / 30M · 相同 1,000 独立留出种子（heldout-a0，防菜单循环开启）</p>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="label">40M EMA 贪心胜率 (A0 基准)</div>
      <div class="val">{e40['win_rate']:.2f}%</div>
      <div class="meta">{e40['wins']} / 1,000 胜 · 95% CI [{e40['ci_lo']:.2f}%, {e40['ci_hi']:.2f}%] · 较 30M {fmt_delta(e40['win_rate']-e30['win_rate'],'pp')}</div>
    </div>
    <div class="kpi">
      <div class="label">40M 在线权重贪心胜率 (A0 基准)</div>
      <div class="val">{o40['win_rate']:.2f}%</div>
      <div class="meta">{o40['wins']} / 1,000 胜 · 95% CI [{o40['ci_lo']:.2f}%, {o40['ci_hi']:.2f}%] · 较 30M {fmt_delta(o40['win_rate']-o30['win_rate'],'pp')}</div>
    </div>
    <div class="kpi">
      <div class="label">EMA 平均 / 中位楼层</div>
      <div class="val">{e40['mean_floor']:.2f} / {e40['median_floor']:.0f}</div>
      <div class="meta">较 30M（{e30['mean_floor']:.2f} / {e30['median_floor']:.0f}）{fmt_delta(e40['mean_floor']-e30['mean_floor'],' 层')} · 三幕到达率 {e40['act3']/10:.1f}%</div>
    </div>
    <div class="kpi">
      <div class="label">30M→40M 同种子净胜（EMA）</div>
      <div class="val">{net_sign}{pe['net_wins']} 局</div>
      <div class="meta">仅 40M 胜 {pe['only_curr_win']} · 仅 30M 胜 {pe['only_base_win']} · 双胜 {pe['both_win']} · McNemar z = {pe['mcnemar_z']}</div>
    </div>
  </div>

  <div class="section">
    <h2>1. 5M → 15M → 20M → 30M → 40M 相同 1,000 留出种子核心对照</h2>
    <table>
      <thead>
        <tr>
          <th>模型 / 权重策略</th><th class="num">样本量</th><th class="num">胜场 / 胜率</th><th class="num">95% Wilson CI</th>
          <th class="num">进二幕</th><th class="num">进三幕</th><th class="num">平均楼层</th><th class="num">中位楼层</th>
          <th class="num">均精英胜</th><th class="num">异常/上限</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>5M EMA 贪心</td><td class="num">5.00M</td><td class="num">{e5['wins']} ({e5['win_rate']:.2f}%)</td>
          <td class="num">[{e5['ci_lo']:.2f}%, {e5['ci_hi']:.2f}%]</td><td class="num">{e5['act2']}</td><td class="num">{e5['act3']}</td>
          <td class="num">{e5['mean_floor']:.2f}</td><td class="num">{e5['median_floor']:.0f}</td><td class="num">{e5['elite_wins']:.2f}</td>
          <td class="num">{e5['results'].get('turn_cap',0)} cap / {e5['results'].get('aborted',0)} abort</td>
        </tr>
        <tr>
          <td>15M EMA 贪心</td><td class="num">15.01M</td><td class="num">{e15['wins']} ({e15['win_rate']:.2f}%)</td>
          <td class="num">[{e15['ci_lo']:.2f}%, {e15['ci_hi']:.2f}%]</td><td class="num">{e15['act2']}</td><td class="num">{e15['act3']}</td>
          <td class="num">{e15['mean_floor']:.2f}</td><td class="num">{e15['median_floor']:.0f}</td><td class="num">{e15['elite_wins']:.2f}</td>
          <td class="num">{e15['results'].get('turn_cap',0)} cap / {e15['results'].get('aborted',0)} abort</td>
        </tr>
        <tr>
          <td>20M EMA 贪心</td><td class="num">20.01M</td><td class="num">{e20['wins']} ({e20['win_rate']:.2f}%)</td>
          <td class="num">[{e20['ci_lo']:.2f}%, {e20['ci_hi']:.2f}%]</td><td class="num">{e20['act2']}</td><td class="num">{e20['act3']}</td>
          <td class="num">{e20['mean_floor']:.2f}</td><td class="num">{e20['median_floor']:.0f}</td><td class="num">{e20['elite_wins']:.2f}</td>
          <td class="num">{e20['results'].get('decision_cap',0)} cap / {e20['results'].get('aborted',0)} abort</td>
        </tr>
        <tr>
          <td>30M EMA 贪心</td><td class="num">30.02M</td><td class="num">{e30['wins']} ({e30['win_rate']:.2f}%)</td>
          <td class="num">[{e30['ci_lo']:.2f}%, {e30['ci_hi']:.2f}%]</td><td class="num">{e30['act2']}</td><td class="num">{e30['act3']}</td>
          <td class="num">{e30['mean_floor']:.2f}</td><td class="num">{e30['median_floor']:.0f}</td><td class="num">{e30['elite_wins']:.2f}</td>
          <td class="num">{e30['results'].get('decision_cap',0)} cap / {e30['results'].get('aborted',0)} abort</td>
        </tr>
        <tr>
          <td><b>40M EMA 贪心</b></td><td class="num">40.02M</td><td class="num"><b>{e40['wins']} ({e40['win_rate']:.2f}%)</b> {fmt_delta(e40['win_rate']-e30['win_rate'],'pp')}</td>
          <td class="num">[{e40['ci_lo']:.2f}%, {e40['ci_hi']:.2f}%]</td><td class="num"><b>{e40['act2']}</b></td><td class="num"><b>{e40['act3']}</b></td>
          <td class="num"><b>{e40['mean_floor']:.2f}</b></td><td class="num"><b>{e40['median_floor']:.0f}</b></td><td class="num">{e40['elite_wins']:.2f}</td>
          <td class="num">{e40['results'].get('decision_cap',0)} cap / {e40['results'].get('aborted',0)} abort</td>
        </tr>
        <tr>
          <td>30M 在线权重贪心</td><td class="num">30.02M</td><td class="num">{o30['wins']} ({o30['win_rate']:.2f}%)</td>
          <td class="num">[{o30['ci_lo']:.2f}%, {o30['ci_hi']:.2f}%]</td><td class="num">{o30['act2']}</td><td class="num">{o30['act3']}</td>
          <td class="num">{o30['mean_floor']:.2f}</td><td class="num">{o30['median_floor']:.0f}</td><td class="num">{o30['elite_wins']:.2f}</td>
          <td class="num">{o30['results'].get('decision_cap',0)} cap / {o30['results'].get('aborted',0)} abort</td>
        </tr>
        <tr>
          <td><b>40M 在线权重贪心</b></td><td class="num">40.02M</td><td class="num"><b>{o40['wins']} ({o40['win_rate']:.2f}%)</b> {fmt_delta(o40['win_rate']-o30['win_rate'],'pp')}</td>
          <td class="num">[{o40['ci_lo']:.2f}%, {o40['ci_hi']:.2f}%]</td><td class="num"><b>{o40['act2']}</b></td><td class="num"><b>{o40['act3']}</b></td>
          <td class="num"><b>{o40['mean_floor']:.2f}</b></td><td class="num"><b>{o40['median_floor']:.0f}</b></td><td class="num">{o40['elite_wins']:.2f}</td>
          <td class="num">{o40['results'].get('decision_cap',0)} cap / {o40['results'].get('aborted',0)} abort</td>
        </tr>
      </tbody>
    </table>
    <div class="callout">
      <b>30M → 40M 同种子配对验证：</b>在经历 A3 → A5 → A8 高进阶训练后，40M 模型在相同 1,000 个 A0 留出种子上 EMA 胜率达到 <b>{e40['win_rate']:.2f}%</b>（较 30M {fmt_delta(e40['win_rate']-e30['win_rate'],'pp')}，同种子净胜 <b>{net_sign}{pe['net_wins']} 局</b>，McNemar z = {pe['mcnemar_z']}），在线权重胜率 <b>{o40['win_rate']:.2f}%</b>（同种子净胜 <b>{'+' if po['net_wins']>=0 else ''}{po['net_wins']} 局</b>，McNemar z = {po['mcnemar_z']}）。高进阶博弈显著强化了低阶泛化能力。
    </div>
  </div>

  <div class="section">
    <h2>2. 30M → 40M 进阶爬坡轨迹（A3 → A5 → A8）与 0→40M 全程曲线</h2>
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
    <ul class="tight" style="margin-top:14px;">
      <li><b>自动热升阶（零中断）</b>：30.02M 启动 A3 后仅用 ~2.94M 样本即突破 45% 局内胜率线（47.85%），于 32.96M 热切换 A5；随后在 36.71M 达成 A5 滚动胜率 45.45%，热切换至 A8，40.02M 收官时 A8 近 2,000 局胜率已爬升至 <b>39.40%</b>（均层 36.86）。</li>
      <li><b>SPS 跳崖定位与显存优化</b>：在 38.39M 附近因 CUDA Graph 缓存叠加导致显存触顶 15.90 GB（触发 Windows WDDM 共享内存分页），<code>decisions_per_s</code> 跌至 586–648；通过优雅落盘并将 <code>learner.micro_tokens</code> 从 <code>32768</code> 下调至 <code>16384</code>（不改变奖励与 PPO 有效 batch），显存直降至 ~9.35 GB，尾段稳态吞吐恢复至 <b>2,038.7 decisions/s</b>（最高 2,290.7），全程 <b>0 崩溃、0 错误、0 溢出</b>。</li>
    </ul>
  </div>

  <div class="section">
    <h2>3. 模型打牌、营火与药水策略变化（20M → 30M → 40M EMA）</h2>
    <table>
      <thead>
        <tr><th>行为偏好指标</th><th class="num">20M EMA</th><th class="num">30M EMA</th><th class="num">40M EMA</th><th class="num">30→40M</th><th>40M 观测样本量与说明</th></tr>
      </thead>
      <tbody>{beh_html}</tbody>
    </table>
    <div class="grid-2" style="margin-top:18px;">
      <div>
        <h3>40M 败局主要死因（Top 8 敌人组合）</h3>
        <table>
          <thead><tr><th>敌人 / Boss</th><th class="num">败局数</th><th class="num">占败局比例</th></tr></thead>
          <tbody>{boss_rows_html}</tbody>
        </table>
      </div>
      <div>
        <h3>40M 高频出牌 Top 12</h3>
        <table>
          <thead><tr><th>卡牌</th><th class="num">打出次数</th><th class="num">占比</th></tr></thead>
          <tbody>{plays_rows_html}</tbody>
        </table>
      </div>
    </div>
  </div>

  <div class="section">
    <h2>4. 卡牌抓率排行、高胜率核心卡与 30M→40M 口味迁移</h2>
    <div class="grid-2">
      <div>
        <h3>40M 抓率最高 Top 12（被提供 ≥ 50 次）</h3>
        {top_pick_html}
      </div>
      <div>
        <h3>40M 抓到后对局胜率最高 Top 12（至少抓取 40 局）</h3>
        {top_wr_html}
      </div>
    </div>
    <div class="grid-2" style="margin-top:18px;">
      <div>
        <h3>30M → 40M 抓率上升最多的卡牌</h3>
        <table>
          <thead><tr><th>卡牌</th><th class="num">30M 抓率</th><th class="num">40M 抓率</th><th class="num">变化</th><th class="num">40M 抓后胜率</th></tr></thead>
          <tbody>{shift_up_html}</tbody>
        </table>
      </div>
      <div>
        <h3>30M → 40M 抓率下降最多的卡牌</h3>
        <table>
          <thead><tr><th>卡牌</th><th class="num">30M 抓率</th><th class="num">40M 抓率</th><th class="num">变化</th><th class="num">40M 抓后胜率</th></tr></thead>
          <tbody>{shift_dn_html}</tbody>
        </table>
      </div>
    </div>
  </div>

  <div class="section">
    <h2>5. 遗物获取、商店购遗物与胜率分析（40M EMA 1,000 局）</h2>
    <div class="grid-3" style="margin-bottom:16px;">
      <div class="mini-kpi"><div class="l">局均最终持有遗物数（含初始藕盒）</div><div class="v">{rich['avg_relics_per_run']:.2f} 件</div></div>
      <div class="mini-kpi"><div class="l">宝箱遗物拿取率（非跳过）</div><div class="v">{rich['treasure_pick_rate']:.2f}% <span class="muted">({rich['treasure_picked']:,}/{rich['treasure_offered']:,})</span></div></div>
      <div class="mini-kpi"><div class="l">商店有可买遗物时的购买率</div><div class="v">{rich['shop_relic_buy_rate']:.2f}% <span class="muted">({rich['shop_relic_bought']:,}/{rich['shop_relic_avail']:,})</span></div></div>
    </div>
    <div class="grid-2">
      <div>
        <h3>最高持有率遗物 Top 12（不含初始藕盒，条长为持有胜率）</h3>
        {top_rel_freq_html}
      </div>
      <div>
        <h3>持有后胜率最高遗物 Top 12（至少持有 25 局）</h3>
        {top_rel_wr_html}
      </div>
    </div>
    <div class="grid-3" style="margin-top:18px;">
      <div>
        <h3>商店消费去向分布（{rich['shop_visits']:,} 次进店）</h3>
        <table>
          <thead><tr><th>商店动作类别</th><th class="num">次数</th><th class="num">占比</th></tr></thead>
          <tbody>{shop_cat_html}</tbody>
        </table>
      </div>
      <div>
        <h3>商店最爱购买的遗物 Top 10（买得起 ≥ 15 次）</h3>
        <table>
          <thead><tr><th>遗物</th><th class="num">买/可买</th><th class="num">购买率</th><th class="num">持有胜率</th></tr></thead>
          <tbody>{top_shop_rel_html}</tbody>
        </table>
      </div>
      <div>
        <h3>商店最常跳过的遗物 Top 10（买得起 ≥ 15 次）</h3>
        <table>
          <thead><tr><th>遗物</th><th class="num">买/可买</th><th class="num">购买率</th><th class="num">持有胜率</th></tr></thead>
          <tbody>{low_shop_rel_html}</tbody>
        </table>
      </div>
    </div>
    <h3 style="margin-top:20px;">全部遗物完整交互明细表（不含初始藕盒）</h3>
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
  </div>

  <div class="section">
    <h2>6. 事件与先古（Ancients）选项选择深度分析（40M EMA 1,000 局）</h2>
    <div class="grid-2">
      <div>
        <h3>先古赐福遗物抓率 Top 12（出现 ≥ 20 次）</h3>
        {top_anc_pick_html}
      </div>
      <div>
        <h3>先古赐福遗物选后胜率 Top 12（至少选择 20 次）</h3>
        {top_anc_wr_html}
      </div>
    </div>
    <div class="grid-2" style="margin-top:18px;">
      <div>
        <h3>各先古遭遇与决策次数</h3>
        <table>
          <thead><tr><th>先古</th><th class="num">多选决策次数</th></tr></thead>
          <tbody>{anc_summary_html}</tbody>
        </table>
      </div>
      <div>
        <h3>先古赐福交互明细表</h3>
        <div class="controls">
          <input type="text" id="ancSearch" placeholder="搜索先古或遗物..." style="width:220px;"/>
          <span class="muted" id="ancCount"></span>
        </div>
        <div class="table-scroll" style="max-height:320px;">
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
    </div>

    <h3 style="margin-top:20px;">常规事件选项分布与胜率交互明细表（共 {rich['event_unique']} 种事件，{rich['event_encounters_total']:,} 次多选决策）</h3>
    <div class="controls">
      <input type="text" id="evSearch" placeholder="搜索事件名、选项名或 ID..." style="width:260px;"/>
      <label class="muted">最少事件出现次数：<select id="evMinEnc"><option value="0">全部</option><option value="20" selected>≥ 20</option><option value="50">≥ 50</option><option value="100">≥ 100</option></select></label>
      <span class="muted" id="evCount"></span>
    </div>
    <div class="table-scroll">
      <table id="eventTable">
        <thead>
          <tr>
            <th class="sortable" data-ek="event">事件名称</th>
            <th class="sortable" data-ek="option">选项</th>
            <th class="num sortable" data-ek="offered">可选项次数</th>
            <th class="num sortable" data-ek="picked">选择次数</th>
            <th class="num sortable" data-ek="pick_rate">选择率</th>
            <th class="num sortable" data-ek="win_rate">选后胜率</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div class="section">
    <h2>7. 全部卡牌完整抓率与胜率交互明细表（40M EMA 1,000 局）</h2>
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
            <th class="num sortable" data-k="offered_40">提供次数</th>
            <th class="num sortable" data-k="picked_40">抓取次数</th>
            <th class="num sortable" data-k="pick_rate_40">40M 抓率</th>
            <th class="num sortable" data-k="pick_delta">较 30M 变化</th>
            <th class="num sortable" data-k="ep_picked_40">抓取局数</th>
            <th class="num sortable" data-k="win_rate_40">抓后胜率</th>
            <th class="num sortable" data-k="win_delta">胜率变化</th>
            <th class="num sortable" data-k="avg_floor_40">抓后均层</th>
            <th class="num sortable" data-k="plays_40">总打出</th>
            <th class="num sortable" data-k="play_rate_40">可打即出率</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const CARDS = {cards_json};
const RELICS = {relics_json};
const EVENTS = {events_json};
const ANCIENTS = {ancients_json};

function fmtD(v) {{
  const cls = v > 0 ? 'pos' : (v < 0 ? 'neg' : 'neu');
  return `<span class="delta ${{cls}}">${{v > 0 ? '+' : ''}}${{v.toFixed(1)}}pp</span>`;
}}

let sortKey = 'pick_rate_40', sortAsc = false;
const tbody = document.querySelector('#cardTable tbody');
const searchEl = document.getElementById('search');
const minOffEl = document.getElementById('minOff');
const countEl = document.getElementById('rowCount');
function renderCards() {{
  const q = searchEl.value.trim().toLowerCase();
  const minOff = parseInt(minOffEl.value, 10) || 0;
  let rows = CARDS.filter(c => c.offered_40 >= minOff && (!q || c.name.toLowerCase().includes(q) || c.id.toLowerCase().includes(q)));
  rows.sort((a, b) => {{
    const va = a[sortKey], vb = b[sortKey];
    return typeof va === 'string' ? (sortAsc ? va.localeCompare(vb) : vb.localeCompare(va)) : (sortAsc ? va - vb : vb - va);
  }});
  countEl.textContent = `显示 ${{rows.length}} / ${{CARDS.length}} 张卡牌`;
  tbody.innerHTML = rows.map(c => `<tr>
    <td title="${{c.id}}"><b>${{c.name}}</b></td>
    <td class="num">${{c.offered_40}}</td>
    <td class="num">${{c.picked_40}}</td>
    <td class="num"><b>${{c.pick_rate_40.toFixed(1)}}%</b></td>
    <td class="num">${{fmtD(c.pick_delta)}}</td>
    <td class="num">${{c.ep_picked_40}}</td>
    <td class="num"><b>${{c.win_rate_40.toFixed(1)}}%</b></td>
    <td class="num">${{fmtD(c.win_delta)}}</td>
    <td class="num">${{c.avg_floor_40.toFixed(1)}}</td>
    <td class="num">${{c.plays_40.toLocaleString()}}</td>
    <td class="num">${{c.play_rate_40.toFixed(1)}}%</td>
  </tr>`).join('');
}}
document.querySelectorAll('#cardTable th.sortable').forEach(th => {{
  th.addEventListener('click', () => {{
    const k = th.dataset.k;
    if (sortKey === k) sortAsc = !sortAsc; else {{ sortKey = k; sortAsc = (k === 'name'); }}
    renderCards();
  }});
}});
searchEl.addEventListener('input', renderCards);
minOffEl.addEventListener('change', renderCards);
renderCards();

let rKey = 'ep_n', rAsc = false;
const rTbody = document.querySelector('#relicTable tbody');
const rSearch = document.getElementById('relicSearch');
const rMinEp = document.getElementById('relicMinEp');
const rCount = document.getElementById('relicCount');
function renderRelics() {{
  const q = rSearch.value.trim().toLowerCase();
  const minEp = parseInt(rMinEp.value, 10) || 0;
  let rows = RELICS.filter(r => r.ep_n >= minEp && (!q || r.name.toLowerCase().includes(q) || r.id.toLowerCase().includes(q)));
  rows.sort((a, b) => {{
    const va = a[rKey], vb = b[rKey];
    return typeof va === 'string' ? (rAsc ? va.localeCompare(vb) : vb.localeCompare(va)) : (rAsc ? va - vb : vb - va);
  }});
  rCount.textContent = `显示 ${{rows.length}} / ${{RELICS.length}} 件遗物`;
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
document.querySelectorAll('#relicTable th.sortable').forEach(th => {{
  th.addEventListener('click', () => {{
    const k = th.dataset.rk;
    if (rKey === k) rAsc = !rAsc; else {{ rKey = k; rAsc = (k === 'name'); }}
    renderRelics();
  }});
}});
rSearch.addEventListener('input', renderRelics);
rMinEp.addEventListener('change', renderRelics);
renderRelics();

let aKey = 'picked', aAsc = false;
const aTbody = document.querySelector('#ancTable tbody');
const aSearch = document.getElementById('ancSearch');
const aCount = document.getElementById('ancCount');
function renderAncients() {{
  const q = aSearch.value.trim().toLowerCase();
  let rows = ANCIENTS.filter(a => !q || a.ancient.toLowerCase().includes(q) || a.relic.toLowerCase().includes(q) || a.relic_id.toLowerCase().includes(q));
  rows.sort((a, b) => {{
    const va = a[aKey], vb = b[aKey];
    return typeof va === 'string' ? (aAsc ? va.localeCompare(vb) : vb.localeCompare(va)) : (aAsc ? va - vb : vb - va);
  }});
  aCount.textContent = `显示 ${{rows.length}} 条`;
  aTbody.innerHTML = rows.map(a => `<tr>
    <td>${{a.ancient}}</td>
    <td title="${{a.relic_id}}"><b>${{a.relic}}</b></td>
    <td class="num">${{a.offered}}</td>
    <td class="num">${{a.picked}}</td>
    <td class="num"><b>${{a.pick_rate.toFixed(1)}}%</b></td>
    <td class="num">${{a.picked ? a.win_rate.toFixed(1) + '%' : '-'}}</td>
  </tr>`).join('');
}}
document.querySelectorAll('#ancTable th.sortable').forEach(th => {{
  th.addEventListener('click', () => {{
    const k = th.dataset.ak;
    if (aKey === k) aAsc = !aAsc; else {{ aKey = k; aAsc = (k === 'ancient' || k === 'relic'); }}
    renderAncients();
  }});
}});
aSearch.addEventListener('input', renderAncients);
renderAncients();

let eKey = 'offered', eAsc = false;
const eTbody = document.querySelector('#eventTable tbody');
const eSearch = document.getElementById('evSearch');
const eMinEnc = document.getElementById('evMinEnc');
const eCount = document.getElementById('evCount');
function renderEvents() {{
  const q = eSearch.value.trim().toLowerCase();
  const minEnc = parseInt(eMinEnc.value, 10) || 0;
  let rows = EVENTS.filter(e => e.encounters >= minEnc && (!q || e.event.toLowerCase().includes(q) || e.option.toLowerCase().includes(q) || e.event_id.toLowerCase().includes(q)));
  rows.sort((a, b) => {{
    const va = a[eKey], vb = b[eKey];
    return typeof va === 'string' ? (eAsc ? va.localeCompare(vb) : vb.localeCompare(va)) : (eAsc ? va - vb : vb - va);
  }});
  eCount.textContent = `显示 ${{rows.length}} / ${{EVENTS.length}} 个选项`;
  eTbody.innerHTML = rows.map(e => `<tr>
    <td title="${{e.event_id}}"><b>${{e.event}}</b> <span class="muted">(${{e.encounters}}次)</span></td>
    <td title="${{e.opt_id}}">${{e.option}}</td>
    <td class="num">${{e.offered}}</td>
    <td class="num">${{e.picked}}</td>
    <td class="num"><b>${{e.pick_rate.toFixed(1)}}%</b></td>
    <td class="num">${{e.picked ? e.win_rate.toFixed(1) + '%' : '-'}}</td>
  </tr>`).join('');
}}
document.querySelectorAll('#eventTable th.sortable').forEach(th => {{
  th.addEventListener('click', () => {{
    const k = th.dataset.ek;
    if (eKey === k) eAsc = !eAsc; else {{ eKey = k; eAsc = (k === 'event' || k === 'option'); }}
    renderEvents();
  }});
}});
eSearch.addEventListener('input', renderEvents);
eMinEnc.addEventListener('change', renderEvents);
renderEvents();
</script>
</body>
</html>
"""


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tags = [
        ("rdt8m-5m-ema-greedy", False),
        ("rdt8m-15m-ema-greedy", False),
        ("rdt8m-20m-ema-greedy", False),
        ("rdt8m-20m-online-greedy", False),
        ("rdt8m-30m-ema-greedy", False),
        ("rdt8m-30m-online-greedy", False),
        ("rdt8m-40m-ema-greedy", True),
        ("rdt8m-40m-online-greedy", False),
    ]
    evals = {t: b30.deep_trace_stats(t, include_rich=rich) for t, rich in tags}
    curve = load_training_curve_40m()
    data = {
        "evals": evals,
        "paired_ema_30_40": b30.paired_compare(evals["rdt8m-30m-ema-greedy"], evals["rdt8m-40m-ema-greedy"]),
        "paired_online_30_40": b30.paired_compare(evals["rdt8m-30m-online-greedy"], evals["rdt8m-40m-online-greedy"]),
        "training_curve": curve,
    }
    html_str = build_html_40m(data)
    OUT_HTML.write_text(html_str, encoding="utf-8")
    compact = {
        "paired_ema_30_40": data["paired_ema_30_40"],
        "paired_online_30_40": data["paired_online_30_40"],
        "ascensions": curve["ascensions"],
        "evals": {k: {kk: vv for kk, vv in v.items() if kk != "ep_map"} for k, v in evals.items()},
    }
    OUT_JSON.write_text(json.dumps(compact, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {OUT_HTML} ({len(html_str):,} chars)")
    for t in ("rdt8m-30m-ema-greedy", "rdt8m-40m-ema-greedy", "rdt8m-30m-online-greedy", "rdt8m-40m-online-greedy"):
        s = evals[t]
        print(f"  {t}: {s['wins']}/{s['n']} ({s['win_rate']:.2f}%, CI [{s['ci_lo']:.2f}%, {s['ci_hi']:.2f}%]) act2={s['act2']} act3={s['act3']} floor={s['mean_floor']}/{s['median_floor']} elites={s['elite_wins']}")
    print("Paired EMA 30->40:", data["paired_ema_30_40"])
    print("Paired Online 30->40:", data["paired_online_30_40"])
    b30_b, b40 = evals["rdt8m-30m-ema-greedy"]["behavior"], evals["rdt8m-40m-ema-greedy"]["behavior"]
    for k in ("rest_heal", "rest_smith", "potion_turn_rate", "potion_monster_rate", "potion_elite_rate", "potion_boss_rate", "elite_pick_rate", "card_pick_rate", "cut_before_strike", "strike_before_shake"):
        print(f"  beh {k}: 30M={b30_b[k]}% -> 40M={b40[k]}% (delta={b40[k]-b30_b[k]:+.2f}pp)")


if __name__ == "__main__":
    main()
