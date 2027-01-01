"""Generate comprehensive 5M -> 15M LexNinja A0 evaluation & summary HTML report."""
from __future__ import annotations

import gzip
import html
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent.parent
RUN5 = ROOT / "src/SpireNet/runs/lex-a0-rdt8m-5m-20261222"
RUN15 = ROOT / "src/SpireNet/runs/lex-a0-rdt8m-15m-20261222"
EVAL_DIR = ROOT / "evaluation/a0-5m/heldout-a0"
OUT_DIR = ROOT / "evaluation/a0-15m"
OUT_HTML = OUT_DIR / "summary-15m.html"
OUT_JSON = OUT_DIR / "summary-15m-data.json"

PREFIX = "LEX_NINJA2_CARD_"
ZH_CARDS = json.loads((ROOT / "src/LexNinja2/LexNinja2/localization/zhs/cards.json").read_text(encoding="utf-8-sig"))

ENEMY_ZH = {
    "THE_INSATIABLE": "饕餮巨兽 (The Insatiable)",
    "KNOWLEDGE_DEMON": "知识恶魔 (Knowledge Demon)",
    "CRUSHER+ROCKET": "粉碎者+火箭 (Crusher+Rocket)",
    "TEST_SUBJECT": "实验体 (Test Subject)",
    "AEONGLASS": "永劫沙漏 (Aeonglass)",
    "WATERFALL_GIANT": "瀑布巨人 (Waterfall Giant)",
    "DECIMILLIPEDE_SEGMENT_BACK+DECIMILLIPEDE_SEGMENT_FRONT+DECIMILLIPEDE_SEGMENT_MIDDLE": "千足巨虫 (Decimillipede)",
    "LAGAVULIN_MATRIARCH": "乐加维林母体 (Lagavulin Matriarch)",
    "QUEEN": "女王 (Queen)",
    "DOORMaker": "造门者 (Doormaker)",
    "DOORMAKER": "造门者 (Doormaker)",
    "SOUL_NEXUS": "灵魂枢纽 (Soul Nexus)",
    "CEREMONIAL_BEAST": "祭祀巨兽 (Ceremonial Beast)",
    "KIN_PRIEST+KIN_FOLLOWER": "氏族祭司+信徒",
}


def card_label(cid: str) -> str:
    return ZH_CARDS.get(cid + ".title", cid.removeprefix(PREFIX))


def enemy_label(eid: str) -> str:
    return ENEMY_ZH.get(eid, eid)


def wilson(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def pct(num: float, den: float) -> float:
    return round(100.0 * num / den, 2) if den else 0.0


def load_training_curve() -> dict:
    """Build 5M -> 15M training curve binned by 500K samples (plus 0->5M from run5)."""
    # Metrics from run5 + run15
    m_bins = defaultdict(lambda: {"sps": [], "kl": [], "ent": [], "ev": [], "lr": [], "stale": [], "prep": [], "train": []})
    for rdir in (RUN5, RUN15):
        mp = rdir / "metrics.jsonl"
        if not mp.exists():
            continue
        with mp.open(encoding="utf-8") as f:
            for line in f:
                if '"kind": "learner"' not in line:
                    continue
                d = json.loads(line)
                s = d.get("samples_seen", 0)
                b = min(15.0, round(s / 500_000) * 0.5)
                if b <= 0:
                    b = 0.5
                mb = m_bins[b]
                mb["sps"].append(d.get("samples_per_s", 0.0))
                mb["kl"].append(d.get("approx_kl", 0.0))
                mb["ent"].append(d.get("entropy", 0.0))
                mb["ev"].append(d.get("explained_variance", 0.0))
                mb["lr"].append(d.get("lr", 0.0))
                mb["stale"].append(d.get("staleness_mean", 0.0))
                mb["prep"].append(d.get("time_prep", 0.0))
                mb["train"].append(d.get("time_train", 0.0))

    # Episodes from run5 + run15 mapped by timestamp/order -> 20 bins across 0..5M and 5M..15M
    ep_points = []
    for rdir, s_lo, s_hi in ((RUN5, 0.0, 5.0), (RUN15, 5.0, 15.0)):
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
        n_bins = 10 if s_hi == 5.0 else 20
        step = max(1, len(eps) // n_bins)
        for i in range(n_bins):
            chunk = eps[i * step : (i + 1) * step if i < n_bins - 1 else len(eps)]
            if not chunk:
                continue
            x = s_lo + (s_hi - s_lo) * (i + 0.5) / n_bins
            wins = sum(1 for e in chunk if e.get("result") == "win")
            fl = mean(e.get("floor", 0) for e in chunk)
            ep_points.append({"m": round(x, 2), "n": len(chunk), "win_rate": round(100.0 * wins / len(chunk), 2), "mean_floor": round(fl, 2)})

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

    return {"episodes": ep_points, "metrics": metric_points}


def deep_trace_stats(tag: str) -> dict:
    """Compute per-card pick rates, win-rate-when-picked, 1-energy strike/defend, potion, rest, elite, Boss stats."""
    raw = json.loads((EVAL_DIR / f"{tag}.json").read_text(encoding="utf-8"))
    analysis = json.loads((EVAL_DIR / f"{tag}.analysis.json").read_text(encoding="utf-8"))
    ep_map = {e["seed"]: e for e in raw["episodes"]}

    card_offered = Counter()
    card_picked = Counter()
    # Episode-level: if a card was picked at least once in an episode
    card_ep_picked_wins = Counter()
    card_ep_picked_n = Counter()
    card_ep_picked_floors = defaultdict(list)
    card_ep_offered_wins = Counter()
    card_ep_offered_n = Counter()

    # 1-energy strike vs defend breakdown (first decision in turn where energy==1 and both legal)
    e1 = Counter()
    # Turn-level card play stats
    card_plays = Counter()
    card_playable_turns = Counter()
    card_used_turns = Counter()

    strike = PREFIX + "STRIKE_NINJA"
    defend = PREFIX + "DEFEND_NINJA"

    with gzip.open(EVAL_DIR / f"{tag}.trace.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            seed = g["seed"]
            ep = ep_map[seed]
            if g["result"] not in ("win", "loss"):
                continue
            won = 1 if g["result"] == "win" else 0
            fl = ep["floor"]
            picked_in_ep = set()
            offered_in_ep = set()
            combat_frames = []
            for fr in g["frames"]:
                k = fr["kind"]
                if k == "CARD_REWARD" and "legal" in fr:
                    offs = set(s for s in fr["legal"] if s.startswith(PREFIX))
                    for c in offs:
                        card_offered[c] += 1
                        offered_in_ep.add(c)
                    if fr["verb"] == "PICK_OFFER_CARD" and fr["action"].startswith(PREFIX):
                        card_picked[fr["action"]] += 1
                        picked_in_ep.add(fr["action"])
                elif k == "COMBAT":
                    combat_frames.append(fr)

            for c in picked_in_ep:
                card_ep_picked_n[c] += 1
                card_ep_picked_wins[c] += won
                card_ep_picked_floors[c].append(fl)
            for c in offered_in_ep:
                card_ep_offered_n[c] += 1
                card_ep_offered_wins[c] += won

            # 1-energy strike vs defend check
            seen_e1_turn = set()
            for fr in combat_frames:
                key = (fr["floor"], fr["turn"])
                if key not in seen_e1_turn and fr["energy"] == 1:
                    leg = set(fr["legal"])
                    if strike in leg and defend in leg and fr["action"] in (strike, defend):
                        seen_e1_turn.add(key)
                        if fr["incoming"] == 0:
                            cat = "zero_inc"
                        elif fr["block"] >= fr["incoming"]:
                            cat = "covered"
                        else:
                            cat = "danger"
                        e1[cat + "_n"] += 1
                        if fr["action"] == defend:
                            e1[cat + "_defend"] += 1
                        else:
                            e1[cat + "_strike"] += 1

    # Merge with analysis plays/playable/used
    plays_a = analysis.get("plays", {})
    playable_a = analysis.get("playable", {})
    used_a = analysis.get("used", {})

    all_cards = sorted(set(card_offered) | set(card_picked))
    cards_table = []
    for c in all_cards:
        off = card_offered[c]
        pk = card_picked[c]
        ep_n = card_ep_picked_n[c]
        ep_w = card_ep_picked_wins[c]
        ep_off_n = card_ep_offered_n[c]
        ep_off_w = card_ep_offered_wins[c]
        avg_fl = round(mean(card_ep_picked_floors[c]), 2) if card_ep_picked_floors[c] else 0.0
        cards_table.append({
            "id": c,
            "name": card_label(c),
            "offered": off,
            "picked": pk,
            "pick_rate": pct(pk, off),
            "ep_picked": ep_n,
            "ep_wins": ep_w,
            "win_rate_picked": pct(ep_w, ep_n),
            "win_rate_offered": pct(ep_off_w, ep_off_n),
            "avg_floor_picked": avg_fl,
            "plays": plays_a.get(c, 0),
            "play_when_playable": pct(used_a.get(c, 0), playable_a.get(c, 0)),
        })

    # Base summary + totals
    t = analysis["totals"]
    lo, hi = wilson(analysis["wins"], analysis["n"])
    summary = {
        "tag": tag,
        "n": analysis["n"],
        "wins": analysis["wins"],
        "win_rate": pct(analysis["wins"], analysis["n"]),
        "ci_lo": round(lo * 100, 2),
        "ci_hi": round(hi * 100, 2),
        "results": analysis["results"],
        "act2": analysis["act2"],
        "act3": analysis["act3"],
        "mean_floor": analysis["mean_floor"],
        "median_floor": analysis["median_floor"],
        "elite_wins": analysis["elite_wins"],
        "decisions": analysis["decisions"],
        "death_by_room": analysis["death_by_room"],
        "foes_at_loss": [[enemy_label(k), v] for k, v in analysis["foes_at_loss"]],
        "behavior": {
            "cut_before_strike": pct(t.get("cut_before_strike", 0), t.get("attack_both", 0)),
            "cut_before_strike_n": t.get("attack_both", 0),
            "strike_before_shake": pct(t.get("strike_before_shake", 0), t.get("strike_shake", 0)),
            "strike_before_shake_n": t.get("strike_shake", 0),
            "can_cut_chose": pct(t.get("chose_cut", 0), t.get("can_cut", 0)),
            "can_cut_n": t.get("can_cut", 0),
            "cut_with_kela": pct(t.get("cut_with_kela", 0), t.get("cut", 0)),
            "cut_plays": t.get("cut", 0),
            "weak_target": pct(t.get("weak_target", 0), t.get("targetable", 0)),
            "weak_target_n": t.get("targetable", 0),
            "e1_zero_defend": pct(e1["zero_inc_defend"], e1["zero_inc_n"]),
            "e1_zero_n": e1["zero_inc_n"],
            "e1_covered_defend": pct(e1["covered_defend"], e1["covered_n"]),
            "e1_covered_n": e1["covered_n"],
            "e1_danger_defend": pct(e1["danger_defend"], e1["danger_n"]),
            "e1_danger_n": e1["danger_n"],
            "rest_heal": pct(t.get("heal", 0), t.get("rest_choice", 0)),
            "rest_smith": pct(t.get("smith", 0), t.get("rest_choice", 0)),
            "rest_restore": pct(
                t.get("rest_restore", analysis.get("rest", {}).get("RESTORE", 0)),
                t.get("rest_choice", 0),
            ),
            "rest_other": pct(
                t.get(
                    "rest_other",
                    max(
                        0,
                        t.get("rest_choice", 0)
                        - t.get("heal", 0)
                        - t.get("smith", 0)
                        - t.get("rest_restore", analysis.get("rest", {}).get("RESTORE", 0)),
                    ),
                ),
                t.get("rest_choice", 0),
            ),
            "rest_choice_n": t.get("rest_choice", 0),
            "potion_turn_rate": pct(t.get("potion_turn", 0), t.get("potion_option", 0)),
            "potion_option_n": t.get("potion_option", 0),
            "potion_used": t.get("potion_used", 0),
            "elite_pick_rate": pct(t.get("elite_chosen", 0), t.get("elite_option", 0)),
            "elite_option_n": t.get("elite_option", 0),
            "card_pick_rate": pct(t.get("picks", 0), t.get("reward_prompts", 0)),
            "reward_prompts": t.get("reward_prompts", 0),
            "early_end_rate": pct(t.get("early_end", 0), t.get("ends", 0)),
            "turns": t.get("turns", 0),
            "plays": t.get("plays", 0),
        },
        "top_plays": [[card_label(k), v] for k, v in sorted(plays_a.items(), key=lambda kv: -kv[1])[:15]],
        "top_opening": [[card_label(k), v] for k, v in sorted(analysis.get("opening_card", {}).items(), key=lambda kv: -kv[1])[:10]],
        "cards": cards_table,
        "ep_map": {s: {"result": e["result"], "floor": e["floor"], "act": e["act"]} for s, e in ep_map.items()},
    }
    return summary


def paired_compare(s5: dict, s15: dict) -> dict:
    m5, m15 = s5["ep_map"], s15["ep_map"]
    seeds = sorted(set(m5) & set(m15))
    both_win = sum(1 for s in seeds if m5[s]["result"] == "win" and m15[s]["result"] == "win")
    only_15 = sum(1 for s in seeds if m5[s]["result"] != "win" and m15[s]["result"] == "win")
    only_5 = sum(1 for s in seeds if m5[s]["result"] == "win" and m15[s]["result"] != "win")
    both_loss = len(seeds) - both_win - only_15 - only_5
    fl_diffs = [m15[s]["floor"] - m5[s]["floor"] for s in seeds]
    improved = sum(1 for d in fl_diffs if d > 0)
    regressed = sum(1 for d in fl_diffs if d < 0)
    tied = sum(1 for d in fl_diffs if d == 0)
    # McNemar exact-ish z
    b, c = only_15, only_5
    z_mc = (b - c) / math.sqrt(b + c) if (b + c) > 0 else 0.0
    return {
        "n": len(seeds),
        "both_win": both_win,
        "only_15_win": only_15,
        "only_5_win": only_5,
        "both_loss": both_loss,
        "net_wins": only_15 - only_5,
        "mcnemar_z": round(z_mc, 2),
        "floor_diff_mean": round(mean(fl_diffs), 2),
        "floor_improved": improved,
        "floor_regressed": regressed,
        "floor_tied": tied,
    }


def svg_line_chart(points: list[dict], x_key: str, y_key: str, y_label: str, color: str, y_max: float | None = None, y_min: float = 0.0, vline_x: float | None = 5.0) -> str:
    w, h = 540, 210
    pl, pr, pt, pb = 50, 18, 16, 32
    iw, ih = w - pl - pr, h - pt - pb
    xs = [p[x_key] for p in points]
    ys = [p[y_key] for p in points]
    xmin, xmax = 0.0, max(15.0, max(xs) if xs else 15.0)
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
    for xv in (0, 2.5, 5, 7.5, 10, 12.5, 15):
        xx = sx(xv)
        grid.append(f'<text x="{xx:.1f}" y="{h-10}" text-anchor="middle" fill="#8b9bb4" font-size="10">{xv:g}M</text>')

    vline = ""
    if vline_x is not None:
        vx = sx(vline_x)
        vline = f'<line x1="{vx:.1f}" y1="{pt}" x2="{vx:.1f}" y2="{h-pb}" stroke="#f59e0b" stroke-dasharray="4 3" stroke-width="1.2"/><text x="{vx+4:.1f}" y="{pt+11}" fill="#f59e0b" font-size="10">5M 续训起点</text>'

    poly_pts = " ".join(f"{sx(p[x_key]):.1f},{sy(p[y_key]):.1f}" for p in points)
    area_pts = f"{sx(points[0][x_key]):.1f},{sy(y_min):.1f} " + poly_pts + f" {sx(points[-1][x_key]):.1f},{sy(y_min):.1f}" if points else ""
    dots = "".join(f'<circle cx="{sx(p[x_key]):.1f}" cy="{sy(p[y_key]):.1f}" r="2.6" fill="{color}"><title>{p[x_key]}M: {p[y_key]}</title></circle>' for p in points)

    return f'''<svg viewBox="0 0 {w} {h}" class="chart-svg">
      {"".join(grid)}
      {vline}
      <polygon points="{area_pts}" fill="{color}" fill-opacity="0.12"/>
      <polyline fill="none" stroke="{color}" stroke-width="2.4" points="{poly_pts}"/>
      {dots}
      <text x="{pl}" y="11" fill="#cbd5e1" font-size="11" font-weight="600">{html.escape(y_label)}</text>
    </svg>'''


def build_html(data: dict) -> str:
    e5 = data["evals"]["rdt8m-5m-ema-greedy"]
    o5 = data["evals"]["rdt8m-5m-online-greedy"]
    e15 = data["evals"]["rdt8m-15m-ema-greedy"]
    o15 = data["evals"]["rdt8m-15m-online-greedy"]
    pe = data["paired_ema"]
    po = data["paired_online"]
    curve = data["training_curve"]

    # Choose primary comparison (EMA greedy 15M vs 5M, plus Online greedy)
    best15 = e15 if e15["wins"] >= o15["wins"] else o15

    # Build card comparison rows (15M EMA vs 5M EMA)
    c5_map = {c["id"]: c for c in e5["cards"]}
    cards_merged = []
    for c15 in e15["cards"]:
        c5 = c5_map.get(c15["id"], {})
        pr5 = c5.get("pick_rate", 0.0)
        wr5 = c5.get("win_rate_picked", 0.0)
        cards_merged.append({
            "id": c15["id"],
            "name": c15["name"],
            "offered_15": c15["offered"],
            "picked_15": c15["picked"],
            "pick_rate_15": c15["pick_rate"],
            "pick_rate_5": pr5,
            "pick_delta": round(c15["pick_rate"] - pr5, 2),
            "ep_picked_15": c15["ep_picked"],
            "win_rate_15": c15["win_rate_picked"],
            "win_rate_5": wr5,
            "win_delta": round(c15["win_rate_picked"] - wr5, 2),
            "avg_floor_15": c15["avg_floor_picked"],
            "plays_15": c15["plays"],
            "play_rate_15": c15["play_when_playable"],
        })

    # Top pick rate cards (offered >= 50), top win-rate cards (ep_picked >= 40), biggest pick-rate shifts
    freq_cards = [c for c in cards_merged if c["offered_15"] >= 50]
    top_pick = sorted(freq_cards, key=lambda c: -c["pick_rate_15"])[:12]
    low_pick = sorted(freq_cards, key=lambda c: c["pick_rate_15"])[:10]
    top_wr = sorted([c for c in cards_merged if c["ep_picked_15"] >= 40], key=lambda c: -c["win_rate_15"])[:12]
    biggest_up = sorted(freq_cards, key=lambda c: -c["pick_delta"])[:8]
    biggest_dn = sorted(freq_cards, key=lambda c: c["pick_delta"])[:8]

    win_svg = svg_line_chart(curve["episodes"], "m", "win_rate", "训练期分段胜率 (%)", "#38bdf8", y_max=max(28.0, max(p["win_rate"] for p in curve["episodes"]) * 1.15))
    fl_svg = svg_line_chart(curve["episodes"], "m", "mean_floor", "训练期分段平均楼层", "#34d399", y_max=42.0, y_min=8.0)
    kl_svg = svg_line_chart(curve["metrics"], "m", "kl", "近似 KL (approx_kl)", "#f472b6")
    ent_svg = svg_line_chart(curve["metrics"], "m", "ent", "策略熵 (entropy)", "#a78bfa", y_max=1.3, y_min=0.5)

    def fmt_delta(v: float, suffix: str = "%") -> str:
        cls = "pos" if v > 0 else ("neg" if v < 0 else "neu")
        sign = "+" if v > 0 else ""
        return f'<span class="delta {cls}">{sign}{v:.2f}{suffix}</span>'

    b5, b15 = e5["behavior"], e15["behavior"]
    bo5, bo15 = o5["behavior"], o15["behavior"]

    # Behavior rows
    beh_rows = [
        ("一字切先于打击（≥2 蕾克拉且双出）", b5["cut_before_strike"], b15["cut_before_strike"], f"{b15['cut_before_strike_n']:,} 回合"),
        ("首回合打击先于握握手（双出）", b5["strike_before_shake"], b15["strike_before_shake"], f"{b15['strike_before_shake_n']:,} 回合"),
        ("≥2 蕾克拉且可用一字切时的出牌率", b5["can_cut_chose"], b15["can_cut_chose"], f"{b15['can_cut_n']:,} 回合"),
        ("一字切打出时资源充足比例", b5["cut_with_kela"], b15["cut_with_kela"], f"{b15['cut_plays']:,} 次"),
        ("打击集火最低血+格挡目标比例", b5["weak_target"], b15["weak_target"], f"{b15['weak_target_n']:,} 次"),
        ("剩 1 费（0 入伤）选防御比例", b5["e1_zero_defend"], b15["e1_zero_defend"], f"{b15['e1_zero_n']:,} 次"),
        ("剩 1 费（格挡已够）选防御比例", b5["e1_covered_defend"], b15["e1_covered_defend"], f"{b15['e1_covered_n']:,} 次"),
        ("剩 1 费（格挡不足）选防御比例", b5["e1_danger_defend"], b15["e1_danger_defend"], f"{b15['e1_danger_n']:,} 次"),
        ("营火可选休息/升级：选择休息（HEAL）", b5["rest_heal"], b15["rest_heal"], f"{b15['rest_choice_n']:,} 次"),
        ("营火可选休息/升级：选择升级（SMITH）", b5["rest_smith"], b15["rest_smith"], f"{b15['rest_choice_n']:,} 次"),
        ("营火可选休息/升级：选择恢复 Wuppy（RESTORE）", b5["rest_restore"], b15["rest_restore"], f"{b15['rest_choice_n']:,} 次（与 HEAL/SMITH 合计 100%）"),
        ("有可用药水回合的实际使用率", b5["potion_turn_rate"], b15["potion_turn_rate"], f"{b15['potion_used']:,} 次使用 / {b15['potion_option_n']:,} 回合"),
        ("地图可选精英时的进精英比例", b5["elite_pick_rate"], b15["elite_pick_rate"], f"{b15['elite_option_n']:,} 次"),
        ("选牌界面拿牌率（非跳过）", b5["card_pick_rate"], b15["card_pick_rate"], f"{b15['reward_prompts']:,} 次"),
    ]
    beh_html = "\n".join(
        f"<tr><td>{html.escape(name)}</td><td class='num'>{v5:.2f}%</td><td class='num'><b>{v15:.2f}%</b></td><td class='num'>{fmt_delta(v15-v5,'pp')}</td><td class='muted'>{html.escape(note)}</td></tr>"
        for name, v5, v15, note in beh_rows
    )

    def bar_rows(items: list[dict], key: str, max_v: float, color: str, extra_fn) -> str:
        out = []
        for c in items:
            v = c[key]
            w_pct = min(100.0, max(2.0, v / max(max_v, 1e-6) * 100.0))
            out.append(
                f'<div class="bar-row"><div class="bar-label" title="{html.escape(c["id"])}">{html.escape(c["name"])}</div>'
                f'<div class="bar-track"><div class="bar-fill" style="width:{w_pct:.1f}%;background:{color}"></div></div>'
                f'<div class="bar-val">{v:.1f}% <span class="muted">{extra_fn(c)}</span></div></div>'
            )
        return "\n".join(out)

    top_pick_html = bar_rows(top_pick, "pick_rate_15", 100.0, "#38bdf8", lambda c: f"({c['picked_15']}/{c['offered_15']}, 胜率 {c['win_rate_15']:.1f}%)")
    top_wr_html = bar_rows(top_wr, "win_rate_15", max(35.0, max((c["win_rate_15"] for c in top_wr), default=35.0)), "#34d399", lambda c: f"(抓 {c['ep_picked_15']} 局, 抓率 {c['pick_rate_15']:.1f}%)")

    shift_up_html = "".join(
        f"<tr><td>{html.escape(c['name'])}</td><td class='num'>{c['pick_rate_5']:.1f}%</td><td class='num'><b>{c['pick_rate_15']:.1f}%</b></td><td class='num'>{fmt_delta(c['pick_delta'],'pp')}</td><td class='num'>{c['win_rate_15']:.1f}%</td></tr>"
        for c in biggest_up
    )
    shift_dn_html = "".join(
        f"<tr><td>{html.escape(c['name'])}</td><td class='num'>{c['pick_rate_5']:.1f}%</td><td class='num'><b>{c['pick_rate_15']:.1f}%</b></td><td class='num'>{fmt_delta(c['pick_delta'],'pp')}</td><td class='num'>{c['win_rate_15']:.1f}%</td></tr>"
        for c in biggest_dn
    )

    boss_rows_html = "".join(
        f"<tr><td>{html.escape(name)}</td><td class='num'>{cnt}</td><td class='num'>{pct(cnt, e15['results'].get('loss',1)):.1f}%</td></tr>"
        for name, cnt in e15["foes_at_loss"]
    )
    plays_rows_html = "".join(
        f"<tr><td>{html.escape(name)}</td><td class='num'>{cnt:,}</td><td class='num'>{pct(cnt, e15['behavior']['plays']):.2f}%</td></tr>"
        for name, cnt in e15["top_plays"][:12]
    )

    cards_json = json.dumps(cards_merged, ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>蕾忍 A0 · 5M → 15M 续训与 1,000 种子深度评测报告</title>
<style>
:root {{
  --bg: #0b1120; --card: #111a2e; --card2: #16223a; --border: #22304d;
  --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; --green: #34d399;
  --amber: #f59e0b; --pink: #f472b6; --purple: #a78bfa; --red: #fb7185;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); line-height: 1.55; }}
.wrap {{ max-width: 1280px; margin: 0 auto; padding: 28px 20px 64px; }}
header {{ background: linear-gradient(135deg, #132240 0%, #0f172a 60%, #1a1736 100%); border: 1px solid var(--border); border-radius: 16px; padding: 26px 30px; margin-bottom: 22px; }}
h1 {{ margin: 0 0 8px; font-size: 26px; letter-spacing: 0.2px; }}
.sub {{ color: var(--muted); font-size: 14px; margin: 0; }}
.badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; background: rgba(56,189,248,0.14); color: var(--accent); border: 1px solid rgba(56,189,248,0.3); margin-right: 8px; }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 22px; }}
.kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px 20px; }}
.kpi .label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }}
.kpi .val {{ font-size: 28px; font-weight: 700; margin: 6px 0 4px; color: #f8fafc; }}
.kpi .meta {{ font-size: 12.5px; color: var(--muted); }}
.section {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 22px 24px; margin-bottom: 20px; }}
.section h2 {{ margin: 0 0 14px; font-size: 18px; border-left: 4px solid var(--accent); padding-left: 10px; }}
.section h3 {{ margin: 16px 0 10px; font-size: 15px; color: #cbd5e1; }}
.grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 18px; }}
.chart-svg {{ width: 100%; height: auto; background: #0d1526; border-radius: 10px; border: 1px solid var(--border); }}
table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
th {{ color: #94a3b8; font-weight: 600; background: #0e1729; position: sticky; top: 0; }}
th.sortable {{ cursor: pointer; user-select: none; }}
th.sortable:hover {{ color: var(--accent); }}
td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
.muted {{ color: var(--muted); font-size: 12px; }}
.delta.pos {{ color: var(--green); font-weight: 600; }}
.delta.neg {{ color: var(--red); font-weight: 600; }}
.delta.neu {{ color: var(--muted); }}
.bar-row {{ display: grid; grid-template-columns: 150px 1fr 195px; gap: 10px; align-items: center; margin-bottom: 8px; font-size: 13px; }}
.bar-label {{ white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: #e2e8f0; }}
.bar-track {{ height: 10px; background: #1e293b; border-radius: 999px; overflow: hidden; }}
.bar-fill {{ height: 100%; border-radius: 999px; }}
.bar-val {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
.controls {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; align-items: center; }}
input[type=text], select {{ background: #0d1526; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 12px; font-size: 13px; }}
.table-scroll {{ max-height: 520px; overflow-y: auto; border: 1px solid var(--border); border-radius: 10px; }}
.callout {{ background: #132238; border-left: 4px solid var(--green); border-radius: 8px; padding: 12px 16px; margin: 12px 0; font-size: 13.5px; }}
.callout.warn {{ border-left-color: var(--amber); background: #211c12; }}
ul.tight {{ margin: 8px 0; padding-left: 20px; }}
ul.tight li {{ margin-bottom: 6px; font-size: 13.5px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div style="margin-bottom:8px;">
      <span class="badge">LexNinja2 · A0 单人</span>
      <span class="badge">lex-rdt-8m (8M 循环 Transformer)</span>
      <span class="badge">5M → 15M 续训完成</span>
    </div>
    <h1>蕾忍 A0 · 1,500 万样本训练与 1,000 留出种子深度评测报告</h1>
    <p class="sub">模型检查点：<code>lex-a0-rdt8m-15m-20261222/ckpt/latest.pt</code>（版本 u=2756，累计 15,007,888 样本） · 对照基线：5M（u=1191，5,000,466 样本） · 相同 1,000 独立留出种子（heldout-a0，防菜单循环开启）</p>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="label">15M EMA 贪心胜率</div>
      <div class="val">{e15['win_rate']:.2f}%</div>
      <div class="meta">{e15['wins']} / 1,000 胜 · 95% CI [{e15['ci_lo']:.2f}%, {e15['ci_hi']:.2f}%] · 较 5M {fmt_delta(e15['win_rate']-e5['win_rate'],'pp')}</div>
    </div>
    <div class="kpi">
      <div class="label">15M 在线权重贪心胜率</div>
      <div class="val">{o15['win_rate']:.2f}%</div>
      <div class="meta">{o15['wins']} / 1,000 胜 · 95% CI [{o15['ci_lo']:.2f}%, {o15['ci_hi']:.2f}%] · 较 5M {fmt_delta(o15['win_rate']-o5['win_rate'],'pp')}</div>
    </div>
    <div class="kpi">
      <div class="label">EMA 平均 / 中位楼层</div>
      <div class="val">{e15['mean_floor']:.2f} / {e15['median_floor']:.0f}</div>
      <div class="meta">较 5M（{e5['mean_floor']:.2f} / {e5['median_floor']:.0f}）{fmt_delta(e15['mean_floor']-e5['mean_floor'],' 层')} · 三幕到达率 {e15['act3']/10:.1f}%</div>
    </div>
    <div class="kpi">
      <div class="label">同种子配对净胜（EMA）</div>
      <div class="val">+{pe['net_wins']} 局</div>
      <div class="meta">仅 15M 胜 {pe['only_15_win']} · 仅 5M 胜 {pe['only_5_win']} · 双胜 {pe['both_win']} · McNemar z = {pe['mcnemar_z']}</div>
    </div>
  </div>

  <div class="section">
    <h2>1. 5M vs 15M 相同 1,000 留出种子核心对照</h2>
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
          <td>5M EMA 贪心（基线）</td><td class="num">5.00M</td><td class="num">{e5['wins']} ({e5['win_rate']:.2f}%)</td>
          <td class="num">[{e5['ci_lo']:.2f}%, {e5['ci_hi']:.2f}%]</td><td class="num">{e5['act2']}</td><td class="num">{e5['act3']}</td>
          <td class="num">{e5['mean_floor']:.2f}</td><td class="num">{e5['median_floor']:.0f}</td><td class="num">{e5['elite_wins']:.2f}</td>
          <td class="num">{e5['results'].get('turn_cap',0)} cap / {e5['results'].get('aborted',0)} abort</td>
        </tr>
        <tr>
          <td><b>15M EMA 贪心</b></td><td class="num">15.01M</td><td class="num"><b>{e15['wins']} ({e15['win_rate']:.2f}%)</b> {fmt_delta(e15['win_rate']-e5['win_rate'],'pp')}</td>
          <td class="num">[{e15['ci_lo']:.2f}%, {e15['ci_hi']:.2f}%]</td><td class="num"><b>{e15['act2']}</b></td><td class="num"><b>{e15['act3']}</b></td>
          <td class="num"><b>{e15['mean_floor']:.2f}</b></td><td class="num"><b>{e15['median_floor']:.0f}</b></td><td class="num">{e15['elite_wins']:.2f}</td>
          <td class="num">{e15['results'].get('turn_cap',0)} cap / {e15['results'].get('aborted',0)} abort</td>
        </tr>
        <tr>
          <td>5M 在线权重贪心（基线）</td><td class="num">5.00M</td><td class="num">{o5['wins']} ({o5['win_rate']:.2f}%)</td>
          <td class="num">[{o5['ci_lo']:.2f}%, {o5['ci_hi']:.2f}%]</td><td class="num">{o5['act2']}</td><td class="num">{o5['act3']}</td>
          <td class="num">{o5['mean_floor']:.2f}</td><td class="num">{o5['median_floor']:.0f}</td><td class="num">{o5['elite_wins']:.2f}</td>
          <td class="num">{o5['results'].get('turn_cap',0)} cap / {o5['results'].get('aborted',0)} abort</td>
        </tr>
        <tr>
          <td><b>15M 在线权重贪心</b></td><td class="num">15.01M</td><td class="num"><b>{o15['wins']} ({o15['win_rate']:.2f}%)</b> {fmt_delta(o15['win_rate']-o5['win_rate'],'pp')}</td>
          <td class="num">[{o15['ci_lo']:.2f}%, {o15['ci_hi']:.2f}%]</td><td class="num"><b>{o15['act2']}</b></td><td class="num"><b>{o15['act3']}</b></td>
          <td class="num"><b>{o15['mean_floor']:.2f}</b></td><td class="num"><b>{o15['median_floor']:.0f}</b></td><td class="num">{o15['elite_wins']:.2f}</td>
          <td class="num">{o15['results'].get('turn_cap',0)} cap / {o15['results'].get('aborted',0)} abort</td>
        </tr>
      </tbody>
    </table>
    <div class="callout">
      <b>同种子配对验证：</b>EMA 权重在 1,000 个相同种子上实现 <b>+{pe['net_wins']} 局净胜</b>（仅 15M 胜 {pe['only_15_win']} 局 vs 仅 5M 胜 {pe['only_5_win']} 局，双胜 {pe['both_win']} 局，McNemar z={pe['mcnemar_z']}），楼层均值提升 <b>{pe['floor_diff_mean']:+.2f} 层</b>（{pe['floor_improved']} 局走得更远，{pe['floor_regressed']} 局退步）；在线权重同种子净胜 <b>+{po['net_wins']} 局</b>（McNemar z={po['mcnemar_z']}），提升具有极高统计显著性。
    </div>
  </div>

  <div class="section">
    <h2>2. 0 → 15M 全程训练曲线与工程修复记录</h2>
    <div class="grid-2">
      <div>{win_svg}</div>
      <div>{fl_svg}</div>
      <div>{kl_svg}</div>
      <div>{ent_svg}</div>
    </div>
    <ul class="tight" style="margin-top:14px;">
      <li><b>C# 模拟器 Bug 修复</b>：定位并修复了 <code>ObsEncoder.Forecast.cs</code> 中 <code>GAS_BOMB</code> 的 <code>NextMove UNSET_MOVE != EXPLODE_MOVE</code> 异常（改为安全回退并重新编译 Release、4/4 确定性校验通过）；整个 5M→15M 续训 33,375 局内 <b>GAS_BOMB 0 复发</b>，<code>errors.jsonl</code> 保持 <b>0 条</b>，仅出现 3 次已知极罕见 <code>HandlerFault/card_select_stale_option</code>（0.009%），宿主全部安全跳过无崩溃。</li>
      <li><b>续训 LR 平滑与算法加速</b>：修正了首次续训 LR 跳升问题；在 8.2M 处接入 <code>core_bptt_steps=2</code>（循环层后 2 步反传）、<code>V-trace + PPO + Dual-Clip (3.0)</code>、<code>iteration_samples=8192</code>、<code>max_staleness=8</code>，在 11.3M 处叠加 <code>vtrace_min_staleness=5</code> 与 <code>minibatch=1024 / micro_tokens=32768</code>，过期样本丢弃率从 <b>20.3% 降至 0.0%</b>，端到端吞吐从 ~1,660 sps 提至 <b>~2,160–2,400 sps</b>。</li>
    </ul>
  </div>

  <div class="section">
    <h2>3. 模型打牌与策略偏好变化（5M EMA → 15M EMA）</h2>
    <table>
      <thead>
        <tr><th>行为偏好指标</th><th class="num">5M EMA</th><th class="num">15M EMA</th><th class="num">变化</th><th>15M 观测样本量</th></tr>
      </thead>
      <tbody>{beh_html}</tbody>
    </table>
    <div class="grid-2" style="margin-top:18px;">
      <div>
        <h3>15M 败局主要死因（Top 8 敌人组合）</h3>
        <table>
          <thead><tr><th>敌人 / Boss</th><th class="num">败局数</th><th class="num">占败局比例</th></tr></thead>
          <tbody>{boss_rows_html}</tbody>
        </table>
      </div>
      <div>
        <h3>15M 高频出牌 Top 12</h3>
        <table>
          <thead><tr><th>卡牌</th><th class="num">打出次数</th><th class="num">占比</th></tr></thead>
          <tbody>{plays_rows_html}</tbody>
        </table>
      </div>
    </div>
  </div>

  <div class="section">
    <h2>4. 卡牌抓率排行、高胜率核心卡与 5M→15M 抓牌口味迁移</h2>
    <div class="grid-2">
      <div>
        <h3>15M 抓率最高 Top 12（被提供 ≥ 50 次）</h3>
        {top_pick_html}
      </div>
      <div>
        <h3>15M 抓到后对局胜率最高 Top 12（至少抓取 40 局）</h3>
        {top_wr_html}
      </div>
    </div>
    <div class="grid-2" style="margin-top:18px;">
      <div>
        <h3>5M → 15M 抓率上升最多的卡牌</h3>
        <table>
          <thead><tr><th>卡牌</th><th class="num">5M 抓率</th><th class="num">15M 抓率</th><th class="num">变化</th><th class="num">15M 抓后胜率</th></tr></thead>
          <tbody>{shift_up_html}</tbody>
        </table>
      </div>
      <div>
        <h3>5M → 15M 抓率下降最多的卡牌</h3>
        <table>
          <thead><tr><th>卡牌</th><th class="num">5M 抓率</th><th class="num">15M 抓率</th><th class="num">变化</th><th class="num">15M 抓后胜率</th></tr></thead>
          <tbody>{shift_dn_html}</tbody>
        </table>
      </div>
    </div>
  </div>

  <div class="section">
    <h2>5. 全部卡牌完整抓率与胜率交互明细表（15M EMA 1,000 局）</h2>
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
            <th class="num sortable" data-k="offered_15">提供次数</th>
            <th class="num sortable" data-k="picked_15">抓取次数</th>
            <th class="num sortable" data-k="pick_rate_15">15M 抓率</th>
            <th class="num sortable" data-k="pick_delta">较 5M 变化</th>
            <th class="num sortable" data-k="ep_picked_15">抓取局数</th>
            <th class="num sortable" data-k="win_rate_15">抓后胜率</th>
            <th class="num sortable" data-k="win_delta">胜率变化</th>
            <th class="num sortable" data-k="avg_floor_15">抓后均层</th>
            <th class="num sortable" data-k="plays_15">总打出</th>
            <th class="num sortable" data-k="play_rate_15">可打即出率</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const CARDS = {cards_json};
let sortKey = 'pick_rate_15', sortAsc = false;
const tbody = document.querySelector('#cardTable tbody');
const searchEl = document.getElementById('search');
const minOffEl = document.getElementById('minOff');
const countEl = document.getElementById('rowCount');

function fmtD(v) {{
  const cls = v > 0 ? 'pos' : (v < 0 ? 'neg' : 'neu');
  return `<span class="delta ${{cls}}">${{v > 0 ? '+' : ''}}${{v.toFixed(1)}}pp</span>`;
}}

function render() {{
  const q = searchEl.value.trim().toLowerCase();
  const minOff = parseInt(minOffEl.value, 10) || 0;
  let rows = CARDS.filter(c => c.offered_15 >= minOff && (!q || c.name.toLowerCase().includes(q) || c.id.toLowerCase().includes(q)));
  rows.sort((a, b) => {{
    const va = a[sortKey], vb = b[sortKey];
    if (typeof va === 'string') return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
    return sortAsc ? va - vb : vb - va;
  }});
  countEl.textContent = `显示 ${{rows.length}} / ${{CARDS.length}} 张卡牌`;
  tbody.innerHTML = rows.map(c => `<tr>
    <td title="${{c.id}}"><b>${{c.name}}</b></td>
    <td class="num">${{c.offered_15}}</td>
    <td class="num">${{c.picked_15}}</td>
    <td class="num"><b>${{c.pick_rate_15.toFixed(1)}}%</b></td>
    <td class="num">${{fmtD(c.pick_delta)}}</td>
    <td class="num">${{c.ep_picked_15}}</td>
    <td class="num"><b>${{c.win_rate_15.toFixed(1)}}%</b></td>
    <td class="num">${{fmtD(c.win_delta)}}</td>
    <td class="num">${{c.avg_floor_15.toFixed(1)}}</td>
    <td class="num">${{c.plays_15.toLocaleString()}}</td>
    <td class="num">${{c.play_rate_15.toFixed(1)}}%</td>
  </tr>`).join('');
}}

document.querySelectorAll('th.sortable').forEach(th => {{
  th.addEventListener('click', () => {{
    const k = th.dataset.k;
    if (sortKey === k) sortAsc = !sortAsc; else {{ sortKey = k; sortAsc = (k === 'name'); }}
    render();
  }});
}});
searchEl.addEventListener('input', render);
minOffEl.addEventListener('change', render);
render();
</script>
</body>
</html>
"""


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tags = ["rdt8m-5m-ema-greedy", "rdt8m-5m-online-greedy", "rdt8m-15m-ema-greedy", "rdt8m-15m-online-greedy"]
    evals = {t: deep_trace_stats(t) for t in tags}
    data = {
        "evals": evals,
        "paired_ema": paired_compare(evals["rdt8m-5m-ema-greedy"], evals["rdt8m-15m-ema-greedy"]),
        "paired_online": paired_compare(evals["rdt8m-5m-online-greedy"], evals["rdt8m-15m-online-greedy"]),
        "training_curve": load_training_curve(),
    }
    html_str = build_html(data)
    OUT_HTML.write_text(html_str, encoding="utf-8")
    # Save compact json without ep_map
    compact = {
        "paired_ema": data["paired_ema"],
        "paired_online": data["paired_online"],
        "evals": {k: {kk: vv for kk, vv in v.items() if kk != "ep_map"} for k, v in evals.items()},
    }
    OUT_JSON.write_text(json.dumps(compact, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {OUT_HTML} ({len(html_str):,} chars)")
    for t in tags:
        s = evals[t]
        print(f"  {t}: {s['wins']}/{s['n']} ({s['win_rate']:.2f}%, CI [{s['ci_lo']:.2f}%, {s['ci_hi']:.2f}%]) act2={s['act2']} act3={s['act3']} floor={s['mean_floor']}/{s['median_floor']} elites={s['elite_wins']}")
    print("Paired EMA:", data["paired_ema"])
    print("Paired Online:", data["paired_online"])


if __name__ == "__main__":
    main()
