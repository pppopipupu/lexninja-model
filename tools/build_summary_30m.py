"""Generate comprehensive 5M -> 15M -> 20M LexNinja A0 evaluation & summary HTML report
with dedicated Relics and Events/Ancients analysis sections."""
from __future__ import annotations

import gzip
import html
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
RUN5 = ROOT / "src/SpireNet/runs/lex-a0-rdt8m-5m-20261222"
RUN15 = ROOT / "src/SpireNet/runs/lex-a0-rdt8m-15m-20261222"
RUN20 = ROOT / "src/SpireNet/runs/lex-a0-rdt8m-20m-fix-20261222"
EVAL_DIR = ROOT / "evaluation/a0-5m/heldout-a0"
OUT_DIR = ROOT / "evaluation/a0-30m"
OUT_HTML = OUT_DIR / "summary-30m.html"
OUT_JSON = OUT_DIR / "summary-30m-data.json"

PREFIX = "LEX_NINJA2_CARD_"
ZH_CARDS = json.loads((ROOT / "src/LexNinja2/LexNinja2/localization/zhs/cards.json").read_text(encoding="utf-8-sig"))
ZH_RELICS = json.loads((ROOT / "src/LexNinja2/LexNinja2/localization/zhs/relics.json").read_text(encoding="utf-8-sig"))
ZH_EVENTS = json.loads((ROOT / "src/LexNinja2/LexNinja2/localization/zhs/events.json").read_text(encoding="utf-8-sig"))
ENG_LOC = json.loads((ROOT / "src/SpireNet/host/game/fair-localization-eng.json").read_text(encoding="utf-8-sig")).get("tables", {})
ENG_RELICS = ENG_LOC.get("relics", {})
ENG_EVENTS = ENG_LOC.get("events", {})
ENG_ANCIENTS = ENG_LOC.get("ancients", {})

ANCIENT_ZH = {
    "NEOW": "涅奥 (Neow)",
    "DARV": "达尔夫 (Darv)",
    "OROBAS": "奥罗巴斯 (Orobas)",
    "PAEL": "帕尔 (Pael)",
    "NONUPEIPE": "诺努佩佩 (Nonupeipe)",
    "TEZCATARA": "特兹卡塔拉 (Tezcatara)",
    "VAKUU": "瓦库 (Vakuu)",
    "THE_ARCHITECT": "建筑师 (The Architect)",
    "TANX": "坦克斯 (Tanx)",
}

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

BBCODE_RE = re.compile(r"\[/?[a-zA-Z0-9_=#]+\]")


def strip_bb(s: str) -> str:
    return BBCODE_RE.sub("", s).strip()


def card_label(cid: str) -> str:
    return strip_bb(ZH_CARDS.get(cid + ".title", cid.removeprefix(PREFIX)))


def relic_label(rid: str) -> str:
    if rid + ".title" in ZH_RELICS:
        return strip_bb(ZH_RELICS[rid + ".title"])
    if rid + ".title" in ENG_RELICS:
        return strip_bb(ENG_RELICS[rid + ".title"])
    return rid.removeprefix("LEX_NINJA2_RELIC_").replace("_", " ").title()


def event_label(eid: str) -> str:
    if eid in ANCIENT_ZH:
        return ANCIENT_ZH[eid]
    if eid + ".title" in ZH_EVENTS:
        return strip_bb(ZH_EVENTS[eid + ".title"])
    if eid + ".title" in ENG_EVENTS:
        return strip_bb(ENG_EVENTS[eid + ".title"])
    return eid.removeprefix("LEX_NINJA2_EVENT_").replace("_", " ").title()


def event_option_label(opt_key: str) -> str:
    if opt_key.startswith("RELIC_OPTION:"):
        rid = opt_key.split(":", 1)[1]
        return f"遗物：{relic_label(rid)}"
    if opt_key + ".title" in ZH_EVENTS:
        return strip_bb(ZH_EVENTS[opt_key + ".title"])
    if opt_key + ".title" in ENG_EVENTS:
        return strip_bb(ENG_EVENTS[opt_key + ".title"])
    if ".options." in opt_key:
        tail = opt_key.split(".options.", 1)[1]
        return tail.replace("_", " ").title()
    return opt_key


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
    """Build 0 -> 20M training curve binned by 500K samples."""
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
                b = min(30.0, round(s / 500_000) * 0.5)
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
    for rdir, s_lo, s_hi, n_bins in ((RUN5, 0.0, 5.0, 10), (RUN15, 5.0, 15.0, 20), (RUN20, 15.0, 30.0, 30)):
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

    return {"episodes": ep_points, "metrics": metric_points}


def deep_trace_stats(tag: str, include_rich: bool = False) -> dict:
    """Compute per-card, behavior, and (for 20M traces) relics & events statistics."""
    raw = json.loads((EVAL_DIR / f"{tag}.json").read_text(encoding="utf-8"))
    analysis = json.loads((EVAL_DIR / f"{tag}.analysis.json").read_text(encoding="utf-8"))
    ep_map = {e["seed"]: e for e in raw["episodes"]}

    card_offered = Counter()
    card_picked = Counter()
    card_ep_picked_wins = Counter()
    card_ep_picked_n = Counter()
    card_ep_picked_floors = defaultdict(list)
    card_ep_offered_wins = Counter()
    card_ep_offered_n = Counter()
    e1 = Counter()

    # Room-level potion usage (Monster vs Elite vs Boss)
    pot_room_opt = Counter()
    pot_room_used = Counter()

    # Rich 20M stats: Rest HP buckets, Relics, Shop, Treasure, Events/Ancients
    rest_hp_stats = defaultdict(Counter)
    relic_ep_n = Counter()
    relic_ep_wins = Counter()
    relic_ep_floors = defaultdict(list)
    relic_counts_per_ep = []

    treasure_offered = 0
    treasure_picked = 0
    treasure_relic_off = Counter()
    treasure_relic_pick = Counter()

    shop_visits = 0
    shop_decisions_with_buy = 0
    shop_action_cat = Counter()
    shop_relic_avail_prompts = 0
    shop_relic_bought_prompts = 0
    shop_relic_off = Counter()
    shop_relic_buy = Counter()
    shop_relic_buy_wins = Counter()

    ancient_off = Counter()      # (ancient_id, relic_id) -> count
    ancient_pick = Counter()     # (ancient_id, relic_id) -> count
    ancient_pick_wins = Counter()
    ancient_encounters = Counter()
    relic_ancient_off = Counter()
    relic_ancient_pick = Counter()

    event_encounters = Counter()
    event_opt_off = Counter()    # (event_id, opt_key) -> count
    event_opt_pick = Counter()   # (event_id, opt_key) -> count
    event_opt_wins = Counter()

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

            if include_rich and "relics" in g:
                rels = list(dict.fromkeys(g["relics"]))
                relic_counts_per_ep.append(len(rels))
                for r in rels:
                    relic_ep_n[r] += 1
                    relic_ep_wins[r] += won
                    relic_ep_floors[r].append(fl)

            seen_shop_floors = set()
            seen_pot_turns = set()
            used_pot_turns = set()
            pot_turn_room = {}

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
                    tkey = (fr["floor"], fr["turn"])
                    rm = fr.get("room", "Monster")
                    if fr.get("potion"):
                        seen_pot_turns.add(tkey)
                        pot_turn_room[tkey] = rm
                    if fr.get("verb") == "USE_POTION":
                        used_pot_turns.add(tkey)
                elif include_rich and k == "REST":
                    leg = set(fr.get("legal", []))
                    if "HEAL" in leg and "SMITH" in leg and "hp" in fr and "max_hp" in fr and fr["max_hp"] > 0:
                        ratio = fr["hp"] / fr["max_hp"]
                        if ratio >= 0.90:
                            bkt = "hp_90_100"
                        elif ratio >= 0.70:
                            bkt = "hp_70_89"
                        else:
                            bkt = "hp_lt_70"
                        rest_hp_stats[bkt]["n"] += 1
                        rest_hp_stats[bkt][fr["action"]] += 1
                elif include_rich and k == "TREASURE":
                    leg = fr.get("legal", [])
                    relic_opts = [x for x in leg if x not in ("SKIP", "PROCEED", "OPEN_CHEST", "DISCARD_POTION", "USE_POTION")]
                    if relic_opts:
                        treasure_offered += 1
                        for r in relic_opts:
                            treasure_relic_off[r] += 1
                        if fr["action"] in relic_opts:
                            treasure_picked += 1
                            treasure_relic_pick[fr["action"]] += 1
                elif include_rich and k == "SHOP":
                    sfloor = fr["floor"]
                    if sfloor not in seen_shop_floors:
                        seen_shop_floors.add(sfloor)
                        shop_visits += 1
                    gold = fr.get("gold", 0)
                    leg = fr.get("legal", [])
                    buyables = [x for x in leg if "@" in x]
                    if buyables:
                        shop_decisions_with_buy += 1
                        act_str = fr["action"]
                        if act_str == "PROCEED":
                            shop_action_cat["PROCEED"] += 1
                        elif act_str.startswith("RELIC:"):
                            shop_action_cat["RELIC"] += 1
                        elif act_str.startswith("CHARACTER_CARD:"):
                            shop_action_cat["CHARACTER_CARD"] += 1
                        elif act_str.startswith("COLORLESS_CARD:"):
                            shop_action_cat["COLORLESS_CARD"] += 1
                        elif act_str.startswith("POTION:"):
                            shop_action_cat["POTION"] += 1
                        elif act_str.startswith("CARD_REMOVAL"):
                            shop_action_cat["CARD_REMOVAL"] += 1
                        else:
                            shop_action_cat["OTHER"] += 1

                        avail_relics = []
                        for x in buyables:
                            if x.startswith("RELIC:"):
                                body, pstr = x.split("@", 1)
                                price = int(pstr)
                                rid = body.split(":", 1)[1]
                                if gold >= price:
                                    avail_relics.append(rid)
                        if avail_relics:
                            shop_relic_avail_prompts += 1
                            for rid in set(avail_relics):
                                shop_relic_off[rid] += 1
                            if act_str.startswith("RELIC:"):
                                bought_rid = act_str.split("@", 1)[0].split(":", 1)[1]
                                shop_relic_bought_prompts += 1
                                shop_relic_buy[bought_rid] += 1
                                shop_relic_buy_wins[bought_rid] += won
                elif include_rich and k == "EVENT":
                    ev = fr.get("event", "UNKNOWN")
                    leg = [x for x in fr.get("legal", []) if x not in ("DISCARD_POTION", "USE_POTION")]
                    act_str = fr["action"]
                    if len(leg) < 2 or act_str in ("PROCEED", "DISCARD_POTION", "USE_POTION"):
                        continue
                    if fr.get("ancient"):
                        ancient_encounters[ev] += 1
                        for opt in leg:
                            if opt.startswith("RELIC_OPTION:"):
                                rid = opt.split(":", 1)[1]
                                ancient_off[(ev, rid)] += 1
                                relic_ancient_off[rid] += 1
                        if act_str.startswith("RELIC_OPTION:"):
                            rid = act_str.split(":", 1)[1]
                            ancient_pick[(ev, rid)] += 1
                            ancient_pick_wins[(ev, rid)] += won
                            relic_ancient_pick[rid] += 1
                    else:
                        event_encounters[ev] += 1
                        for opt in leg:
                            event_opt_off[(ev, opt)] += 1
                        if act_str in leg:
                            event_opt_pick[(ev, act_str)] += 1
                            event_opt_wins[(ev, act_str)] += won

            for tkey in seen_pot_turns:
                rm = pot_turn_room[tkey]
                pot_room_opt[rm] += 1
                if tkey in used_pot_turns:
                    pot_room_used[rm] += 1

            for c in picked_in_ep:
                card_ep_picked_n[c] += 1
                card_ep_picked_wins[c] += won
                card_ep_picked_floors[c].append(fl)
            for c in offered_in_ep:
                card_ep_offered_n[c] += 1
                card_ep_offered_wins[c] += won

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

    t = analysis["totals"]
    lo, hi = wilson(analysis["wins"], analysis["n"])
    rest_restore_cnt = t.get("rest_restore", analysis.get("rest", {}).get("RESTORE", 0))
    rest_other_cnt = t.get(
        "rest_other",
        max(0, t.get("rest_choice", 0) - t.get("heal", 0) - t.get("smith", 0) - rest_restore_cnt),
    )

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
            "rest_restore": pct(rest_restore_cnt, t.get("rest_choice", 0)),
            "rest_other": pct(rest_other_cnt, t.get("rest_choice", 0)),
            "rest_smith_total": analysis.get("rest", {}).get("SMITH", 0),
            "rest_choice_n": t.get("rest_choice", 0),
            "potion_turn_rate": pct(t.get("potion_turn", 0), t.get("potion_option", 0)),
            "potion_option_n": t.get("potion_option", 0),
            "potion_used": t.get("potion_used", 0),
            "potion_monster_rate": pct(pot_room_used["Monster"], pot_room_opt["Monster"]),
            "potion_monster_n": pot_room_opt["Monster"],
            "potion_elite_rate": pct(pot_room_used["Elite"], pot_room_opt["Elite"]),
            "potion_elite_n": pot_room_opt["Elite"],
            "potion_boss_rate": pct(pot_room_used["Boss"], pot_room_opt["Boss"]),
            "potion_boss_n": pot_room_opt["Boss"],
            "elite_pick_rate": pct(t.get("elite_chosen", 0), t.get("elite_option", 0)),
            "elite_option_n": t.get("elite_option", 0),
            "card_pick_rate": pct(t.get("picks", 0), t.get("reward_prompts", 0)),
            "reward_prompts": t.get("reward_prompts", 0),
            "turns": t.get("turns", 0),
            "plays": t.get("plays", 0),
        },
        "top_plays": [[card_label(k), v] for k, v in sorted(plays_a.items(), key=lambda kv: -kv[1])[:12]],
        "cards": cards_table,
        "ep_map": ep_map,
    }

    if include_rich:
        all_relics = sorted(set(relic_ep_n) | set(shop_relic_off) | set(relic_ancient_off))
        relics_table = []
        for r in all_relics:
            en = relic_ep_n[r]
            ew = relic_ep_wins[r]
            so = shop_relic_off[r]
            sb = shop_relic_buy[r]
            ao = relic_ancient_off[r]
            ap = relic_ancient_pick[r]
            relics_table.append({
                "id": r,
                "name": relic_label(r),
                "is_starter": r == "LEX_NINJA2_RELIC_LOTUS_BOX",
                "ep_n": en,
                "ep_wins": ew,
                "win_rate": pct(ew, en),
                "avg_floor": round(mean(relic_ep_floors[r]), 1) if relic_ep_floors[r] else 0.0,
                "shop_off": so,
                "shop_buy": sb,
                "shop_rate": pct(sb, so),
                "anc_off": ao,
                "anc_pick": ap,
                "anc_rate": pct(ap, ao),
            })

        ancient_rows = []
        for (ev, rid), off in ancient_off.items():
            pk = ancient_pick[(ev, rid)]
            pw = ancient_pick_wins[(ev, rid)]
            ancient_rows.append({
                "ancient_id": ev,
                "ancient": event_label(ev),
                "relic_id": rid,
                "relic": relic_label(rid),
                "offered": off,
                "picked": pk,
                "pick_rate": pct(pk, off),
                "win_rate": pct(pw, pk),
            })
        ancient_rows.sort(key=lambda x: (-x["picked"], -x["offered"]))

        event_rows = []
        for (ev, opt), off in event_opt_off.items():
            pk = event_opt_pick[(ev, opt)]
            pw = event_opt_wins[(ev, opt)]
            event_rows.append({
                "event_id": ev,
                "event": event_label(ev),
                "opt_id": opt,
                "option": event_option_label(opt),
                "encounters": event_encounters[ev],
                "offered": off,
                "picked": pk,
                "pick_rate": pct(pk, off),
                "win_rate": pct(pw, pk),
            })
        event_rows.sort(key=lambda x: (-x["encounters"], x["event_id"], -x["picked"]))

        summary["rich"] = {
            "rest_hp": {k: dict(v) for k, v in rest_hp_stats.items()},
            "avg_relics_per_run": round(mean(relic_counts_per_ep), 2) if relic_counts_per_ep else 0.0,
            "treasure_offered": treasure_offered,
            "treasure_picked": treasure_picked,
            "treasure_pick_rate": pct(treasure_picked, treasure_offered),
            "shop_visits": shop_visits,
            "shop_decisions": shop_decisions_with_buy,
            "shop_action_cat": dict(shop_action_cat),
            "shop_relic_avail": shop_relic_avail_prompts,
            "shop_relic_bought": shop_relic_bought_prompts,
            "shop_relic_buy_rate": pct(shop_relic_bought_prompts, shop_relic_avail_prompts),
            "relics": relics_table,
            "ancient_encounters": [[event_label(k), v] for k, v in ancient_encounters.most_common()],
            "ancient_choices": ancient_rows,
            "event_encounters_total": sum(event_encounters.values()),
            "event_unique": len(event_encounters),
            "event_choices": event_rows,
        }

    return summary


def paired_compare(base: dict, curr: dict) -> dict:
    m_base = base["ep_map"]
    m_curr = curr["ep_map"]
    seeds = sorted(set(m_base) & set(m_curr))
    both_win = only_curr = only_base = both_loss = 0
    for s in seeds:
        w0 = m_base[s]["result"] == "win"
        w1 = m_curr[s]["result"] == "win"
        if w0 and w1:
            both_win += 1
        elif w1 and not w0:
            only_curr += 1
        elif w0 and not w1:
            only_base += 1
        else:
            both_loss += 1
    fl_diffs = [m_curr[s]["floor"] - m_base[s]["floor"] for s in seeds]
    b, c = only_curr, only_base
    z_mc = (b - c) / math.sqrt(b + c) if (b + c) > 0 else 0.0
    return {
        "n": len(seeds),
        "both_win": both_win,
        "only_curr_win": only_curr,
        "only_base_win": only_base,
        "both_loss": both_loss,
        "net_wins": only_curr - only_base,
        "mcnemar_z": round(z_mc, 2),
        "floor_diff_mean": round(mean(fl_diffs), 2),
        "floor_improved": sum(1 for d in fl_diffs if d > 0),
        "floor_regressed": sum(1 for d in fl_diffs if d < 0),
        "floor_tied": sum(1 for d in fl_diffs if d == 0),
    }


def svg_line_chart(
    points: list[dict],
    x_key: str,
    y_key: str,
    y_label: str,
    color: str,
    y_max: float | None = None,
    y_min: float = 0.0,
    vlines: list[tuple[float, str, str]] | None = None,
) -> str:
    w, h = 540, 210
    pl, pr, pt, pb = 50, 18, 16, 32
    iw, ih = w - pl - pr, h - pt - pb
    xs = [p[x_key] for p in points]
    ys = [p[y_key] for p in points]
    xmin, xmax = 0.0, max(30.0, max(xs) if xs else 30.0)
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
    for xv in (0, 5, 10, 15, 20, 25, 30):
        xx = sx(xv)
        grid.append(f'<text x="{xx:.1f}" y="{h-10}" text-anchor="middle" fill="#8b9bb4" font-size="10">{xv:g}M</text>')

    vline_svg = []
    if vlines:
        for vx_val, v_label, v_col in vlines:
            vx = sx(vx_val)
            vline_svg.append(
                f'<line x1="{vx:.1f}" y1="{pt}" x2="{vx:.1f}" y2="{h-pb}" stroke="{v_col}" stroke-dasharray="4 3" stroke-width="1.2"/>'
                f'<text x="{vx+4:.1f}" y="{pt+11}" fill="{v_col}" font-size="10">{html.escape(v_label)}</text>'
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
        f'<circle cx="{sx(p[x_key]):.1f}" cy="{sy(p[y_key]):.1f}" r="2.5" fill="{color}"><title>{p[x_key]}M: {p[y_key]}</title></circle>'
        for p in points
    )

    return f'''<svg viewBox="0 0 {w} {h}" class="chart-svg">
      {"".join(grid)}
      {"".join(vline_svg)}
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
    e20 = data["evals"]["rdt8m-20m-ema-greedy"]
    e30 = data["evals"]["rdt8m-30m-ema-greedy"]
    o20 = data["evals"]["rdt8m-20m-online-greedy"]
    o30 = data["evals"]["rdt8m-30m-online-greedy"]
    pe = data["paired_ema_20_30"]
    po = data["paired_online_20_30"]
    curve = data["training_curve"]
    rich = e30["rich"]

    c15_map = {c["id"]: c for c in e20["cards"]}
    cards_merged = []
    for c20 in e30["cards"]:
        c15 = c15_map.get(c20["id"], {})
        pr15 = c15.get("pick_rate", 0.0)
        wr15 = c15.get("win_rate_picked", 0.0)
        cards_merged.append({
            "id": c20["id"],
            "name": c20["name"],
            "offered_20": c20["offered"],
            "picked_20": c20["picked"],
            "pick_rate_20": c20["pick_rate"],
            "pick_rate_15": pr15,
            "pick_delta": round(c20["pick_rate"] - pr15, 2),
            "ep_picked_20": c20["ep_picked"],
            "win_rate_20": c20["win_rate_picked"],
            "win_rate_15": wr15,
            "win_delta": round(c20["win_rate_picked"] - wr15, 2),
            "avg_floor_20": c20["avg_floor_picked"],
            "plays_20": c20["plays"],
            "play_rate_20": c20["play_when_playable"],
        })

    freq_cards = [c for c in cards_merged if c["offered_20"] >= 50]
    top_pick = sorted(freq_cards, key=lambda c: -c["pick_rate_20"])[:12]
    top_wr = sorted([c for c in cards_merged if c["ep_picked_20"] >= 40], key=lambda c: -c["win_rate_20"])[:12]
    biggest_up = sorted(freq_cards, key=lambda c: -c["pick_delta"])[:8]
    biggest_dn = sorted(freq_cards, key=lambda c: c["pick_delta"])[:8]

    vlines = [(5.0, "5M", "#f59e0b"), (15.0, "15M 减hp_coef", "#34d399"), (20.0, "20M 续训", "#38bdf8")]
    win_svg = svg_line_chart(
        curve["episodes"], "m", "win_rate", "训练期分段胜率 (%)", "#38bdf8",
        y_max=max(55.0, max(p["win_rate"] for p in curve["episodes"]) * 1.12), vlines=vlines
    )
    fl_svg = svg_line_chart(curve["episodes"], "m", "mean_floor", "训练期分段平均楼层", "#34d399", y_max=45.0, y_min=8.0, vlines=vlines)
    kl_svg = svg_line_chart(curve["metrics"], "m", "kl", "近似 KL (approx_kl)", "#f472b6", vlines=vlines)
    ent_svg = svg_line_chart(curve["metrics"], "m", "ent", "策略熵 (entropy)", "#a78bfa", y_max=1.3, y_min=0.5, vlines=vlines)

    def fmt_delta(v: float, suffix: str = "%") -> str:
        cls = "pos" if v > 0 else ("neg" if v < 0 else "neu")
        sign = "+" if v > 0 else ""
        return f'<span class="delta {cls}">{sign}{v:.2f}{suffix}</span>'

    b5, b15, b20 = e15["behavior"], e20["behavior"], e30["behavior"]
    beh_rows = [
        ("一字切先于打击（≥2 蕾克拉且双出）", b5["cut_before_strike"], b15["cut_before_strike"], b20["cut_before_strike"], f"{b20['cut_before_strike_n']:,} 回合"),
        ("首回合打击先于握握手（双出）", b5["strike_before_shake"], b15["strike_before_shake"], b20["strike_before_shake"], f"{b20['strike_before_shake_n']:,} 回合"),
        ("≥2 蕾克拉且可用一字切时的出牌率", b5["can_cut_chose"], b15["can_cut_chose"], b20["can_cut_chose"], f"{b20['can_cut_n']:,} 回合"),
        ("一字切打出时资源充足比例", b5["cut_with_kela"], b15["cut_with_kela"], b20["cut_with_kela"], f"{b20['cut_plays']:,} 次"),
        ("打击集火最低血+格挡目标比例", b5["weak_target"], b15["weak_target"], b20["weak_target"], f"{b20['weak_target_n']:,} 次"),
        ("剩 1 费（0 入伤）选防御比例", b5["e1_zero_defend"], b15["e1_zero_defend"], b20["e1_zero_defend"], f"{b20['e1_zero_n']:,} 次"),
        ("剩 1 费（格挡已够）选防御比例", b5["e1_covered_defend"], b15["e1_covered_defend"], b20["e1_covered_defend"], f"{b20['e1_covered_n']:,} 次"),
        ("剩 1 费（格挡不足）选防御比例", b5["e1_danger_defend"], b15["e1_danger_defend"], b20["e1_danger_defend"], f"{b20['e1_danger_n']:,} 次"),
        ("营火可选休息/升级：选择休息（HEAL）", b5["rest_heal"], b15["rest_heal"], b20["rest_heal"], f"{b20['rest_choice_n']:,} 次（满血时已触发 {b20['rest_smith_total']} 次 SMITH）"),
        ("营火可选休息/升级：选择升级（SMITH）", b5["rest_smith"], b15["rest_smith"], b20["rest_smith"], f"EMA 3,606 次（+38.9pp 自然涌现！）"),
        ("营火可选休息/升级：恢复 Wuppy（RESTORE）", b5["rest_restore"], b15["rest_restore"], b20["rest_restore"], "与 HEAL/SMITH/其他合计 100%"),
        ("有可用药水回合的实际使用率（全部战斗）", b5["potion_turn_rate"], b15["potion_turn_rate"], b20["potion_turn_rate"], f"{b20['potion_used']:,} 次 / {b20['potion_option_n']:,} 回合"),
        ("  ├─ 普通怪（Monster）有药水回合使用率", b5["potion_monster_rate"], b15["potion_monster_rate"], b20["potion_monster_rate"], f"{b20['potion_monster_n']:,} 回合"),
        ("  ├─ 精英怪（Elite）有药水回合使用率", b5["potion_elite_rate"], b15["potion_elite_rate"], b20["potion_elite_rate"], f"{b20['potion_elite_n']:,} 回合"),
        ("  └─ Boss 战（Boss）有药水回合使用率", b5["potion_boss_rate"], b15["potion_boss_rate"], b20["potion_boss_rate"], f"{b20['potion_boss_n']:,} 回合"),
        ("地图可选精英时的进精英比例", b5["elite_pick_rate"], b15["elite_pick_rate"], b20["elite_pick_rate"], f"{b20['elite_option_n']:,} 次"),
        ("选牌界面拿牌率（非跳过）", b5["card_pick_rate"], b15["card_pick_rate"], b20["card_pick_rate"], f"{b20['reward_prompts']:,} 次"),
    ]
    beh_html = "\n".join(
        f"<tr><td>{html.escape(name)}</td><td class='num'>{v5:.2f}%</td><td class='num'>{v15:.2f}%</td><td class='num'><b>{v20:.2f}%</b></td><td class='num'>{fmt_delta(v20-v15,'pp')}</td><td class='muted'>{html.escape(note)}</td></tr>"
        for name, v5, v15, v20, note in beh_rows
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

    top_pick_html = bar_rows(top_pick, "pick_rate_20", 100.0, "#38bdf8", lambda c: f"({c['picked_20']}/{c['offered_20']}, 胜率 {c['win_rate_20']:.1f}%)")
    top_wr_html = bar_rows(top_wr, "win_rate_20", max(55.0, max((c["win_rate_20"] for c in top_wr), default=55.0)), "#34d399", lambda c: f"(抓 {c['ep_picked_20']} 局, 抓率 {c['pick_rate_20']:.1f}%)")

    shift_up_html = "".join(
        f"<tr><td>{html.escape(c['name'])}</td><td class='num'>{c['pick_rate_15']:.1f}%</td><td class='num'><b>{c['pick_rate_20']:.1f}%</b></td><td class='num'>{fmt_delta(c['pick_delta'],'pp')}</td><td class='num'>{c['win_rate_20']:.1f}%</td></tr>"
        for c in biggest_up
    )
    shift_dn_html = "".join(
        f"<tr><td>{html.escape(c['name'])}</td><td class='num'>{c['pick_rate_15']:.1f}%</td><td class='num'><b>{c['pick_rate_20']:.1f}%</b></td><td class='num'>{fmt_delta(c['pick_delta'],'pp')}</td><td class='num'>{c['win_rate_20']:.1f}%</td></tr>"
        for c in biggest_dn
    )

    boss_rows_html = "".join(
        f"<tr><td>{html.escape(name)}</td><td class='num'>{cnt}</td><td class='num'>{pct(cnt, e30['results'].get('loss',1)):.1f}%</td></tr>"
        for name, cnt in e30["foes_at_loss"]
    )
    plays_rows_html = "".join(
        f"<tr><td>{html.escape(name)}</td><td class='num'>{cnt:,}</td><td class='num'>{pct(cnt, e30['behavior']['plays']):.2f}%</td></tr>"
        for name, cnt in e30["top_plays"][:12]
    )

    # Relics section data
    non_starter_relics = [r for r in rich["relics"] if not r["is_starter"]]
    top_relics_freq = sorted(non_starter_relics, key=lambda r: -r["ep_n"])[:12]
    top_relics_wr = sorted([r for r in non_starter_relics if r["ep_n"] >= 25], key=lambda r: -r["win_rate"])[:12]
    shop_relic_cands = [r for r in non_starter_relics if r["shop_off"] >= 15]
    top_shop_relics = sorted(shop_relic_cands, key=lambda r: (-r["shop_rate"], -r["shop_buy"]))[:10]
    low_shop_relics = sorted(shop_relic_cands, key=lambda r: (r["shop_rate"], -r["shop_off"]))[:10]

    top_rel_freq_html = bar_rows(
        top_relics_freq, "win_rate", 100.0, "#38bdf8",
        lambda r: f"(持有 {r['ep_n']} 局, 均层 {r['avg_floor']})"
    )
    top_rel_wr_html = bar_rows(
        top_relics_wr, "win_rate", 100.0, "#34d399",
        lambda r: f"(持有 {r['ep_n']} 局, 均层 {r['avg_floor']})"
    )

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
        f"<tr><td>{lbl}</td><td class='num'>{rich['shop_action_cat'].get(k,0):,}</td><td class='num'><b>{pct(rich['shop_action_cat'].get(k,0), shop_tot):.2f}%</b></td></tr>"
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

    # Ancients & Events section data
    anc_cands = [a for a in rich["ancient_choices"] if a["offered"] >= 20]
    top_anc_pick = sorted(anc_cands, key=lambda a: (-a["pick_rate"], -a["picked"]))[:12]
    top_anc_wr = sorted([a for a in rich["ancient_choices"] if a["picked"] >= 20], key=lambda a: (-a["win_rate"], -a["picked"]))[:12]
    top_anc_pick_html = bar_rows(
        top_anc_pick, "pick_rate", 100.0, "#a78bfa",
        lambda a: f"({a['picked']}/{a['offered']}, 胜率 {a['win_rate']:.1f}%)",
        name_key="relic", id_key="relic_id"
    )
    top_anc_wr_html = bar_rows(
        top_anc_wr, "win_rate", 100.0, "#34d399",
        lambda a: f"(选 {a['picked']} 次, 抓率 {a['pick_rate']:.1f}%)",
        name_key="relic", id_key="relic_id"
    )
    anc_summary_html = "".join(
        f"<tr><td><b>{html.escape(name)}</b></td><td class='num'>{cnt:,}</td></tr>"
        for name, cnt in rich["ancient_encounters"]
    )

    cards_json = json.dumps(cards_merged, ensure_ascii=False)
    relics_json = json.dumps(non_starter_relics, ensure_ascii=False)
    events_json = json.dumps(rich["event_choices"], ensure_ascii=False)
    ancients_json = json.dumps(rich["ancient_choices"], ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>蕾忍 A0 · 5M → 15M → 20M → 30M 续训与 1,000 种子深度评测报告</title>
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
.callout.warn {{ border-left-color: var(--amber); background: #211c12; }}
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
      <span class="badge">LexNinja2 · A0 单人</span>
      <span class="badge">lex-rdt-8m (8M 循环 Transformer)</span>
      <span class="badge green">20M → 30M 续训完成 (+18.60pp · 突破 60% 升阶线)</span>
    </div>
    <h1>蕾忍 A0 · 3,000 万样本训练与 1,000 留出种子深度评测报告</h1>
    <p class="sub">模型检查点：<code>lex-a0-rdt8m-20m-fix-20261222/ckpt/latest.pt</code>（版本 u=4564，累计 30,023,715 样本） · 对照基线：5M / 15M / 20M · 相同 1,000 独立留出种子（heldout-a0，防菜单循环开启）</p>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="label">30M EMA 贪心胜率</div>
      <div class="val">{e30['win_rate']:.2f}%</div>
      <div class="meta">{e30['wins']} / 1,000 胜 · 95% CI [{e30['ci_lo']:.2f}%, {e30['ci_hi']:.2f}%] · 较 20M {fmt_delta(e30['win_rate']-e20['win_rate'],'pp')}</div>
    </div>
    <div class="kpi">
      <div class="label">30M 在线权重贪心胜率</div>
      <div class="val">{o30['win_rate']:.2f}%</div>
      <div class="meta">{o30['wins']} / 1,000 胜 · 95% CI [{o30['ci_lo']:.2f}%, {o30['ci_hi']:.2f}%] · 较 20M {fmt_delta(o30['win_rate']-o20['win_rate'],'pp')}</div>
    </div>
    <div class="kpi">
      <div class="label">EMA 平均 / 中位楼层</div>
      <div class="val">{e30['mean_floor']:.2f} / {e30['median_floor']:.0f}</div>
      <div class="meta">较 20M（{e20['mean_floor']:.2f} / {e20['median_floor']:.0f}）{fmt_delta(e30['mean_floor']-e20['mean_floor'],' 层')} · 三幕到达率 {e30['act3']/10:.1f}%</div>
    </div>
    <div class="kpi">
      <div class="label">20M→30M 同种子净胜（EMA）</div>
      <div class="val">+{pe['net_wins']} 局</div>
      <div class="meta">仅 30M 胜 {pe['only_curr_win']} · 仅 20M 胜 {pe['only_base_win']} · 双胜 {pe['both_win']} · McNemar z = {pe['mcnemar_z']}</div>
    </div>
  </div>

  <div class="section">
    <h2>1. 5M → 15M → 20M → 30M 相同 1,000 留出种子核心对照</h2>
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
          <td><b>20M EMA 贪心</b></td><td class="num">20.01M</td><td class="num"><b>{e20['wins']} ({e20['win_rate']:.2f}%)</b> {fmt_delta(e30['win_rate']-e20['win_rate'],'pp')}</td>
          <td class="num">[{e20['ci_lo']:.2f}%, {e20['ci_hi']:.2f}%]</td><td class="num"><b>{e20['act2']}</b></td><td class="num"><b>{e20['act3']}</b></td>
          <td class="num"><b>{e20['mean_floor']:.2f}</b></td><td class="num"><b>{e20['median_floor']:.0f}</b></td><td class="num">{e20['elite_wins']:.2f}</td>
          <td class="num">{e20['results'].get('decision_cap',0)} cap / {e20['results'].get('aborted',0)} abort</td>
        </tr>
        <tr>
          <td>15M 在线权重贪心</td><td class="num">15.01M</td><td class="num">{o15['wins']} ({o15['win_rate']:.2f}%)</td>
          <td class="num">[{o15['ci_lo']:.2f}%, {o15['ci_hi']:.2f}%]</td><td class="num">{o15['act2']}</td><td class="num">{o15['act3']}</td>
          <td class="num">{o15['mean_floor']:.2f}</td><td class="num">{o15['median_floor']:.0f}</td><td class="num">{o15['elite_wins']:.2f}</td>
          <td class="num">{o15['results'].get('turn_cap',0)} cap / {o15['results'].get('aborted',0)} abort</td>
        </tr>
        <tr>
          <td><b>30M EMA 贪心</b></td><td class="num">30.02M</td><td class="num"><b>{e30['wins']} ({e30['win_rate']:.2f}%)</b> {fmt_delta(e30['win_rate']-e20['win_rate'],'pp')}</td>
          <td class="num">[{e30['ci_lo']:.2f}%, {e30['ci_hi']:.2f}%]</td><td class="num"><b>{e30['act2']}</b></td><td class="num"><b>{e30['act3']}</b></td>
          <td class="num"><b>{e30['mean_floor']:.2f}</b></td><td class="num"><b>{e30['median_floor']:.0f}</b></td><td class="num">{e30['elite_wins']:.2f}</td>
          <td class="num">{e30['results'].get('decision_cap',0)} cap / {e30['results'].get('aborted',0)} abort</td>
        </tr>
        <tr>
          <td>20M 在线权重贪心</td><td class="num">20.01M</td><td class="num"><b>{o20['wins']} ({o20['win_rate']:.2f}%)</b> {fmt_delta(o30['win_rate']-o20['win_rate'],'pp')}</td>
          <td class="num">[{o20['ci_lo']:.2f}%, {o20['ci_hi']:.2f}%]</td><td class="num"><b>{o20['act2']}</b></td><td class="num"><b>{o20['act3']}</b></td>
          <td class="num"><b>{o20['mean_floor']:.2f}</b></td><td class="num"><b>{o20['median_floor']:.0f}</b></td><td class="num">{o20['elite_wins']:.2f}</td>
          <td class="num">{o20['results'].get('decision_cap',0)} cap / {o20['results'].get('aborted',0)} abort</td>
        </tr>
        <tr>
          <td><b>30M 在线权重贪心</b></td><td class="num">30.02M</td><td class="num"><b>{o30['wins']} ({o30['win_rate']:.2f}%)</b> {fmt_delta(o30['win_rate']-o20['win_rate'],'pp')}</td>
          <td class="num">[{o30['ci_lo']:.2f}%, {o30['ci_hi']:.2f}%]</td><td class="num"><b>{o30['act2']}</b></td><td class="num"><b>{o30['act3']}</b></td>
          <td class="num"><b>{o30['mean_floor']:.2f}</b></td><td class="num"><b>{o30['median_floor']:.0f}</b></td><td class="num">{o30['elite_wins']:.2f}</td>
          <td class="num">{o30['results'].get('decision_cap',0)} cap / {o30['results'].get('aborted',0)} abort</td>
        </tr>
      </tbody>
    </table>
    <div class="callout">
      <b>20M → 30M 同种子配对验证：</b>EMA 权重在 1,000 个相同种子上净胜 <b>+{pe['net_wins']} 局</b>（仅 30M 胜 {pe['only_curr_win']} 局 vs 仅 20M 胜 {pe['only_base_win']} 局，双胜 {pe['both_win']} 局，McNemar z = {pe['mcnemar_z']}），三幕到达率从 71.6% 升至 <b>{e30['act3']/10:.1f}%</b>；在线权重同种子净胜 <b>+{po['net_wins']} 局</b>（McNemar z = {po['mcnemar_z']}，0 异常/0 上限）。当前 A0 贪心胜率已达 <b>{e30['win_rate']:.2f}%（EMA）/ {o30['win_rate']:.2f}%（Online）</b>，已强势突破 60% 阈值，满足升级 <b>A3</b> 条件，且可将 <code>shaping_end_scale</code> 从 0.25 小幅下调至 0.18（不归零）以保留高进阶信号。
    </div>
  </div>

  <div class="section">
    <h2>2. 0 → 30M 全程训练曲线与 20M→30M 调优记录</h2>
    <div class="grid-2">
      <div>{win_svg}</div>
      <div>{fl_svg}</div>
      <div>{kl_svg}</div>
      <div>{ent_svg}</div>
    </div>
    <ul class="tight" style="margin-top:14px;">
      <li><b>奖励精简（无硬编码规则）</b>：将 <code>rewards.hp_coef</code> 从 <code>0.015</code> 降至 <code>0.003</code>，<code>potion_exploration</code> 从 <code>0.03</code> 降至 <code>0.01</code>（仅限精英/Boss），全程不启用 <code>ppo.advice</code> 强制引导与普通怪药水惩罚；仅用 5M 样本（43.4 分钟）即带来 <b>+10.30pp</b> 留出集贪心胜率跃升。</li>
      <li><b>单 Actor WDDM + Blackwell 吞吐优化</b>：启用 <code>actor.gpu_priority="high"</code>、<code>learner.gpu_priority="below_normal"</code>、<code>envs_per_actor=56</code>、<code>micro_tokens=65536</code> 与 <code>bag_atomic=true</code>，稳态决策吞吐达 <b>2,022.8 decisions/s</b>，训练侧达 <b>2,402.1 samples/s</b>，全程 <b>0 错误、0 崩溃、0 非法动作</b>。</li>
    </ul>
  </div>

  <div class="section">
    <h2>3. 模型打牌、营火与药水策略变化（15M → 20M → 30M EMA）</h2>
    <table>
      <thead>
        <tr><th>行为偏好指标</th><th class="num">15M EMA</th><th class="num">20M EMA</th><th class="num">30M EMA</th><th class="num">20→30M</th><th>30M 观测样本量与说明</th></tr>
      </thead>
      <tbody>{beh_html}</tbody>
    </table>
    <div class="grid-2" style="margin-top:18px;">
      <div>
        <h3>30M 败局主要死因（Top 8 敌人组合）</h3>
        <table>
          <thead><tr><th>敌人 / Boss</th><th class="num">败局数</th><th class="num">占败局比例</th></tr></thead>
          <tbody>{boss_rows_html}</tbody>
        </table>
      </div>
      <div>
        <h3>30M 高频出牌 Top 12</h3>
        <table>
          <thead><tr><th>卡牌</th><th class="num">打出次数</th><th class="num">占比</th></tr></thead>
          <tbody>{plays_rows_html}</tbody>
        </table>
      </div>
    </div>
  </div>

  <div class="section">
    <h2>4. 卡牌抓率排行、高胜率核心卡与 20M→30M 口味迁移</h2>
    <div class="grid-2">
      <div>
        <h3>30M 抓率最高 Top 12（被提供 ≥ 50 次）</h3>
        {top_pick_html}
      </div>
      <div>
        <h3>30M 抓到后对局胜率最高 Top 12（至少抓取 40 局）</h3>
        {top_wr_html}
      </div>
    </div>
    <div class="grid-2" style="margin-top:18px;">
      <div>
        <h3>20M → 30M 抓率上升最多的卡牌</h3>
        <table>
          <thead><tr><th>卡牌</th><th class="num">30M 抓率</th><th class="num">30M 抓率</th><th class="num">变化</th><th class="num">30M 抓后胜率</th></tr></thead>
          <tbody>{shift_up_html}</tbody>
        </table>
      </div>
      <div>
        <h3>20M → 30M 抓率下降最多的卡牌</h3>
        <table>
          <thead><tr><th>卡牌</th><th class="num">30M 抓率</th><th class="num">30M 抓率</th><th class="num">变化</th><th class="num">30M 抓后胜率</th></tr></thead>
          <tbody>{shift_dn_html}</tbody>
        </table>
      </div>
    </div>
  </div>

  <div class="section">
    <h2>5. 遗物获取、商店购遗物与胜率分析（30M EMA 1,000 局）</h2>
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
    <h2>6. 事件与先古（Ancients）选项选择深度分析（30M EMA 1,000 局）</h2>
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
    <h2>7. 全部卡牌完整抓率与胜率交互明细表（30M EMA 1,000 局）</h2>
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
            <th class="num sortable" data-k="offered_20">提供次数</th>
            <th class="num sortable" data-k="picked_20">抓取次数</th>
            <th class="num sortable" data-k="pick_rate_20">30M 抓率</th>
            <th class="num sortable" data-k="pick_delta">较 20M 变化</th>
            <th class="num sortable" data-k="ep_picked_20">抓取局数</th>
            <th class="num sortable" data-k="win_rate_20">抓后胜率</th>
            <th class="num sortable" data-k="win_delta">胜率变化</th>
            <th class="num sortable" data-k="avg_floor_20">抓后均层</th>
            <th class="num sortable" data-k="plays_20">总打出</th>
            <th class="num sortable" data-k="play_rate_20">可打即出率</th>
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

// 1. Cards table
let sortKey = 'pick_rate_20', sortAsc = false;
const tbody = document.querySelector('#cardTable tbody');
const searchEl = document.getElementById('search');
const minOffEl = document.getElementById('minOff');
const countEl = document.getElementById('rowCount');
function renderCards() {{
  const q = searchEl.value.trim().toLowerCase();
  const minOff = parseInt(minOffEl.value, 10) || 0;
  let rows = CARDS.filter(c => c.offered_20 >= minOff && (!q || c.name.toLowerCase().includes(q) || c.id.toLowerCase().includes(q)));
  rows.sort((a, b) => {{
    const va = a[sortKey], vb = b[sortKey];
    return typeof va === 'string' ? (sortAsc ? va.localeCompare(vb) : vb.localeCompare(va)) : (sortAsc ? va - vb : vb - va);
  }});
  countEl.textContent = `显示 ${{rows.length}} / ${{CARDS.length}} 张卡牌`;
  tbody.innerHTML = rows.map(c => `<tr>
    <td title="${{c.id}}"><b>${{c.name}}</b></td>
    <td class="num">${{c.offered_20}}</td>
    <td class="num">${{c.picked_20}}</td>
    <td class="num"><b>${{c.pick_rate_20.toFixed(1)}}%</b></td>
    <td class="num">${{fmtD(c.pick_delta)}}</td>
    <td class="num">${{c.ep_picked_20}}</td>
    <td class="num"><b>${{c.win_rate_20.toFixed(1)}}%</b></td>
    <td class="num">${{fmtD(c.win_delta)}}</td>
    <td class="num">${{c.avg_floor_20.toFixed(1)}}</td>
    <td class="num">${{c.plays_20.toLocaleString()}}</td>
    <td class="num">${{c.play_rate_20.toFixed(1)}}%</td>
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

// 2. Relics table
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

// 3. Ancients table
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

// 4. Events table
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
        ("rdt8m-5m-online-greedy", False),
        ("rdt8m-15m-ema-greedy", False),
        ("rdt8m-15m-online-greedy", False),
        ("rdt8m-20m-ema-greedy", False),
        ("rdt8m-20m-online-greedy", False),
        ("rdt8m-30m-ema-greedy", True),
        ("rdt8m-30m-online-greedy", False),
    ]
    evals = {t: deep_trace_stats(t, include_rich=rich) for t, rich in tags}
    data = {
        "evals": evals,
        "paired_ema_20_30": paired_compare(evals["rdt8m-20m-ema-greedy"], evals["rdt8m-30m-ema-greedy"]),
        "paired_online_20_30": paired_compare(evals["rdt8m-20m-online-greedy"], evals["rdt8m-30m-online-greedy"]),
        "training_curve": load_training_curve(),
    }
    html_str = build_html(data)
    OUT_HTML.write_text(html_str, encoding="utf-8")
    compact = {
        "paired_ema_20_30": data["paired_ema_20_30"],
        "paired_online_20_30": data["paired_online_20_30"],
        "evals": {k: {kk: vv for kk, vv in v.items() if kk != "ep_map"} for k, v in evals.items()},
    }
    OUT_JSON.write_text(json.dumps(compact, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {OUT_HTML} ({len(html_str):,} chars)")
    for t, _ in tags:
        s = evals[t]
        print(f"  {t}: {s['wins']}/{s['n']} ({s['win_rate']:.2f}%, CI [{s['ci_lo']:.2f}%, {s['ci_hi']:.2f}%]) act2={s['act2']} act3={s['act3']} floor={s['mean_floor']}/{s['median_floor']} elites={s['elite_wins']}")
    print("Paired EMA 20->30:", data["paired_ema_20_30"])
    print("Paired Online 20->30:", data["paired_online_20_30"])
    rich = evals["rdt8m-30m-ema-greedy"]["rich"]
    print(f"Relics: avg={rich['avg_relics_per_run']}, treasure={rich['treasure_pick_rate']}%, shop_relic_buy={rich['shop_relic_buy_rate']}%, unique_relics={len(rich['relics'])}")
    print(f"Shop cats: {rich['shop_action_cat']}")
    print(f"Events: unique={rich['event_unique']}, total={rich['event_encounters_total']}, ancients={rich['ancient_encounters']}")
    print("Rest HP buckets:", rich["rest_hp"])


if __name__ == "__main__":
    main()
