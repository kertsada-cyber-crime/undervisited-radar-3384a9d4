#!/usr/bin/env python3
"""Undervisited Radar — rank the next Roblox breakout.

Reads one snapshot (MAKEFUN_INPUT_DIR/<id>.in) and writes a ranked shortlist
of at most 10 eligible game ids (visits < 25,000) to
MAKEFUN_OUTPUT_DIR/<id>.out. Offline, deterministic, no network.

Method: per-game features from the 14-day visit series, an ensemble of a
gradient-boosted tree model and a logistic regression (weights fitted offline,
stored in model.json), Platt calibration, an adaptive pick count, and a
platform-wide gate that outputs an empty list in weeks where nothing breaks
out. Names, creators, ids and dates carry no signal and are never used.
"""

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_VISITS = 25000
MAX_PICKS = 10
WINDOW = 14
GATE_PLAT = 1.075
GATE_RECENT = 1.09
GATE_BIG = 0.89
GATE_MED_ELIG = 0.95
MIN_PICK_PROB = 0.03
SMALL_SNAPSHOT = 20
SMALL_TOP_MIN = 0.10


def safe_log10(x):
    return math.log10(x) if x > 0 else 0.0


def safe_log(x):
    return math.log(x) if x > 0 else 0.0


def median(vals):
    vals = sorted(vals)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return vals[mid]
    return 0.5 * (vals[mid - 1] + vals[mid])


def loglin_fit(days):
    """Least-squares fit of log(daily) on day index over nonzero days.

    Returns (slope_per_day, r_squared). Flat / degenerate series give 0.
    """
    pts = [(i, math.log(v)) for i, v in enumerate(days) if v > 0]
    if len(pts) < 2:
        return 0.0, 0.0
    n = len(pts)
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] * p[0] for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    den = n * sxx - sx * sx
    if den == 0:
        return 0.0, 0.0
    slope = (n * sxy - sx * sy) / den
    intercept = (sy - slope * sx) / n
    mean_y = sy / n
    ss_tot = sum((p[1] - mean_y) ** 2 for p in pts)
    ss_res = sum((p[1] - (intercept + slope * p[0])) ** 2 for p in pts)
    if ss_tot <= 0:
        return slope, 0.0
    return slope, max(0.0, min(1.0, 1.0 - ss_res / ss_tot))


def game_features(game):
    """Feature vector for one game record, in the model's feature order.

    Order: proj_gain, lv, slope, slope7, lrecent, lratio, lfav, lsess,
    lage, spike, r2, lvisits, nz_frac, last1.
    """
    daily = [float(v) for v in game.get("daily_visits", [])][-WINDOW:]
    if not daily:
        daily = [0.0]
    visits = float(game.get("visits", 0) or 0)
    fav = float(game.get("favorites", 0) or 0)
    sess = float(game.get("avg_session_min", 0) or 0)
    age = float(game.get("days_since_release", 1) or 1)

    last3 = sum(daily[-3:])
    prev3 = sum(daily[-6:-3]) if len(daily) >= 6 else sum(daily[:-3])
    first3 = sum(daily[:3])
    week1 = sum(daily[:7])
    week2 = sum(daily[7:])
    nz = [v for v in daily if v > 0]

    slope, r2 = loglin_fit(daily)
    slope7, _ = loglin_fit(daily[-7:])

    # Projected 30-day gain: last-3-days pace grown at the fitted slope,
    # damped 3% a day (growth never compounds unchecked for a month).
    pace = last3 / 3.0
    proj = 0.0
    grow = 1.0
    for _ in range(30):
        grow *= math.exp(slope) * 0.97
        proj += pace * grow
    proj_gain = safe_log10(proj + 1.0)

    med = median(nz) if nz else 0.0
    spike = (max(daily) / med) if med > 0 else 1.0

    return [
        proj_gain,
        safe_log10(last3 + 1.0),
        slope,
        slope7,
        safe_log((last3 + 1.0) / (prev3 + 1.0)),
        safe_log((week2 + 1.0) / (week1 + 1.0)),
        safe_log10((fav + 0.5) / (visits + 1.0)),
        safe_log(sess + 1.0),
        safe_log10(max(age, 1.0)),
        safe_log10(max(spike, 1.0)),
        r2,
        safe_log10(visits + 1.0),
        len(nz) / float(len(daily)),
        safe_log10(daily[-1] + 1.0),
    ]


def lr_features(feats):
    """Base features plus pairwise interactions for the logistic model."""
    pg, lv, slope, slope7, lrec, lrat, lfav, lsess, lage, spike, r2, lvis, nzf, last1 = feats
    return feats + [
        slope * r2,
        slope * lfav,
        pg * lfav,
        lv * slope,
        lage * lfav,
        spike * r2,
        slope * lsess,
        pg * r2,
    ]


def gbm_predict(trees, feats):
    """Sum of boosted depth-2 trees (raw log-odds contribution)."""
    total = 0.0
    for tree in trees:
        node = tree
        while isinstance(node, dict) and "f" in node:
            if feats[node["f"]] <= node["t"]:
                node = node["l"]
            else:
                node = node["r"]
        total += node["v"]
    return total


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def score_games(model, games):
    """Calibrated breakout probability per eligible game id."""
    trees = model["trees"]
    lr = model["logreg"]
    platt_a = model["platt_a"]
    platt_b = model["platt_b"]
    mean = lr["mean"]
    std = lr["std"]
    weights = lr["weights"]
    bias = lr["bias"]
    base = model["gbm_base"]

    scored = []
    for game in games:
        gid = game.get("id")
        if gid is None:
            continue
        feats = game_features(game)
        raw_gbm = base + gbm_predict(trees, feats)
        p_gbm = sigmoid(raw_gbm)
        ext = lr_features(feats)
        z = sum(w * (x - m) / s for w, x, m, s in zip(weights, ext, mean, std))
        p_lr = sigmoid(bias + z)
        # Rank-average the two models, then calibrate the blend.
        scored.append((gid, p_gbm, p_lr))
    if not scored:
        return []
    order_gbm = sorted(range(len(scored)), key=lambda i: scored[i][1])
    order_lr = sorted(range(len(scored)), key=lambda i: scored[i][2])
    rank_gbm = {idx: r for r, idx in enumerate(order_gbm)}
    rank_lr = {idx: r for r, idx in enumerate(order_lr)}
    n = len(scored)
    out = []
    for i, (gid, p_gbm, p_lr) in enumerate(scored):
        blend = 0.5 * (rank_gbm[i] / max(n - 1, 1)) + 0.5 * (rank_lr[i] / max(n - 1, 1))
        p = sigmoid(platt_a + platt_b * blend)
        out.append((gid, p))
    out.sort(key=lambda t: (-t[1], t[0]))
    return out


def week_ratios(games):
    """Platform-wide week-over-week ratios used by the empty-week gate."""
    w1_all = 0.0
    w2_all = 0.0
    first3_all = 0.0
    last3_all = 0.0
    big_ratios = []
    elig_ratios = []
    for game in games:
        daily = [float(v) for v in game.get("daily_visits", [])][-WINDOW:]
        if not daily:
            continue
        w1 = sum(daily[:7])
        w2 = sum(daily[7:])
        w1_all += w1
        w2_all += w2
        first3_all += sum(daily[:3])
        last3_all += sum(daily[-3:])
        ratio = (w2 + 1.0) / (w1 + 1.0)
        if float(game.get("visits", 0) or 0) >= MAX_VISITS:
            big_ratios.append(ratio)
        else:
            elig_ratios.append(ratio)
    plat = (w2_all + 1.0) / (w1_all + 1.0)
    recent = (last3_all + 1.0) / (first3_all + 1.0)
    return plat, recent, median(big_ratios), median(elig_ratios)


def empty_week(games):
    """True when the whole platform looks like a no-breakout week.

    All three platform ratios must sit below their thresholds; a single
    strong signal means some games are breaking out.
    """
    plat, recent, med_big, _med_elig = week_ratios(games)
    return plat < GATE_PLAT and recent < GATE_RECENT and med_big < GATE_BIG


def raw_strength(model, game):
    """Mean of the two models' uncalibrated probabilities for one game."""
    feats = game_features(game)
    p_gbm = sigmoid(model["gbm_base"] + gbm_predict(model["trees"], feats))
    lr = model["logreg"]
    ext = lr_features(feats)
    z = sum(
        w * (x - m) / s
        for w, x, m, s in zip(lr["weights"], ext, lr["mean"], lr["std"])
    )
    p_lr = sigmoid(lr["bias"] + z)
    return 0.5 * (p_gbm + p_lr)


def pick_count(scored, model):
    """Choose how many of the ranked games to list (0..10).

    Maximises the expected score: each pick's weight 1/log2(rank+1) times
    its calibrated probability, divided by max(k, expected breakouts).
    Weak picks below the confidence floor are dropped first.
    """
    floor = model.get("min_pick_prob", MIN_PICK_PROB)
    lam = sum(p for _, p in scored)
    best_k = 0
    best_val = 0.0
    for k in range(0, MAX_PICKS + 1):
        if k == 0:
            val = 0.0
        else:
            num = 0.0
            for i in range(k):
                num += scored[i][1] / math.log2(i + 2)
            val = num / max(k, lam, 1e-9)
        if val > best_val + 1e-12:
            best_val = val
            best_k = k
    picks = scored[:best_k]
    kept = [(gid, p) for gid, p in picks if p >= floor]
    if kept:
        return [gid for gid, _ in kept]
    if picks:
        return [picks[0][0]]
    return []


def rank_snapshot(model, snapshot):
    games = snapshot.get("games", []) or []
    eligible = []
    for game in games:
        if game.get("id") is None:
            continue
        if float(game.get("visits", 0) or 0) < MAX_VISITS:
            eligible.append(game)
    if not eligible:
        return []
    # Tiny snapshots: no gate, no Poisson prior. The calibrated scale is
    # compressed (a rank blend over one or two games carries no signal), so
    # judge the top pick by the models' raw strength instead.
    if len(games) < SMALL_SNAPSHOT:
        scored = score_games(model, eligible)
        if not scored:
            return []
        by_id = {g["id"]: g for g in eligible if g.get("id") is not None}
        top_game = by_id.get(scored[0][0])
        if top_game is not None and raw_strength(model, top_game) >= 0.5:
            return [scored[0][0]]
        return []
    if empty_week(games):
        return []
    scored = score_games(model, eligible)
    return pick_count(scored, model)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names:
        sys.exit("no input file in %s" % in_dir)
    name = names[0]
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    with open(os.path.join(HERE, "model.json"), "r", encoding="utf-8") as fh:
        model = json.load(fh)
    ranked = rank_snapshot(model, snapshot)
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out"
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
