"""Undervisited Radar: rank the Roblox games most likely to break out.

For each case the program reads one snapshot from MAKEFUN_INPUT_DIR
and writes {"ranked": [...]} to MAKEFUN_OUTPUT_DIR. Python 3.13,
standard library only, deterministic, no network.

How it picks, in brief (fitted offline on the 12 public practice
snapshots; the fitted weights live in model.json):
  * per eligible game (visits < 25,000) it builds features from the 14
    daily counts: a log-linear growth slope and how well that line
    fits, recent momentum, a 30-day projection of daily visits under
    that growth damped 3% a day, quality signals (favorites share,
    session length), age, and a penalty for one-day spikes -- a single
    huge day that fades is the classic false breakout;
  * two models score every game -- gradient-boosted depth-2 trees and
    a logistic regression -- combined by rank average;
  * the number of picks (0-10) maximises the expected score under the
    calibrated probabilities, because extra wrong picks dilute the
    score through its denominator;
  * a platform gate spots weeks where nothing broke out: when total
    platform visits, last-3-days vs first-3-days, and the median
    growth of big established games are all low, the answer is the
    empty list -- the only answer that passes such a week.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# Score weights: a pick at rank i (1-based) earns 1/log2(i+1).
RANKS = [1.0 / math.log2(i + 1) for i in range(1, 11)]


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def median(vals):
    ordered = sorted(vals)
    n = len(ordered)
    if n == 0:
        return 0.0
    if n % 2:
        return ordered[n // 2]
    return 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])


def log_fit(xs, ys):
    """Slope and R^2 of log(y) regressed on x; (0, 0) for < 2 points."""
    n = len(xs)
    if n < 2:
        return 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    inter = my - slope * mx
    total = sum((y - my) ** 2 for y in ys)
    resid = sum((y - (inter + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - resid / total if total > 0 else 0.0
    return slope, max(0.0, min(1.0, r2))


def game_features(game):
    daily = [float(v) for v in game.get("daily_visits") or []]
    # Hidden snapshots may carry a longer series than the 14 practice
    # days; only the most recent 14 days feed the features, so the
    # slope / momentum window stays the one the model was fitted on.
    daily = daily[-14:]
    if not daily:
        daily = [0.0]
    n = len(daily)
    visits = float(game.get("visits") or 0)
    fav = float(game.get("favorites") or 0)
    sess = float(game.get("avg_session_min") or 0)
    age = float(game.get("days_since_release") or 1)
    last3 = sum(daily[-3:])
    prev3 = sum(daily[-6:-3]) if n >= 6 else sum(daily[:-3])
    half = max(1, n // 2)
    first_half = sum(daily[:half])
    second_half = sum(daily[half:])
    nz = [(i, v) for i, v in enumerate(daily) if v > 0]
    slope, r2 = log_fit([i for i, _ in nz],
                        [math.log(v) for _, v in nz])
    tail = nz[-7:]
    slope7, _ = log_fit([i for i, _ in tail],
                        [math.log(v) for _, v in tail])
    slope = clip(slope, -0.35, 0.45)
    slope7 = clip(slope7, -0.35, 0.45)
    med = median([v for _, v in nz])
    # Projected visits over the next 30 days: today's daily rate grown
    # at the fitted slope, damped 3% a day so runaway growth stays sane.
    growth = math.exp(slope) * 0.97
    projected = 0.0
    term = growth
    for _ in range(30):
        projected += (last3 / 3.0) * term
        term *= growth
    lfav = math.log10(fav / max(visits, 1.0) + 0.002)
    return [
        math.log10(last3 + 1.0),                    # level
        slope,
        slope7,
        math.log((last3 + 1.0) / (prev3 + 1.0)),    # recent momentum
        math.log((second_half + 1.0) / (first_half + 1.0)),  # week ratio
        lfav,
        math.log(max(sess, 0.1)),
        math.log(max(age, 1.0)),
        math.log((max(daily) + 1.0) / (med + 1.0)),  # spike penalty
        r2,
        math.log10(projected + 1.0),                # 30-day projection
        math.log10(visits + 1.0),
        len(nz) / float(n),
        daily[-1] / (last3 + 1.0),                  # last-day share
        slope * r2,
        slope * lfav,
        slope7 - slope,                             # acceleration
        math.log10(sum(daily[-7:]) + 1.0),
        math.log((last3 + 1.0) / (sum(daily[-7:]) + 1.0)),
        math.log(len(nz) + 1.0),
        slope if age <= 14 else 0.0,                # slope of young games
    ]


def platform_stats(games):
    tot_w1 = tot_w2 = tot_first3 = tot_last3 = 0.0
    big_ratios = []
    elig_ratios = []
    for g in games:
        d = [float(v) for v in (g.get("daily_visits") or [])]
        if not d:
            continue
        half = max(1, len(d) // 2)
        a = sum(d[:half])
        b = sum(d[half:])
        tot_w1 += a
        tot_w2 += b
        tot_first3 += sum(d[:3])
        tot_last3 += sum(d[-3:])
        if float(g.get("visits") or 0) >= 25000 and a > 0:
            big_ratios.append(b / a)
        if float(g.get("visits") or 0) < 25000 and a > 0:
            elig_ratios.append(b / a)
    plat = tot_w2 / tot_w1 if tot_w1 > 0 else 1.0
    l3f3 = tot_last3 / tot_first3 if tot_first3 > 0 else 1.0
    med_big = median(big_ratios) if big_ratios else 1.0
    med_elig = median(elig_ratios) if elig_ratios else 1.0
    return plat, l3f3, med_big, med_elig


def empty_week(games, gate):
    # A week counts as empty only when all four platform signals are
    # low. The fourth signal -- median week2/week1 growth of the
    # eligible games themselves -- separates cleanly in practice
    # (empty weeks 0.88-0.93, breakout weeks >= 0.97), so a breakout
    # week can no longer slip through on the big-games signal alone.
    plat, l3f3, med_big, med_elig = platform_stats(games)
    return (plat < gate["plat"] and l3f3 < gate["l3f3"]
            and med_big < gate["med_big"]
            and med_elig < gate["med_elig"])


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x)) if x < 700 else 1.0
    e = math.exp(x)
    return e / (1.0 + e)


def tree_value(node, row):
    while "v" not in node:
        node = node["l"] if row[node["f"]] <= node["t"] else node["r"]
    return node["v"]


def rank_norm(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    for pos, i in enumerate(order):
        ranks[i] = (pos + 1) / len(vals) if len(vals) > 1 else 1.0
    return ranks


def best_k(probs_sorted):
    """k in 0..10 maximising expected score; the denominator uses the
    expected breakout count lambda = sum(probs)."""
    lam = float(sum(probs_sorted))
    best_k, best_score = 0, 0.0
    for k in range(0, 11):
        m = max(float(k), lam)
        whole = int(math.floor(m))
        frac = m - whole
        denom = sum(RANKS[:whole])
        if whole < 10:
            denom += frac * RANKS[whole]
        if denom <= 0:
            continue
        numer = sum(probs_sorted[i] * RANKS[i] for i in range(k))
        score = numer / denom
        if score > best_score + 1e-12:
            best_score, best_k = score, k
    return best_k


def rank_snapshot(snapshot, model):
    games = snapshot.get("games") or []
    # Skip malformed records with no id: ranking them is impossible
    # and a missing key would crash the whole snapshot.
    eligible = [g for g in games
                if g.get("id") is not None
                and float(g.get("visits") or 0) < 25000]
    if not eligible:
        return []
    rows = [game_features(g) for g in eligible]
    ids = [str(g["id"]) for g in eligible]
    gbm = model["gbm"]
    lr = model["lr"]
    p_gbm, p_lr = [], []
    for row in rows:
        logit = gbm["base"]
        for tree in gbm["trees"]:
            logit += gbm["lr"] * tree_value(tree, row)
        p_gbm.append(sigmoid(logit))
        z = lr["b"]
        for j, w in enumerate(lr["w"]):
            z += w * (row[j] - lr["mean"][j]) / lr["std"][j]
        p_lr.append(sigmoid(z))
    ens_rank = [0.5 * a + 0.5 * b for a, b in
                zip(rank_norm(p_gbm), rank_norm(p_lr))]
    platt = model["platt"]
    probs = []
    for a, b in zip(p_gbm, p_lr):
        p = 0.5 * a + 0.5 * b
        p = min(max(p, 1e-6), 1.0 - 1e-6)
        logit = math.log(p / (1.0 - p))
        probs.append(sigmoid(platt["a"] + platt["b"] * logit))
    order = sorted(range(len(ids)), key=lambda i: (-ens_rank[i], ids[i]))
    if len(games) < 20:
        # Tiny snapshots (e.g. the 2-game brief example): the platform
        # gate and the expected-count maths do not apply; take the top
        # game when the model is at all confident.
        return [ids[order[0]]] if probs[order[0]] >= 0.10 else []
    if empty_week(games, model["gate"]):
        return []
    k = best_k([probs[i] for i in order])
    picks = [ids[i] for i in order[:k]]
    # Confidence floor: a pick the model barely believes in dilutes
    # the score more than it can ever add, especially in quiet weeks
    # (p01/p02: 2 breakouts, several near-zero-probability picks).
    # Drop picks under the floor, but never drop the top pick when
    # the model is at all confident about it.
    floor = model.get("min_pick_prob", 0.03)
    kept = [ids[i] for i in order[:k] if probs[i] >= floor]
    if kept:
        return kept
    return picks[:1] if k and probs[order[0]] >= 0.10 else []


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    with open(os.path.join(HERE, "model.json"), encoding="utf-8") as fh:
        model = json.load(fh)
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        case = name[:-3]
        with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot, model)
        with open(os.path.join(out_dir, case + ".out"),
                  "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
