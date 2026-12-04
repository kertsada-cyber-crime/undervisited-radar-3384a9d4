#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one snapshot from /input/<id>.in, writes {"ranked": [...]} to
/output/<id>.out.  Offline, deterministic, stdlib only.

Method (fitted offline on the kit's 12 public practice snapshots):
  * per-game features: 14-day trend (log-linear slopes, week2/week1 ratio,
    recent-vs-previous 3 days, fit consistency), level (last-3-day mean),
    quality (favorites ratio, session length), age, spike penalty, and a
    30-day projection of daily visits under decaying exponential growth;
  * an ensemble of a small gradient-boosted tree model and a logistic
    regression (with interactions), combined by rank average;
  * calibrated probabilities pick the list length k (0..10) that maximises
    the expected contest score, so weak extra picks are cut;
  * a platform gate (aggregate week-over-week growth of all games, of the
    big established games, and last-3 vs first-3 days) outputs an empty
    list for a week where nothing can break out.
Model weights live in model.json next to this file (fitted weights, data).
"""

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.json")

W = [1.0 / math.log2(i + 2) for i in range(10)]
DENOM = [sum(W[:m]) for m in range(11)]


# ---------------------------------------------------------------- features

def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return float(s[m])
    return (s[m - 1] + s[m]) / 2.0


def _logslope(pts):
    """Log-linear slope and R^2 of (day, log(visits+1)) points."""
    if len(pts) < 2:
        return 0.0, 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0, 0.0
    slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / den
    ss_tot = sum((p[1] - my) ** 2 for p in pts)
    ss_res = sum((p[1] - (my + slope * (p[0] - mx))) ** 2 for p in pts)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, r2


def _proj_gain(last3, slope, decay=0.97, cap=0.35):
    """Projected 30-day gain if daily visits grow at `slope`, decaying."""
    r = slope
    if r < 0.0:
        r = 0.0
    if r > cap:
        r = cap
    total = 0.0
    lvl = last3
    for t in range(30):
        total += lvl
        lvl *= 1.0 + r * (decay ** t)
    return total


def game_features(g, plat):
    d = list(g.get("daily_visits") or [])
    n = len(d)
    nz = [v for v in d if v > 0]
    slope_all, _ = _logslope([(i, math.log(v + 1)) for i, v in enumerate(d)])
    slope_nz, r2_nz = _logslope([(i, math.log(v + 1)) for i, v in enumerate(d)
                                 if v > 0])
    slope7, _ = _logslope([(i, math.log(v + 1)) for i, v in enumerate(d[-7:])
                           if v > 0])
    last3 = sum(d[-3:]) / 3.0
    last7 = sum(d[-7:]) / 7.0 if n >= 7 else (sum(d) / n if n else 0.0)
    prev3 = sum(d[-6:-3]) / 3.0 if n >= 6 else sum(d[:3]) / 3.0
    half = n // 2
    w1 = sum(d[:half])
    w2 = sum(d[half:])
    med = _median(d)
    visits = g.get("visits") or 0
    fav = (g.get("favorites") or 0) / visits if visits > 0 else 0.0
    age = g.get("days_since_release") or 1
    if age < 1:
        age = 1
    need = 100000 - visits
    young = 1.0 if age <= 5 else 0.0
    lfav = math.log10(fav + 0.005)
    lsess = math.log10((g.get("avg_session_min") or 0.0) + 1.0)
    lv = math.log10(last3 + 1.0)
    pg = _proj_gain(last3, slope_nz)
    pg90 = _proj_gain(last3, slope_nz, decay=0.90)
    f = {
        "lv": lv,
        "lv7": math.log10(last7 + 1.0),
        "lvis": math.log10(visits + 1.0),
        "slope_all": slope_all,
        "slope": slope_nz,
        "slope7": slope7,
        "r2": r2_nz,
        "lratio": math.log10((w2 + 1.0) / (w1 + 1.0)),
        "lrecent": math.log10((last3 + 1.0) / (prev3 + 1.0)),
        "lfav": lfav,
        "lsess": lsess,
        "lage": math.log10(age),
        "young": young,
        "lnz": math.log10(len(nz) + 1.0),
        "spike": math.log10((max(d) + 1.0) / (med + 1.0)) if med > 0 else 0.0,
        "proj": math.log10(visits + pg + 1.0),
        "proj_gain": math.log10(pg + 1.0),
        "proj90": math.log10(visits + pg90 + 1.0),
        "cover": math.log10((last3 * 30.0 + 1.0) / (need + 1.0)),
        "plat": plat,
    }
    f["y_lfav"] = young * lfav
    f["y_lsess"] = young * lsess
    f["y_lv"] = young * lv
    f["s_lfav"] = slope_nz * lfav
    f["slope_r2"] = slope_nz * r2_nz
    f["slope_lfav"] = slope_nz * lfav
    f["lv_slope"] = lv * slope_nz
    f["plat_slope"] = plat * slope_nz
    f["slope_all_lv"] = slope_all * lv
    f["r2_lfav"] = r2_nz * lfav
    f["cover_slope"] = f["cover"] * slope_nz
    f["young_slope"] = young * slope_nz
    return f


# ---------------------------------------------------------------- models

def _sigmoid(z):
    if z > 30.0:
        return 1.0
    if z < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _tree_value(node, x):
    while node[0] != "leaf":
        _, j, t, left, right = node
        node = left if x[j] <= t else right
    return node[1]


def gbm_prob(model, x):
    g = model["gbm"]
    mu, sd = g["mu"], g["sd"]
    xs = [(v - mu[i]) / sd[i] for i, v in enumerate(x)]
    f = g["base"]
    for tree in g["trees"]:
        f += g["lr"] * _tree_value(tree, xs)
    return _sigmoid(f)


def lr_prob(model, x):
    m = model["lr"]
    mu, sd, w = m["mu"], m["sd"], m["w"]
    z = w[0]
    for i, v in enumerate(x):
        z += w[i + 1] * (v - mu[i]) / sd[i]
    return _sigmoid(z)


def platt_calibrate(model, p):
    m = model["platt"]
    p = min(max(p, 1e-4), 1.0 - 1e-4)
    lp = math.log(p / (1.0 - p))
    z = m["w"][0] + m["w"][1] * (lp - m["mu"][0]) / m["sd"][0]
    return _sigmoid(z)


# ---------------------------------------------------------------- decision

def choose_k(probs_sorted, lam):
    """k in 0..10 maximising the expected contest score."""
    best_k, best_e = 0, math.exp(-lam)
    for k in range(1, min(10, len(probs_sorted)) + 1):
        if lam >= 0.5:
            m = max(k, min(10, int(round(lam))))
        else:
            m = k
        earn = sum(probs_sorted[i] * W[i] for i in range(k))
        e = earn / DENOM[m]
        if e > best_e:
            best_e, best_k = e, k
    return best_k


def platform_stats(games):
    """Aggregate week strength: (plat_all, last3/first3, median big w2/w1)."""
    t1 = t2 = 0
    for g in games:
        d = g.get("daily_visits", []) or []
        half = len(d) // 2
        t1 += sum(d[:half])
        t2 += sum(d[half:])
    plat_all = (t2 / t1) if t1 > 0 else 1.0
    f3 = sum(sum(g.get("daily_visits", [])[:3]) for g in games)
    l3 = sum(sum(g.get("daily_visits", [])[-3:]) for g in games)
    l3f3 = (l3 / f3) if f3 > 0 else 1.0
    ratios = []
    for g in games:
        d = g.get("daily_visits", []) or []
        if (g.get("visits") or 0) >= 25000:
            half = len(d) // 2
            a = sum(d[:half])
            if a > 0:
                ratios.append(sum(d[half:]) / a)
    med_big = _median(ratios) if ratios else 1.0
    return plat_all, l3f3, med_big


def rank_snapshot(snap, model):
    games = snap.get("games") or []
    plat_all, l3f3, med_big = platform_stats(games)
    gate = model["gate"]
    if (plat_all < gate["plat_all"] and l3f3 < gate["last3_first3"]
            and med_big < gate["med_big"]):
        return []  # a week where nothing can break out

    base_feats = model["features_base"]
    all_feats = model["features_all"]
    scored = []
    for g in games:
        visits = g.get("visits") or 0
        if visits >= 25000:
            continue
        f = game_features(g, plat_all)
        x_base = [f[k] for k in base_feats]
        x_all = [f[k] for k in all_feats]
        scored.append((g["id"], gbm_prob(model, x_base),
                       lr_prob(model, x_all)))
    if not scored:
        return []

    n = len(scored)
    order_g = sorted(range(n), key=lambda i: -scored[i][1])
    order_l = sorted(range(n), key=lambda i: -scored[i][2])
    rank_g = [0.0] * n
    rank_l = [0.0] * n
    for r, i in enumerate(order_g):
        rank_g[i] = r / n
    for r, i in enumerate(order_l):
        rank_l[i] = r / n
    ens = [0.5 * (1.0 - rank_g[i]) + 0.5 * (1.0 - rank_l[i])
           for i in range(n)]
    order = sorted(range(n), key=lambda i: (-ens[i], scored[i][0]))

    cal = [platt_calibrate(model, scored[i][1]) for i in range(n)]
    if len(games) < 20:
        # Tiny snapshot (the brief's 2-game example): the week statistics
        # and the Poisson no-breakout prior do not apply to a handful of
        # games, so take the single most likely game when it looks at all
        # plausible, and nothing otherwise.
        if order and cal[order[0]] >= 0.10:
            return [scored[order[0]][0]]
        return []
    lam = sum(cal)
    probs_sorted = [cal[i] for i in order]
    k = choose_k(probs_sorted, lam)
    return [scored[i][0] for i in order[:k]]


# ---------------------------------------------------------------- io

def main(argv):
    with open(MODEL_PATH, "r", encoding="utf-8") as fh:
        model = json.load(fh)

    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
        pairs = [(in_path, out_path)]
    else:
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        pairs = [(os.path.join(in_dir, nm),
                  os.path.join(out_dir, nm[:-3] + ".out")) for nm in names]

    for in_path, out_path in pairs:
        with open(in_path, "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        ranked = rank_snapshot(snap, model)
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
