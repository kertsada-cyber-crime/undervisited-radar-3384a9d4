# Undervisited Radar — Rank the Next Roblox Breakout

[![Competition](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/badge/competition)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/badge/rank)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/badge/reward)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Offline program that reads one snapshot of Roblox game records and writes a
ranked shortlist of the games under 25,000 total visits most likely to pass
100,000 visits within the next 30 days.

## How it works

1. **Features** — from each game's 14-day visit series: projected 30-day
   gain from its log-linear growth slope (damped 3% a day), log of last-3-day
   visits, slope and 7-day slope, recent-vs-previous growth, week-2/week-1
   ratio, favorites ratio, session length, age, spike penalty (max/median
   daily visits), fit consistency (R²), total visits, nonzero-day share, and
   last-day visits.
2. **Model** — a 50/50 rank-average ensemble of a gradient-boosted tree
   model (100 depth-2 trees) and a logistic regression with interactions,
   fitted on the 12 public practice snapshots and stored in `model.json`.
3. **Calibration** — Platt scaling fitted on grouped out-of-fold scores, so
   the probabilities mean what they say.
4. **Adaptive picks** — the number of picks (0–10) maximises the expected
   score; weak picks below a confidence floor are dropped. In a tiny
   snapshot (<20 games) only one strong top pick is ever listed.
5. **Empty-week gate** — when the whole platform's week-over-week ratios
   (all games, recent days, big games, eligible games) all sit below their
   thresholds, the week looks like one where nothing breaks out, so the
   answer is an empty list.

Names, creators, ids and dates carry no signal and are never used. No
network, no randomness, deterministic, ~0.1 s per case.

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Reads `<id>.in` from the input directory and writes `<id>.out`
(`{"ranked": [...]}`) to the output directory.

## Files

- `main.py` — the entry (Python 3.13, standard library only).
- `model.json` — fitted weights: boosted trees, logistic regression, Platt
  calibration (one compact JSON line).
- `LICENSE` — MIT.
