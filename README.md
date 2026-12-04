# Undervisited Radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kertsada-cyber-crime/undervisited-radar-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kertsada-cyber-crime/undervisited-radar-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
(`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`).

## What it does

Reads one Roblox snapshot (JSON, `{"snapshot_date": ..., "games": [...]}`)
from `MAKEFUN_INPUT_DIR/<id>.in` and writes `{"ranked": [...]}` — at most
10 eligible games (`visits < 25,000`) most likely to pass 100,000 visits
within the next 30 days — to `MAKEFUN_OUTPUT_DIR/<id>.out`.

## How it works

For every eligible game it builds trend and quality features from the 14
daily visit counts: a log-linear growth slope and its fit quality, recent
momentum, a 30-day projection of daily visits under that growth (damped
3% a day), favorites share, session length, age, and a penalty for
one-day spikes (a single huge day that fades is the classic false
breakout). Two models fitted offline on the 12 public practice snapshots
score each game — gradient-boosted depth-2 trees and a logistic
regression — combined by rank average; the fitted weights are the text
data file `model.json`.

The number of picks (0–10) is chosen to maximise the expected score
under the model probabilities, since extra wrong picks dilute the score
through its denominator. A platform gate spots weeks where nothing broke
out: when total platform visits, last-3-days vs first-3-days, and the
median growth of big established games are all low, the answer is the
empty list — the only answer that passes such a week.

## Running

```sh
python3.13 main.py
```

Python 3.13 standard library only, deterministic, no network, well under
the 2-second cap per case (about 0.1 s on the practice snapshots).
