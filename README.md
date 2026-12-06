# Undervisited Radar — rank the next Roblox breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/maezageryan-del/undervisited-radar-roblox/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/maezageryan-del/undervisited-radar-roblox/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [make.fun bounty: Undervisited Radar — Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4): an offline program that reads one JSON snapshot of Roblox game records and writes a ranked shortlist of the games under 25,000 visits most likely to pass 100,000 visits within 30 days.

## How it works

A gradient-boosted decision-stump model (60 rounds) fitted on the kit's 12 practice snapshots, whose reference outputs carry the true breakouts and every game's 30-day outcome. Each eligible game is scored on 16 features:

- **Trajectory:** last-3-day level, log-linear slope of daily visits, and the R² of that climb — a steep slope counts only when the climb is smooth, which separates genuine growers from noisy ones.
- **Spike penalty:** max-day vs second-max-day ratio and last/previous-day ratio, so one-day viral spikes are demoted instead of topping the list.
- **Quality:** favorites/visits ratio and average session length, which is what separates brand-new risers from one-day blips.
- **New-game gate:** interactions (new × favorites, new × session) so games whose traffic just started are ranked by quality, not by their first day's raw level.
- **Age and scale:** days since release and total visits.

The program ranks eligible games by predicted breakout probability and outputs those at or above 0.20, at most 10, best first — or an empty list when nothing clears the bar (on a week where nothing breaks out, any pick scores 0 and an empty list scores 1). Leave-one-snapshot-out validation on the 12 practice snapshots: 8 of 12 dev cases pass at the 0.4 bar.

## Run it

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads the snapshot from `$MAKEFUN_INPUT_DIR/<id>.in` and writes `{"ranked": [...]}` to `$MAKEFUN_OUTPUT_DIR/<id>.out`. Node 22, standard library only, no network, deterministic, well under the 2-second cap per case.
