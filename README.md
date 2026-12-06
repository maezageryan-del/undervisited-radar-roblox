# Undervisited Radar — rank the next Roblox breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/maezageryan-del/undervisited-radar-roblox/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/maezageryan-del/undervisited-radar-roblox/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A program that reads a JSON snapshot of Roblox games and ranks the undervisited ones (fewer than 25,000 visits) most likely to break out next.

The model is a gradient-boosted stump ensemble (60 stumps) over 16 trajectory and quality features: recent visit level, log-linear growth slope and fit quality, age, favorites ratio, session length, spikes, last-day momentum, leading-zero / new-game signals and their interactions, visit volume, and daily-visit variability. Games are ranked by breakout probability, best first, with an adaptive 0.20 threshold — at most 10 ids, and an empty list when nothing clears the bar.

## Run locally

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads every `*.in` snapshot in `MAKEFUN_INPUT_DIR` and writes `{"ranked": [...]}` to the matching `.out` file in `MAKEFUN_OUTPUT_DIR`. Node 22, stdlib only, deterministic, no network.
