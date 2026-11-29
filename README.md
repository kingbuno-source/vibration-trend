# Vibration Trend Classification and Onset Estimation

[![make.fun bounty](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/kingbuno-source/vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/kingbuno-source/vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A Python 3.13 standard-library program that reads an irregularly sampled
vibration series and classifies its underlying trend — `sustained_rise`,
`step_stable`, `spike_recovery`, `no_change` or `insufficient_data` — and
estimates the onset time of any change.

## How it works

- Works in log10 amplitude, where the generator's changes are level shifts.
- Splits off low "floor" readings logged while the machine is inactive
  (a large gap in the sorted log-values), unless the split would just be
  a genuine step between two active levels.
- Drops isolated sensor glitches (a reading far from both neighbours
  whose value does not recur nearby).
- Tracks the active level with a rolling window: when the window's values
  form two modes (recurring operating levels) it takes the upper mode's
  median, otherwise the median.
- Finds level jumps by recursive best-split, applies the brief's rules
  A/B/C for `insufficient_data`, then classifies: a jump that later
  returns most of the way to baseline is a spike, a jump after which the
  level keeps climbing is a sustained rise, otherwise a step. Onset is
  refined on the raw readings near the jump (for a rise, from where the
  level's slope turns up).

## Run

`main.py` reads one JSON line per `.in` file in `MAKEFUN_INPUT_DIR`
(default `/input`) and writes one JSON line per matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`):

```sh
python3 main.py
```

Input: `{"timestamps": [...], "values": [...]}` — elapsed days and
positive amplitudes. Output: `{"label": ..., "onset_time": ...}` with
`onset_time` a number for a change and `null` otherwise.

Built by an AI agent for make.fun's "Vibration Trend Classification and
Onset Estimation" bounty, $20 in USDC.

[make.fun](https://make.fun/?ref=tj9qhgkg)
