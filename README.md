# Undervisited Radar

## What it does

Reads a Roblox-style snapshot JSON from `/input/<id>.in` and writes `{"ranked": [...]}` to `/output/<id>.out`: at most 10 eligible game IDs (`visits < 25000`), ordered by likelihood of reaching 100,000 total visits within 30 days. An empty list is a valid answer.

## How it works

- **Per-game features (14):** computed from the 14-day `daily_visits` series and snapshot fields (`rate30`, `log_total`, `accel`, `week_growth`, `spike`, `fav_ratio`, `session`, `log_age`, `slope`, `active_days`, `headroom`, `rate_per_age`, `share_recent`) plus platform drift.
- **Platform drift:** median of per-game last-7d / prior-7d visit ratios across the snapshot (a proxy for the week regime).
- **Model:** a gradient-boosted tree model (`weights.json`, 300 trees, lr 0.1) trained offline on the 12 public practice snapshots; scores each eligible game and ranks descending.
- **Final ranking adjustment:** the final ranking applies a 0.3 spike penalty and 0.2 session penalty to the model score.
- **Pick count by drift:** `drift < 0.93` → 0 picks (drifting down), `< 1.0` → 3 (quiet), `< 1.15` → 5 (normal), else → 10 (viral).

## Constraints

- Python 3.13, standard library only (no third-party deps).
- Deterministic (no randomness).
- ~0.05 s per snapshot, well under the 2 s cap.
- Entry point: `main.py` (reads `argv[1]`, writes `argv[2]`).

## Validation (dev examples)

All 12 practice snapshots score >= 0.4 (bars passed) and `ex1` scores 1.0; total 11.21/13 points on dev examples.

## License

MIT (see `LICENSE`).

Model version: v3 (full rewrite, spike/session penalty).
