#!/usr/bin/env python3
"""Undervisited Radar: rank eligible games most likely to break out.

Reads a snapshot (argv[1]), writes {"ranked": [...]} (argv[2]).
Stdlib only; a gradient-boosted model stored in weights.json, with a spike/session ranking penalty.
The pick count is 0, 3, 5 or 10 depending on measured platform drift.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# feature order must match weights.json training
FEAT_NAMES = [
    "rate30", "log_total", "accel", "week_growth", "spike",
    "fav_ratio", "session", "log_age", "drift", "slope",
    "active_days", "headroom", "rate_per_age", "share_recent",
]

SPIKE_PENALTY = 0.3
SESSION_PENALTY = 0.2


def features(g, drift):
    dv = g["daily_visits"]
    total = g["visits"]
    n = len(dv)
    mean = sum(dv) / n or 1
    l3 = sum(dv[-3:]) / 3
    l7 = sum(dv[-7:]) / 7
    f7 = sum(dv[:7]) / 7 or 1
    spike = max(dv) / (mean + 1)
    xs = [i for i, v in enumerate(dv) if v > 0]
    slope = 0.0
    if len(xs) >= 3:
        ys = [math.log(dv[i] + 1) for i in xs]
        ym = sum(ys) / len(ys)
        xm = sum(xs) / len(xs)
        slope = sum((t - xm) * (y - ym) for t, y in zip(xs, ys)) / sum(
            (t - xm) ** 2 for t in xs
        )
    headroom_denom = (100000 - total + 1)
    return [
        l7 * 30,
        total,
        l3 / (l7 + 1),
        l7 / f7,
        spike,
        g["favorites"] / (total + 1),
        g["avg_session_min"],
        g["days_since_release"],
        drift,
        slope,
        len(xs),
        (l7 * 30) / headroom_denom,
        total / max(1, g["days_since_release"]),
        l7 / (total / n if total else 1),
    ]


def platform_drift(games):
    rs = []
    for g in games:
        dv = g["daily_visits"]
        if sum(dv) > 0:
            prev = sum(dv[:-7]) / 7 + 1
            rs.append(sum(dv[-7:]) / 7 / prev)
    if not rs:
        return 1.0
    rs.sort()
    return rs[len(rs) // 2]


def load_model():
    with open(os.path.join(HERE, "weights.json")) as fh:
        m = json.load(fh)
    return m["f0"], m["lr"], m["trees"]


def raw_score(m0, lr, trees, f):
    z = m0
    for tr in trees:
        node = 0
        while tr["c"][node] != -1:
            node = tr["c"][node] if f[tr["f"][node]] <= tr["t"][node] else tr["r"][node]
        z += lr * tr["l"][node]
    return z


def pick_count(drift):
    if drift < 0.93:
        return 0
    if drift < 1.0:
        return 3
    if drift < 1.15:
        return 5
    return 10


def main():
    inp, outp = sys.argv[1], sys.argv[2]
    with open(inp, "rb") as fh:
        d = json.loads(fh.read().decode("utf-8-sig"))
    games = d["games"]
    m0, lr, trees = load_model()
    drift = platform_drift(games)
    scored = []
    for g in games:
        if g["visits"] >= 25000 or sum(g["daily_visits"]) == 0:
            continue
        f = features(g, drift)
        scored.append((raw_score(m0, lr, trees, f) - SESSION_PENALTY * f[6] - SPIKE_PENALTY * f[4], g["id"]))
    scored.sort(reverse=True)
    k = pick_count(drift)
    ranked = [gid for _, gid in scored[:k]]
    with open(outp, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)


if __name__ == "__main__":
    main()
