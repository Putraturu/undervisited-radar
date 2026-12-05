#!/usr/bin/env python3
"""Stdlib-only GBM forecaster for Roblox breakouts.

Reads a snapshot JSON from argv[1] and writes {"ranked": [...]} to argv[2].
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

FEAT_NAMES = [
    "rate30",
    "log_total",
    "accel",
    "week_growth",
    "spike",
    "fav_ratio",
    "session",
    "log_age",
    "drift",
    "slope",
    "active_days",
    "headroom",
    "rate_per_age",
    "share_recent",
]


def features(g, drift):
    dv = g["daily_visits"]
    visits = g["visits"]
    favorites = g["favorites"]
    avg_session_min = g["avg_session_min"]
    days_since_release = g["days_since_release"]
    total = visits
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
        xm = sum(xs) / len(xs)
        ym = sum(ys) / len(ys)
        denom = sum((x - xm) ** 2 for x in xs)
        slope = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / denom
    return [
        l7 * 30,
        total,
        l3 / (l7 + 1),
        l7 / f7,
        spike,
        favorites / (total + 1),
        avg_session_min,
        days_since_release,
        drift,
        slope,
        len(xs),
        (l7 * 30) / (100000 - total + 1),
        total / max(1, days_since_release),
        l7 / (total / n if total else 1),
    ]


def platform_drift(games):
    ratios = []
    for g in games:
        dv = g["daily_visits"]
        if sum(dv) > 0:
            prev = sum(dv[:-7]) / 7 + 1
            ratios.append((sum(dv[-7:]) / 7) / prev)
    if not ratios:
        return 1.0
    ratios.sort()
    return ratios[len(ratios) // 2]


def load_model():
    with open(os.path.join(HERE, "weights.json"), "r", encoding="utf-8") as fh:
        m = json.load(fh)
    return m["f0"], m["lr"], m["trees"]


SPIKE_PENALTY = 0.3
SESSION_PENALTY = 0.2


def raw_score(m0, lr, trees, f):
    z = m0
    for tr in trees:
        node = 0
        while tr["c"][node] != -1:
            if f[tr["f"][node]] <= tr["t"][node]:
                node = tr["c"][node]
            else:
                node = tr["r"][node]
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
    with open(sys.argv[1], "r", encoding="utf-8-sig") as fh:
        data = json.load(fh)
    games = data["games"]
    drift = platform_drift(games)
    m0, lr, trees = load_model()
    scored = []
    for g in games:
        if g.get("visits", 0) >= 25000:
            continue
        dv = g.get("daily_visits", [])
        if not dv or sum(dv) == 0:
            continue
        f = features(g, drift)
        score = raw_score(m0, lr, trees, f) - SESSION_PENALTY * f[6] - SPIKE_PENALTY * f[4]
        scored.append((score, g["id"]))
    scored.sort(key=lambda x: (-x[0], x[1]))
    k = pick_count(drift)
    ranked = [gid for _, gid in scored[:k]]
    out_path = sys.argv[2]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)


if __name__ == "__main__":
    main()
