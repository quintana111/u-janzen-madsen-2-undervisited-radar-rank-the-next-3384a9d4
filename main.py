#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads a single *.in snapshot from MAKEFUN_INPUT_DIR, writes the ranked
answer to MAKEFUN_OUTPUT_DIR/<same-stem>.out. Python 3.13 stdlib only,
deterministic, no network, no clock, no reads outside the input dir.
"""

import json
import math
import os
from pathlib import Path


def median(values):
    """Median of a non-empty list of numbers; 0.0 if empty."""
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (float(s[mid - 1]) + float(s[mid])) / 2.0


def fit_log_slope(days):
    """OLS slope of log(value) on day index over nonzero entries.

    Returns (b, r2, n_nonzero). b = 0.0, r2 = 0.0 when fewer than 3 points.
    """
    pts = [(i, math.log(v)) for i, v in enumerate(days) if v > 0]
    n = len(pts)
    if n < 3:
        return 0.0, 0.0, n
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] * p[0] for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    denom = n * sxx - sx * sx
    if denom == 0:
        return 0.0, 0.0, n
    b = (n * sxy - sx * sy) / denom
    a = (sy - b * sx) / n
    mean_y = sy / n
    ss_tot = sum((p[1] - mean_y) ** 2 for p in pts)
    if ss_tot == 0:
        r2 = 0.0
    else:
        ss_res = sum((p[1] - (a + b * p[0])) ** 2 for p in pts)
        r2 = 1.0 - ss_res / ss_tot
        r2 = max(0.0, min(1.0, r2))
    return b, r2, n


def game_score(game):
    """Score one eligible game per the locked algorithm."""
    days = game["daily_visits"]
    visits = game["visits"]
    favorites = game["favorites"]
    avg_session = game["avg_session_min"]

    # Step 2: robust level = median of last up to 5 nonzero daily values.
    nz = [v for v in days if v > 0]
    level = median(nz[-5:])

    # Step 3: growth rate (log-linear, shrunk).
    b, r2, n_nz = fit_log_slope(days)
    if n_nz < 3:
        b_eff = 0.0
    elif b > 0:
        shrink = r2 * min(1.0, n_nz / 7.0)
        b_eff = max(-0.03, min(0.12, b)) * (0.3 + 0.7 * shrink)
    else:
        b_eff = max(-0.03, b)

    # Step 4: spike discount.
    if len(days) >= 6:
        prior = median([v for v in days[-6:-1] if v > 0])
        if prior > 0 and days[-1] > 3 * prior:
            level = median([v for v in days[-4:] if v > 0])

    # Step 5: 30-day projection with geometrically decaying growth.
    total = float(visits)
    v = level
    for t in range(30):
        v = v * math.exp(b_eff * (0.97 ** t))
        total += v

    # Step 6: staying power.
    fav_ratio = (favorites / visits) if visits else 0.0
    stay = (0.5 + min(fav_ratio, 0.12) / 0.12) * (
        0.7 + min(avg_session, 25.0) / 25.0 * 0.6
    )
    return total * math.sqrt(stay)


def rank_games(snapshot):
    """Return the ranked list of game ids for one snapshot."""
    games = snapshot.get("games", [])

    # Step 1: week kind from platform drift.
    def window_sum(days_slice):
        return sum(g["daily_visits"][days_slice] for g in games)

    first3 = sum(sum(g["daily_visits"][:3]) for g in games)
    last3 = sum(sum(g["daily_visits"][-3:]) for g in games)
    if first3 == 0:
        drift = 1.0
    else:
        drift = last3 / first3
    if drift < 1.08:
        return []

    # Steps 2-6: score eligible games.
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        scored.append((game_score(g), g["id"]))

    # Step 7: rank and cut by week kind.
    scored.sort(key=lambda item: (-item[0], item[1]))
    if drift < 1.30:
        cut = 3
    elif drift < 1.60:
        cut = 6
    else:
        cut = 10
    return [gid for _, gid in scored[:cut]]


def main():
    input_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    output_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    inputs = sorted(input_dir.glob("*.in"))
    if not inputs:
        raise SystemExit("no *.in file found in input dir")
    in_path = inputs[0]
    snapshot = json.loads(in_path.read_text(encoding="utf-8"))
    ranked = rank_games(snapshot)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / (in_path.stem + ".out")
    out_path.write_text(
        json.dumps({"ranked": ranked}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
