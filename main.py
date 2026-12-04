# main.py — undervisited radar: rank the next games (v2)
#
# Design (v2):
#   Step 1  Platform drift D = (sum of all games' daily visits, last 3 days)
#           / (sum, first 3 days); D = 1.0 on zero denominator.
#           D < 1.08 -> output [] and stop.
#   Step 2  Robust level L = median of the last up to 5 nonzero daily values
#           (0 if none are nonzero).
#   Step 3  Growth b_eff: OLS of log(nonzero daily value) on day index
#           (>= 3 points), R^2-shrunk, clamped; 0 with fewer than 3 points.
#   Step 4  Spike discount: if the last day exceeds 3x the median of the
#           nonzero values among days[-6:-1], recompute L from the last
#           4 days' nonzero values.
#   Step 5  30-day projection: total = visits; v starts at L and each day
#           v *= exp(b_eff * 0.97^t), total += v, for t = 0..29.
#   Step 6  Staying power (v2 CHANGE): stay = (0.5 + min(fav_ratio, 0.12)
#           / 0.12) * (0.7 + min(avg_session_min, 25) / 25 * 0.6), with
#           fav_ratio = favorites / visits (0 if visits is 0).
#           score = total * stay**1.0 — the stay exponent is 1.0 in v2
#           (NOT 0.5 as in v1).
#   Step 7  Rank eligible games (visits < 25000) by score descending,
#           ties by smaller numeric id; cut by D: < 1.30 -> top 3,
#           1.30 <= D < 1.60 -> top 6, D >= 1.60 -> top 10.
#
# Run as `python3 main.py` with no arguments. Input dir from
# MAKEFUN_INPUT_DIR (default /input), output dir from MAKEFUN_OUTPUT_DIR
# (default /output). Exactly one case per run: the first *.in file by
# sorted name; answer written to <output>/<same-stem>.out as UTF-8 JSON
# {"ranked": [...]}. Python 3.13, stdlib only, no randomness, no network,
# no clock, no reads outside the input dir; works from any cwd.
import glob
import json
import math
import os
import sys


def median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return float(vals[mid])
    return (float(vals[mid - 1]) + float(vals[mid])) / 2.0


def clamp(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def compute_score(game):
    visits = game.get("visits", 0) or 0
    favorites = game.get("favorites", 0) or 0
    avg_session = game.get("avg_session_min", 0) or 0
    daily_raw = game.get("daily_visits", []) or []
    # Robustness: coerce to ints and drop negative daily values.
    daily = []
    for v in daily_raw:
        try:
            iv = int(v)
        except (TypeError, ValueError):
            continue
        if iv < 0:
            iv = 0
        daily.append(iv)

    # Step 2: robust level L = median of last up to 5 nonzero daily values.
    nonzero_tail = [v for v in daily[-5:] if v != 0]
    L = median(nonzero_tail) if nonzero_tail else 0.0

    # Step 3: growth rate (log-linear, shrunk).
    points = [(i, v) for i, v in enumerate(daily) if v != 0]
    n = len(points)
    b_eff = 0.0
    if n >= 3:
        xs = [float(i) for i, _ in points]
        ys = [math.log(float(v)) for _, v in points]
        n_f = float(n)
        mean_x = sum(xs) / n_f
        mean_y = sum(ys) / n_f
        sxx = sum((x - mean_x) ** 2 for x in xs)
        sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
        if sxx == 0:
            b = 0.0
        else:
            b = sxy / sxx
        # R^2
        sst = sum((y - mean_y) ** 2 for y in ys)
        if sst == 0:
            r2 = 0.0
        else:
            ssr = sum((y - (mean_y + b * (x - mean_x))) ** 2 for x, y in zip(xs, ys))
            r2 = 1.0 - ssr / sst
        r2 = clamp(r2, 0.0, 1.0)
        shrink = r2 * min(1.0, n / 7.0)
        if b > 0:
            b_eff = clamp(b, -0.03, 0.12) * (0.3 + 0.7 * shrink)
        else:
            b_eff = max(-0.03, b)
    else:
        b_eff = 0.0

    # Step 4: spike discount.
    if len(daily) >= 6:
        prior_vals = [v for v in daily[-6:-1] if v != 0]
        prior = median(prior_vals) if prior_vals else 0.0
        if prior > 0 and daily[-1] > 3 * prior:
            last4 = [v for v in daily[-4:] if v != 0]
            L = median(last4) if last4 else 0.0

    # Step 5: 30-day projection.
    total = float(visits)
    v = float(L)
    for t in range(30):
        v = v * math.exp(b_eff * (0.97 ** t))
        total += v

    # Step 6: staying power (v2: exponent 1.0).
    if visits == 0:
        fav_ratio = 0.0
    else:
        fav_ratio = favorites / visits
    stay = (0.5 + min(fav_ratio, 0.12) / 0.12) * (
        0.7 + min(float(avg_session), 25.0) / 25.0 * 0.6
    )
    score = total * (stay ** 1.0)
    return score


def id_number(game_id):
    digits = ""
    for ch in str(game_id):
        if ch.isdigit():
            digits += ch
    try:
        return int(digits) if digits else 0
    except ValueError:
        return 0


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

    candidates = sorted(glob.glob(os.path.join(input_dir, "*.in")))
    if not candidates:
        return 0
    in_path = candidates[0]
    stem = os.path.splitext(os.path.basename(in_path))[0]

    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    games = data.get("games", []) or []

    # Step 1: platform drift D.
    first3 = 0
    last3 = 0
    for game in games:
        daily = game.get("daily_visits", []) or []
        first3 += sum(daily[:3])
        last3 += sum(daily[-3:])
    if first3 == 0:
        D = 1.0
    else:
        D = last3 / first3

    ranked = []
    if D >= 1.08:
        eligible = []
        for game in games:
            visits = game.get("visits", 0) or 0
            if visits < 25000:
                eligible.append(game)
        scored = []
        for game in eligible:
            score = compute_score(game)
            scored.append((score, id_number(game.get("id", "")), str(game.get("id", ""))))
        scored.sort(key=lambda item: (-item[0], item[1]))
        if D < 1.30:
            cut = 3
        elif D < 1.60:
            cut = 6
        else:
            cut = 10
        ranked = [gid for _, _, gid in scored[:cut]]

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, stem + ".out")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"ranked": ranked}, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
