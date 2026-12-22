"""Are ~116 followed children enough for a follow-up benchmark? See docs/research_story_three_contributions.md.

(1) cohort A: how follow-up counts shrink when exams from one stay are merged into an episode;
(2) deterioration events; (3) precision and power for a paired harness comparison with children as
clusters, using the visit-count table for all 812 PDFs (116 children with >=2 exams, 92 with >=3).
Prints aggregates only. Usage: python3 analysis/benchmark_feasibility.py
"""
import collections
import json
import re
import sys

import numpy as np

sys.dont_write_bytecode = True
from label_evidence import DATA, exam_date, field  # noqa: E402

AT_LEAST = {2: 116, 3: 92, 4: 61, 5: 49, 6: 39, 10: 15}  # children with >= k exam dates, all cohorts


def episodes(days, gap):
    """Number of clusters when consecutive exams <= gap days apart belong to one episode."""
    return 1 + sum((b - a).days > gap for a, b in zip(days, days[1:]))


def power(n, p_base, p_new, sd=1.0, sims=4000, per_child=1, seed=0):
    """Paired comparison of carry-over rates; child random effect shared by both arms (logit scale)."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(-8, 8, 4001)
    z = rng.normal(size=20000) * sd
    solve = lambda p: grid[np.argmin([abs(np.mean(1 / (1 + np.exp(-(g + z)))) - p) for g in grid[::20]]) * 20]
    a, b = solve(p_base), solve(p_new)
    wins, half = 0, []
    for _ in range(sims):
        u = rng.normal(size=n) * sd
        x = rng.binomial(per_child, 1 / (1 + np.exp(-(a + u)))) / per_child
        y = rng.binomial(per_child, 1 / (1 + np.exp(-(b + u)))) / per_child
        d = x - y
        se = d.std(ddof=1) / np.sqrt(n)
        wins += abs(d.mean()) > 1.96 * se
        half.append(1.96 * x.std(ddof=1) / np.sqrt(n))
    return wins / sims, np.mean(half)


def main():
    d = json.load(open(DATA, encoding="utf-8"))
    kids = collections.defaultdict(dict)
    for p in d:
        day = exam_date(p["基本信息"].get("申请日期"))
        if day:
            kids[(p["基本信息"].get("姓名"), p["基本信息"].get("性别"))].setdefault(day, p)
    print("[cohort A only] children with >=k follow-up time points, by how exams are merged")
    for gap in (0, 7, 14, 30, 90):
        n = np.array([episodes(sorted(v), gap) for v in kids.values()])
        print(f"  gap >{gap:2d} days: " + "  ".join(f">={k}: {(n >= k).sum():3d}" for k in (2, 3, 4, 5)) + f"   time points in children with >=2: {n[n >= 2].sum()}")
    gaps = np.array([(b - a).days for v in kids.values() for a, b in zip(sorted(v), sorted(v)[1:])])
    print(f"  interval between consecutive exams, days: quartiles {np.percentile(gaps, [25, 50, 75])}; <=14 d {np.mean(gaps <= 14):.2f}")
    inp = collections.Counter(bool(re.search(r"\d", str(p["基本信息"].get("住院号") or ""))) for v in kids.values() if len(v) > 1 for p in v.values())
    print(f"  exams with an inpatient number among followed children: {inp[True]}/{sum(inp.values())}")

    down = [(k, x, y) for k, v in kids.items() for a, b in zip(sorted(v), sorted(v)[1:])
            for x, y in [(field(v[a], "射血"), field(v[b], "射血"))] if x and y and max(x, y) <= 100 and y - x <= -10]
    print(f"  EF falls >=10 points between consecutive exams: {len(down)} events in {len({k for k, _, _ in down})} children")

    print("\n[all cohorts, from the visit table]")
    print(f"  follow-up steps: {665 - 116} in children with >=2 exams; {617 - 92} in children with >=3")
    print("  paired comparison of carry-over rate, baseline 50%, one injected error per child per arm:")
    for n in (49, 76, 92, 116):
        print(f"   n={n:3d}: 95% half-width {100 * power(n, .5, .5)[1]:.0f} points; power to detect a drop to 40% {power(n, .5, .4)[0]:.2f}, 35% {power(n, .5, .35)[0]:.2f}, 30% {power(n, .5, .3)[0]:.2f}")
    print("  same, three injected errors per child (one per memory type), averaged:")
    for n in (30, 50, 92, 120):
        print(f"   n={n:3d}: 95% half-width {100 * power(n, .5, .5, per_child=3)[1]:.0f} points; power to detect a drop to 40% {power(n, .5, .4, per_child=3)[0]:.2f}, 35% {power(n, .5, .35, per_child=3)[0]:.2f}")


if __name__ == "__main__":
    main()
