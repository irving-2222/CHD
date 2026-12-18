"""Sample-size estimates for docs/research_story_followup.md (section 12).

Prints: power of the paired variance test (anchored vs free measurement), correlation /
paired-effect sample sizes, Bland-Altman precision, and how many follow-up pairs cohort A has.
Usage: python3 analysis/sample_size.py
"""
import collections
import json
import math
from pathlib import Path

import numpy as np

from label_evidence import DATA, exam_date, field

rng = np.random.default_rng(0)


def pitman_morgan_p(x, y):
    """Two-sided p for equal variances of paired samples: corr(x+y, x-y) = 0 (normal approx)."""
    r = np.corrcoef(x + y, x - y)[0, 1]
    n = len(x)
    t = r * math.sqrt((n - 2) / (1 - r ** 2))
    return math.erfc(abs(t) / math.sqrt(2))


def power_variance_ratio(n, ratio, phys=0.3, df=5, sims=3000):
    """Zero-change pairs: free diff = phys + position_free, anchored diff = phys + position_anchored.
    Variances relative to the free diff; heavy tails via Student t(df)."""
    def t(v):
        return rng.standard_t(df, n) * math.sqrt(v * (df - 2) / df)
    hits = 0
    for _ in range(sims):
        ph = t(phys)
        hits += pitman_morgan_p(ph + t(1 - phys), ph + t(max(ratio - phys, 1e-6))) < 0.05
    return hits / sims


def main():
    za, zb = 1.959964, 0.841621
    print("[paired variance test] pairs for 80% power (alpha 0.05; physiological share 0.3; t5 tails)")
    for ratio, grid in [(0.5, [50, 60, 70, 80]), (0.6, [100, 120, 140, 160]), (0.7, [240, 300, 360, 420])]:
        n = next((n for n in grid if power_variance_ratio(n, ratio) >= 0.8), None)
        print(f"  anchored/free variance = {ratio}: ~{n if n else '>' + str(grid[-1])} pairs")
    print("[correlation] n for 80% power:", {r: math.ceil(((za + zb) / math.atanh(r)) ** 2 + 3) for r in (0.2, 0.25, 0.3, 0.4)})
    print("[paired effect] n for 80% power:", {dd: math.ceil(((za + zb) / dd) ** 2 + 1) for dd in (0.3, 0.4, 0.5)})
    print("[Bland-Altman] 95% CI half-width of each limit, in SD(diff):",
          {n: round(1.96 * math.sqrt(1 / n + 1.96 ** 2 / (2 * (n - 1))), 2) for n in (30, 50, 80, 100, 150)})

    d = json.load(open(DATA, encoding="utf-8"))
    groups = collections.defaultdict(list)
    for p in d:
        b = p["基本信息"]
        if exam_date(b.get("申请日期")) and field(p, "射血") and field(p, "射血") < 100:
            groups[(b.get("姓名"), b.get("性别"))].append(p)
    multi = [sorted(v, key=lambda p: exam_date(p["基本信息"]["申请日期"])) for v in groups.values() if len(v) >= 2]
    print(f"\n[cohort A] patients >=2 exams: {len(multi)} ({sum(map(len, multi))} exams); "
          f">=3 exams: {sum(len(v) >= 3 for v in multi)} ({sum(len(v) for v in multi if len(v) >= 3)} exams)")
    for h in (4, 8, 15):
        per = [sum((exam_date(b["基本信息"]["申请日期"]) - exam_date(a["基本信息"]["申请日期"])).days <= h
                   for a, b in zip(v, v[1:])) for v in multi]
        print(f"  consecutive pairs <= {h:>2} d: {sum(per)} (from {sum(k > 0 for k in per)} patients); "
              f"capped at 2 per patient: {sum(min(k, 2) for k in per)}")


if __name__ == "__main__":
    main()
