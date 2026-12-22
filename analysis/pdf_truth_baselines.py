"""How much numeric ground truth do the paired PDF reports give, and what do trivial guesses score?
Any agent that reads the images must beat these. Aggregates only.
Usage: python3 analysis/pdf_truth_baselines.py
"""
import collections
import json
import re
import sys

import numpy as np

sys.dont_write_bytecode = True
from label_evidence import DATA, exam_date, field  # noqa: E402

ITEMS = {  # name: (key pattern, plausible range)
    "LV end-diastolic diameter (mm)": ("左室舒张末期内径", 10, 90), "LV end-systolic diameter (mm)": ("左室收缩末期内径", 5, 80),
    "Left atrium (mm)": ("左房内径", 5, 80), "Aortic root (mm)": ("主动脉根部内径", 4, 50),
    "Interventricular septum (mm)": ("室间隔", 1, 25), "LV posterior wall, diastole (mm)": ("舒张末期左室后壁", 1, 25),
    "EF (%)": ("射血", 5, 90), "Fractional shortening (%)": ("短轴缩短", 3, 60)}


def age(s):
    y, m, d = (re.search(r"(\d+)\s*" + u, s or "") for u in ("岁", "月", "天"))
    return (int(y[1]) if y else 0) + (int(m[1]) if m else 0) / 12 + (int(d[1]) if d else 0) / 365 if y or m or d else None


def main():
    kids, n = collections.defaultdict(dict), 0
    for p in json.load(open(DATA, encoding="utf-8")):
        b, n = p["基本信息"], n + 1
        day = exam_date(b.get("申请日期"))
        if day:
            kids[b.get("姓名"), b.get("性别")].setdefault(day, p)
    print(f"{n} reports, {len(kids)} children\n{'indicator':34s}{'reports with value':>19s}{'mean abs error of: usual value for age':>42s}{'copy last report':>18s}{'(same exams)':>14s}{'children':>10s}")
    for name, (pat, lo, hi) in ITEMS.items():
        rows = []
        for i, v in enumerate(kids.values()):
            last = None
            for day in sorted(v):
                x, a = field(v[day], pat), age(v[day]["基本信息"].get("年龄"))
                if x is None or not lo <= x <= hi or a is None:
                    continue
                rows.append((i, a, x, np.nan if last is None else last))
                last = x
        r = np.array(rows)
        # usual value: median of the 25 reports closest in age, never from the same child
        guess = np.array([np.median(r[o := np.flatnonzero(r[:, 0] != k[0])][np.argsort(abs(r[o, 1] - k[1]))[:25], 2]) for k in r])
        fu = ~np.isnan(r[:, 3])
        per = lambda e: np.mean([e[fu & (r[:, 0] == k)].mean() for k in np.unique(r[fu, 0])])
        print(f"{name:34s}{len(r):19d}{per(abs(guess - r[:, 2])):42.2f}{per(abs(r[:, 3] - r[:, 2])):18.2f}{fu.sum():14d}{len(np.unique(r[fu, 0])):10d}")

    # is the reported EF simply the Teichholz formula applied to the two reported diameters?
    gap = []
    for v in kids.values():
        for p in v.values():
            d, e, ef = (field(p, k) for k in ("左室舒张末期内径", "左室收缩末期内径", "射血"))
            if d and e and ef and 10 <= d <= 90 and 5 <= e < d and 5 <= ef <= 90:
                vol = lambda x: 7 / (2.4 + x / 10) * (x / 10) ** 3
                gap.append(abs(100 * (1 - vol(e) / vol(d)) - ef))
    gap = np.array(gap)
    print(f"EF vs Teichholz from the same report's diameters: n={len(gap)}, median gap {np.median(gap):.1f} points, within 2 points {np.mean(gap <= 2):.0%}, within 5 points {np.mean(gap <= 5):.0%}")


if __name__ == "__main__":
    main()
