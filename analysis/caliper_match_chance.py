"""Two checks on the caliper report (217 image exams, 25 children). Aggregates only.
1. How often would a caliper length "match" a report by luck? Take a true length from one child and look for
   it in another child's report. 2. How small a difference can N children show?
Usage: python3 analysis/caliper_match_chance.py
"""
import collections
import json
import re
import sys

import numpy as np

sys.dont_write_bytecode = True
from label_evidence import DATA, exam_date, field, num  # noqa: E402

LENGTH = {"LVEDD": "左室舒张末期内径", "LVESD": "左室收缩末期内径", "LA": "左房内径", "AO": "主动脉根部内径", "IVS": "^室间隔",
          "LVPWd": "舒张末期左室后壁", "LVPWs": "收缩末期左室后壁", "RVOT": "右室流出道", "RV": "右室内径", "MPA": "主肺动脉内径",
          "RPA": "右肺动脉内径", "LPA": "左肺动脉内径", "LCA": "(左|left)冠状动脉", "RCA": "右冠状动脉"}
MMODE = ("AO", "LA", "IVS", "LVEDD", "LVPWd", "LVESD", "LVPWs")


def main():
    reps, kids = [], collections.defaultdict(dict)
    for p in json.load(open(DATA, encoding="utf-8")):
        b = p["基本信息"]
        k = (b.get("姓名"), b.get("性别"))
        v = {n: field(p, pat) for n, pat in LENGTH.items()}
        reps.append((k, {n: x for n, x in v.items() if x and 1 <= x <= 90}))
        day = exam_date(b.get("申请日期"))
        if day:
            kids[k].setdefault(day, v)
    rng = np.random.default_rng(0)
    print(f"{len(reps)} reports, median {np.median([len(v) for _, v in reps]):.0f} length values each; tolerance 1 mm\n"
          f"{'true length':12s}{'own report: >1 candidate':>26s}{'other child: >=1 candidate (luck)':>36s}")
    own, luck = collections.defaultdict(list), collections.defaultdict(list)
    for i, (k, v) in enumerate(reps):
        for n in MMODE:
            if n not in v:
                continue
            x = v[n] + rng.uniform(-.5, .5)                       # the report rounds to whole mm
            own[n].append(sum(abs(x - y) <= 1 for y in v.values()) > 1)
            for _ in range(5):
                o = reps[rng.integers(len(reps))]
                if o[0] != k:
                    luck[n].append(any(abs(x - y) <= 1 for y in o[1].values()))
    for n in MMODE:
        print(f"{n:12s}{np.mean(own[n]):26.0%}{np.mean(luck[n]):36.0%}")
    print(f"{'all':12s}{np.mean([a for n in MMODE for a in own[n]]):26.0%}{np.mean([a for n in MMODE for a in luck[n]]):36.0%}")
    big = ("AO", "LA", "LVEDD", "LVESD")
    print(f"{'>= AO/LA/LV':12s}{np.mean([a for n in big for a in own[n]]):26.0%}{np.mean([a for n in big for a in luck[n]]):36.0%}")

    # paired per-child difference between two simple guesses of LVEDD, as a stand-in for two agents
    ages = []
    for k, v in kids.items():
        days = sorted(d for d in v if v[d]["LVEDD"])
        ages.append([v[d]["LVEDD"] for d in days])
    med = np.median([x for a in ages for x in a])
    d = np.array([np.mean([abs(a[t] - a[t - 1]) - abs(a[t] - np.mean([a[t - 1], med])) for t in range(1, len(a))]) for a in ages if len(a) > 1])
    print(f"\nSD of a per-child difference in LVEDD error between two methods: {d.std(ddof=1):.2f} mm ({len(d)} children)")
    for n in (10, 25, 50, 100, 200):
        print(f"  {n:3d} test children: smallest difference seen with 80% power {2.8 * d.std(ddof=1) / np.sqrt(n):.2f} mm")


if __name__ == "__main__":
    main()
