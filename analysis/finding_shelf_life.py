"""How long does a finding in a child's earlier report stay true? Evidence for the memory design in
docs/research_story_three_contributions.md.

For consecutive exams of the same child: P(finding still reported | reported last time) by interval.
Persistence is read from reports, which may themselves repeat earlier wording, so it is an upper
estimate. Prints aggregates only. Usage: python3 analysis/finding_shelf_life.py
"""
import collections
import json
import re
import sys

import numpy as np

sys.dont_write_bytecode = True
from label_evidence import DATA, exam_date, field  # noqa: E402

TEXT = {
    "repair / post-operative state": r"术后|修补|缝合完善|结扎完善",
    "enlarged left ventricle": r"左室[^,，。;；]{0,6}增大|左心增大|全心增大|左房、左室[^,，。;；]{0,6}增大",
    "ASD / PFO": r"房间隔缺损(?!修补)|小房缺|卵圆孔未闭",
    "mitral regurgitation": r"二尖瓣[^,，。;；]{0,3}反流|二、三尖瓣反流",
    "pulmonary hypertension": r"肺动脉高压",
    "pericardial effusion": r"心包(腔)?积液(?!消失)",
}
BINS = ((1, 14), (15, 90), (91, 10000))


def main():
    d = json.load(open(DATA, encoding="utf-8"))
    kids = collections.defaultdict(list)
    for p in d:
        day = exam_date(p["基本信息"].get("申请日期"))
        if day:
            kids[(p["基本信息"].get("姓名"), p["基本信息"].get("性别"))].append((day, p))
    pairs = []
    for k, v in kids.items():
        v.sort(key=lambda t: t[0])
        pairs += [(k, (b[0] - a[0]).days, a[1], b[1]) for a, b in zip(v, v[1:]) if a[0] < b[0]]
    imp = lambda p: " ".join(p.get("超声提示") or [])
    print("P(still reported | reported last time), by days between exams")
    print(f"  {'finding':32s}" + "".join(f"{f'{lo}-{hi}d' if hi < 9999 else f'>{lo - 1}d':>20s}" for lo, hi in BINS) + "   children")
    rng = np.random.default_rng(0)
    for name, rx in TEXT.items():
        cells, who = [], set()
        for lo, hi in BINS:
            hit = [(k, bool(re.search(rx, imp(b)))) for k, dt, a, b in pairs if lo <= dt <= hi and re.search(rx, imp(a))]
            who |= {k for k, _ in hit}
            cells.append(f"{sum(h for _, h in hit)}/{len(hit)}={np.mean([h for _, h in hit]):.2f}" if hit else "-")
        print(f"  {name:32s}" + "".join(f"{c:>20s}" for c in cells) + f"   {len(who)}")
    for name, key, tol in (("EF within 5 points", "射血", 5), ("LVIDd within 2 mm", "左室舒张末期内径", 2)):
        cells, who = [], set()
        for lo, hi in BINS:
            v = [(k, field(a, key), field(b, key)) for k, dt, a, b in pairs if lo <= dt <= hi]
            v = [(k, x, y) for k, x, y in v if x and y and x <= 100 and y <= 100]
            who |= {k for k, _, _ in v}
            h = [abs(x - y) <= tol for _, x, y in v]
            cells.append(f"{sum(h)}/{len(h)}={np.mean(h):.2f}")
        print(f"  {name:32s}" + "".join(f"{c:>20s}" for c in cells) + f"   {len(who)}")

    # facts that cannot vanish: a repair once reported should be in every later report
    lost = later = 0
    kl = set()
    for k, v in kids.items():
        seen = False
        for _, p in v:
            now = bool(re.search(TEXT["repair / post-operative state"], imp(p) + " ".join(p.get("超声描述") or [])))
            if seen:
                later += 1
                if not now:
                    lost += 1
                    kl.add(k)
            seen |= now
    print(f"later reports that no longer mention an earlier reported repair/operation: {lost}/{later} ({len(kl)} children)")
    nv = [len(v) for v in kids.values() if len(v) >= 3]
    ch = [sum(len(" ".join((p.get('超声描述') or []) + (p.get('超声提示') or []))) for _, p in v) for v in kids.values()]
    print(f"history length: max {max(len(v) for v in kids.values())} exams; longest child history {max(ch)} characters")


if __name__ == "__main__":
    main()
