"""Do follow-up reports repeat the previous report? Evidence for docs/research_story_three_contributions.md.

Compares consecutive exams of the same child with pairs of different children. Prints aggregates only.
Usage: python3 analysis/history_carryover.py
"""
import collections
import json
import re
import sys

import numpy as np

sys.dont_write_bytecode = True
from label_evidence import DATA, exam_date, field  # noqa: E402

STOCK = 5  # a sentence used for >= STOCK children is boilerplate


def sentences(p):
    out = []
    for s in re.split(r"[。;；]", " ".join(p.get("超声描述") or [])):
        s = re.sub(r"\s+", "", re.sub(r"^\s*\d+[.、]\s*", "", s.strip()))
        if len(s) > 5 and "比较" not in s:
            out.append(s)
    return out


def main():
    d = json.load(open(DATA, encoding="utf-8"))
    kids = collections.defaultdict(list)
    for p in d:
        day = exam_date(p["基本信息"].get("申请日期"))
        if day:
            kids[(p["基本信息"].get("姓名"), p["基本信息"].get("性别"))].append((day, p))
    pairs = []
    for v in kids.values():
        v.sort(key=lambda t: t[0])
        pairs += [(a, b) for a, b in zip(v, v[1:]) if a[0] < b[0]]
    use = collections.Counter()
    for v in kids.values():
        use.update({s for _, p in v for s in sentences(p)})
    print(f"children {len(kids)}; with >=2 exam dates {sum(len({t for t, _ in v}) > 1 for v in kids.values())}; consecutive pairs {len(pairs)}")

    visits = np.array([len({t for t, _ in v}) for v in kids.values()])
    print("children by number of exam dates: " + ", ".join(f">={k}: {(visits >= k).sum()}" for k in (2, 3, 5, 10)))

    def repeated(prev, cur):
        prev = set(sentences(prev))
        cur = [s for s in sentences(cur) if use[s] < STOCK]
        return sum(s in prev for s in cur), len(cur)

    same = np.array([repeated(a[1], b[1]) for a, b in pairs])
    rng = np.random.default_rng(0)
    allp = [(k, p) for k, v in kids.items() for _, p in v]
    other = []
    while len(other) < 3000:
        i, j = rng.integers(len(allp), size=2)
        if allp[i][0] != allp[j][0]:
            other.append(repeated(allp[i][1], allp[j][1]))
    other = np.array(other)
    print(f"non-boilerplate sentences repeated word for word: from own previous report {same[:, 0].sum() / same[:, 1].sum():.2f}; "
          f"from another child's report {other[:, 0].sum() / other[:, 1].sum():.3f}")

    # one-decimal millimetre values in the text (defect widths, annuli): exact repeats
    num = lambda p: {(re.sub(r"\d+(\.\d+)?", "#", s), i, x) for s in sentences(p) for i, x in enumerate(re.findall(r"(\d+\.\d+)mm(?!Hg)", s))}
    hit = tot = 0
    for a, b in pairs:
        A = {(s, i): x for s, i, x in num(a[1])}
        for s, i, x in num(b[1]):
            if (s, i) in A:
                tot += 1
                hit += A[(s, i)] == x
    print(f"decimal mm values in matching sentences: identical to the previous exam {hit}/{tot}")

    ef = [(field(a[1], "射血"), field(b[1], "射血")) for a, b in pairs]
    ef = np.array([(x, y) for x, y in ef if x and y and x <= 100 and y <= 100])
    big = np.abs(ef[:, 1] - ef[:, 0]) >= 10
    print(f"pairs with EF change >=10 points: {big.sum()}/{len(ef)} (down {(ef[:, 1] - ef[:, 0] <= -10).sum()}, up {(ef[:, 1] - ef[:, 0] >= 10).sum()})")
    alike = [bool(re.search(r"与前(相仿|相似|大致相仿)", " ".join(b[1].get("超声描述") or []))) for a, b in pairs]
    print(f"follow-ups containing '余…与前相仿': {sum(alike)}/{len(pairs)}")


if __name__ == "__main__":
    main()
