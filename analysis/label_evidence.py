"""Evidence behind the research directions in docs/research_directions.md.

Reads data/all_people.json (cohort A, 599 structured reports) and prints only
aggregate statistics -- no names, IDs or dates of individual patients.

Usage: python3 analysis/label_evidence.py
"""
import collections
import datetime
import json
import re
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data" / "all_people.json"
SECTIONS = ["一、普通心脏M型超声检查", "二、普通二维超声心动图和彩色多普勒超声检查", "三、左心功能及血液动力学测定"]


def num(x):
    m = re.search(r"\d+(\.\d+)?", str(x)) if x is not None else None
    return float(m.group()) if m else None


def field(p, pattern):
    """First numeric value whose (noisy) key matches pattern; tolerates key typos/unit variants."""
    for sec in SECTIONS:
        for k, v in (p.get(sec) or {}).items():
            if re.search(pattern, k):
                x = num(v)
                if x is not None:
                    return x
    return None


def exam_date(s):
    m = re.findall(r"\d+", s or "")
    try:
        return datetime.date(int(m[0]), int(m[1]), int(m[2]))
    except (IndexError, ValueError):
        return None


def age_years(s):
    y = re.search(r"(\d+)岁", s or "")
    m = re.search(r"(\d+)月", s or "")
    return (int(y.group(1)) if y else 0) + (int(m.group(1)) / 12 if m else 0)


def teichholz_ml(d_mm):
    d = d_mm / 10
    return 7 / (2.4 + d) * d ** 3


def text(p):
    return " ".join(p.get("超声描述") or [])


def main():
    d = json.load(open(DATA, encoding="utf-8"))
    print(f"reports: {len(d)}")

    # --- 1. cohort structure -------------------------------------------------
    pid = lambda p: (p["基本信息"].get("姓名"), p["基本信息"].get("性别"))  # 门诊号 is missing in 397/599
    groups = collections.defaultdict(list)
    for p in d:
        if exam_date(p["基本信息"].get("申请日期")):
            groups[pid(p)].append(p)
    n_exam = collections.Counter(len(v) for v in groups.values())
    print(f"patients (name+sex proxy): {len(groups)}; with >=2 exams: {sum(c for k, c in n_exam.items() if k >= 2)}; "
          f">=3 exams: {sum(c for k, c in n_exam.items() if k >= 3)}")
    ages = np.array([age_years(p["基本信息"].get("年龄")) for p in d])
    print(f"age (years) p10/p50/p90: {np.percentile(ages, [10, 50, 90]).round(1)}")

    # --- 2. what the EF label is ---------------------------------------------
    ok = []
    for p in d:
        r = dict(dd=field(p, "左室舒张末期内径"), ds=field(p, "左室收缩末期内径"),
                 edv=field(p, "舒张末期容量"), esv=field(p, "收缩末期容量"), ef=field(p, "射血"))
        if all(v is not None for v in r.values()) and r["ef"] < 100:
            ok.append(r)
    dv = np.array([teichholz_ml(r["dd"]) - r["edv"] for r in ok])
    de = np.array([(r["edv"] - r["esv"]) / r["edv"] * 100 - r["ef"] for r in ok])
    print(f"\n[EF label] n={len(ok)}  Teichholz(LVIDd)-EDV p5/p50/p95: {np.percentile(dv, [5, 50, 95]).round(1)} ml; "
          f"EF(from volumes)-EF(table) p5/p50/p95: {np.percentile(de, [5, 50, 95]).round(1)}")
    print("  -> table EF is M-mode Teichholz, i.e. a function of two 1D diameters only")

    def ef_teich(p):
        dd, ds = field(p, "左室舒张末期内径"), field(p, "左室收缩末期内径")
        if dd and ds and dd > ds:
            return (teichholz_ml(dd) - teichholz_ml(ds)) / teichholz_ml(dd) * 100
        return None

    gap = np.array([ef_teich(p) - field(p, "射血") for p in d
                    if ef_teich(p) is not None and field(p, "射血") and field(p, "射血") < 100])
    print(f"  EF(Teichholz from LVIDd/LVIDs) - EF(table): n={len(gap)}, |gap|>5 in {(abs(gap) > 5).sum()} reports "
          f"-> table EF is occasionally overwritten by another method (mixed label provenance)")

    simpson = []
    for p in d:
        t = text(p)
        m = re.search(r"(?:[Ss]impson[^=＝]*|双平面[^=＝]*)[=＝]\s*(\d+(\.\d+)?)", t)
        if m and ef_teich(p) is not None:
            simpson.append((ef_teich(p), float(m.group(1)), bool(re.search("不协调|欠协调|矛盾运动", t))))
    s = np.array(simpson, dtype=float)
    g = s[:, 0] - s[:, 1]
    print(f"  reports quoting Simpson/biplane EF: n={len(s)}; Teichholz(diameters) - Simpson: median {np.median(g):.1f}, "
          f"IQR {np.percentile(g, [25, 75]).round(1)}, max {g.max():.1f}, gap>=5 in {(g >= 5).sum()}")
    for flag, name in [(1, "dyssynchrony/paradoxical motion in text"), (0, "no such text")]:
        m = s[:, 2] == flag
        print(f"    {name} (n={m.sum()}): median gap {np.median(g[m]):.1f}, mean {g[m].mean():.1f}")

    # --- 3. test-retest noise: consecutive exams the sonographer called unchanged
    same = []
    for v in groups.values():
        v.sort(key=lambda p: exam_date(p["基本信息"]["申请日期"]))
        for a, b in zip(v, v[1:]):
            ea, eb, la = field(a, "射血"), field(b, "射血"), field(a, "左室舒张末期内径")
            if None in (ea, eb, la) or ea > 100 or eb > 100:
                continue
            if "相仿" in text(b):
                same.append((eb - ea, la, age_years(a["基本信息"].get("年龄"))))
    s = np.array(same)
    print(f"\n[test-retest] consecutive pairs whose later report says '与前相仿': n={len(s)}")
    print(f"  dEF p5/p25/p50/p75/p95: {np.percentile(s[:, 0], [5, 25, 50, 75, 95]).round(1)}; "
          f"|dEF|>=5: {(abs(s[:, 0]) >= 5).sum()}, >=10: {(abs(s[:, 0]) >= 10).sum()}")
    for lo, hi in [(0, 3), (3, 10), (10, 20)]:
        m = (s[:, 2] >= lo) & (s[:, 2] < hi)
        print(f"  age {lo}-{hi}y n={m.sum()}: median|dEF|={np.median(abs(s[m, 0])):.1f}, p90={np.percentile(abs(s[m, 0]), 90):.1f}")

    # --- 4. analytic error propagation: 1 mm caliper error in LVIDs ----------
    print("\n[error propagation] dEF caused by +1 mm on LVIDs (FS fixed at 25%)")
    for dd in [25, 35, 45, 60]:
        ds = 0.75 * dd
        ef = lambda x: (teichholz_ml(dd) - teichholz_ml(x)) / teichholz_ml(dd) * 100
        print(f"  LVIDd={dd} mm: EF={ef(ds):.1f}%, dEF={ef(ds + 1) - ef(ds):.1f} points")


if __name__ == "__main__":
    main()
