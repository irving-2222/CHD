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

    # --- 3. longitudinal comparison: how often is a change put into words? -----
    # NB: "与前相仿" is almost always the template line "余探查情况与前相仿" ("remaining
    # findings similar to before"), i.e. NOT a judgement that EF is unchanged.
    change_words = r"较前|好转|加重|改善|恶化|恢复"
    pairs = []
    for v in groups.values():
        v.sort(key=lambda p: exam_date(p["基本信息"]["申请日期"]))
        for a, b in zip(v, v[1:]):
            ea, eb = field(a, "射血"), field(b, "射血")
            if None in (ea, eb) or ea > 100 or eb > 100:
                continue
            pairs.append((eb - ea, "比较" in text(b), bool(re.search(change_words, text(b)))))
    s = np.array(pairs, dtype=float)
    print(f"\n[longitudinal] consecutive exam pairs: n={len(s)}; later report compares with prior ('比较'): {int(s[:, 1].sum())}")
    for lo, hi in [(0, 3), (3, 6), (6, 10), (10, 100)]:
        m = (abs(s[:, 0]) >= lo) & (abs(s[:, 0]) < hi) & (s[:, 1] == 1)
        print(f"  |dEF| {lo}-{hi}: n={m.sum()}, explicit change wording ({change_words}) in {s[m, 2].mean():.2f}")

    # --- 4. analytic error propagation: 1 mm caliper error in LVIDs ----------
    print("\n[error propagation] dEF caused by +1 mm on LVIDs (FS fixed at 25%)")
    for dd in [25, 35, 45, 60]:
        ds = 0.75 * dd
        ef = lambda x: (teichholz_ml(dd) - teichholz_ml(x)) / teichholz_ml(dd) * 100
        print(f"  LVIDd={dd} mm: EF={ef(ds):.1f}%, dEF={ef(ds + 1) - ef(ds):.1f} points")


    # --- 5. clinicians' implicit age-dependent norm for "LV enlarged" ---------
    X, y = [], []
    for p in d:
        dd, a = field(p, "左室舒张末期内径"), age_years(p["基本信息"].get("年龄"))
        if dd is None:
            continue
        imp = " ".join(p.get("超声提示") or [])
        X.append((dd, np.log(a + 0.5)))
        y.append(bool(re.search(r"左室[^,，。;；]{0,4}增大|左心增大|全心增大|左房、左室[^,，。]{0,6}增大", imp)))
    w = logistic(np.array(X), np.array(y, dtype=float))
    print(f"\n[implicit norm] logit(P('LV enlarged' in impression)) = {w[0]:.2f} + {w[1]:.3f}*LVIDd + {w[2]:.2f}*log(age+0.5); n={len(y)}")
    for a in [0.5, 2, 6, 10, 14]:
        print(f"  age {a:>4}y: 50% threshold LVIDd = {-(w[0] + w[2] * np.log(a + 0.5)) / w[1]:.1f} mm")
    print("  (adult ASE upper limits are ~52-58 mm; an adult cutoff would miss most of these)")

    # --- 6. similar-case retrieval on measurements: disease, age, or same child?
    feats = ["左室舒张末期内径", "左室收缩末期内径", "左房内径", "主动脉根部内径", "室间隔", "舒张末期左室后壁",
             "主肺动脉内径", "射血", "二尖瓣E峰", "二尖瓣A峰", "主动脉流速", "肺动脉流速"]
    groups_dx = [("DCM", "扩张性心肌病|充血性"), ("myocarditis", "心肌炎"), ("renal", "肾|尿毒症"), ("LVNC", "致密化"),
                 ("dystrophy", "肌营养不良"), ("kawasaki", "川崎|冠状动脉"), ("CHD", "缺损|法洛|导管未闭|缩窄|术后")]
    Z, ages, lab, who = [], [], [], []
    for p in d:
        b = p["基本信息"]
        v = [field(p, f) for f in feats]
        g = next((g for g, pat in groups_dx if re.search(pat, b.get("临床诊断") or "")), None)
        if None in v or g is None or v[7] > 100:
            continue
        Z.append(v); ages.append(age_years(b.get("年龄"))); lab.append(g); who.append(pid(p))
    Z, ages, lab = np.array(Z), np.array(ages), np.array(lab)
    chance = sum((lab == l).mean() ** 2 for l in set(lab))
    A = np.c_[np.ones(len(ages)), np.log(ages + 0.5), np.log(ages + 0.5) ** 2]
    print(f"\n[retrieval] 1-NN on {len(feats)} measurements, n={len(Z)} reports with an etiology group (chance same-etiology {chance:.2f})")
    for name, M in [("raw", Z), ("age-residualized", Z - A @ np.linalg.lstsq(A, Z, rcond=None)[0])]:
        M = (M - M.mean(0)) / M.std(0)
        D = ((M[:, None] - M[None]) ** 2).sum(-1)
        np.fill_diagonal(D, np.inf)
        same_child = np.mean([who[int(np.argmin(D[i]))] == who[i] for i in range(len(M))])
        hit, dage = [], []
        for i in range(len(M)):
            j = next(j for j in np.argsort(D[i]) if who[j] != who[i])
            hit.append(lab[j] == lab[i]); dage.append(abs(ages[j] - ages[i]))
        print(f"  {name}: top-1 is the same child {same_child:.2f}; other-child top-1 same etiology {np.mean(hit):.2f}; "
              f"median |d age| {np.median(dage):.1f}y (random pairs {np.median(abs(ages[:, None] - ages[None])):.1f}y)")


    # --- 7. variogram: does EF change grow with the interval between exams? ---
    pr = []
    for v in groups.values():
        v = [q for q in v if field(q, "射血") and field(q, "射血") < 100]
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                h = abs((exam_date(v[j]["基本信息"]["申请日期"]) - exam_date(v[i]["基本信息"]["申请日期"])).days)
                pr.append((h, field(v[j], "射血") - field(v[i], "射血")))
    pr = np.array(pr, dtype=float)
    print(f"\n[variogram] all within-patient exam pairs: n={len(pr)}; semivariance = 0.5*mean(dEF^2)")
    for lo, hi in [(0, 4), (4, 8), (8, 15), (15, 30), (30, 60), (60, 120), (120, 365), (365, 2000)]:
        m = (pr[:, 0] >= lo) & (pr[:, 0] < hi)
        g = 0.5 * np.mean(pr[m, 1] ** 2)
        print(f"  {lo:>4}-{hi:<4} d: n={m.sum():4d}, semivariance {g:5.1f} (SD of dEF {np.sqrt(2 * g):.1f})")
    m = pr[:, 0] < 4
    print(f"  nugget (0-4 d) -> per-exam measurement SD ~ {np.sqrt(0.5 * np.mean(pr[m, 1] ** 2)):.1f} EF points (upper bound: real change in 0-4 d is included)")

def logistic(X, y, iters=50):
    X = np.c_[np.ones(len(X)), X]
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(len(w))
        w += np.linalg.solve(H, X.T @ (y - p))
    return w


if __name__ == "__main__":
    main()
