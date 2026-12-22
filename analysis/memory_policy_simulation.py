"""Which follow-up memory rules help, and when do they hurt? See docs/research_story_three_contributions.md.

The finding sequences (present/absent per exam) come from real cohort A reports. The image reader is
simulated: each look is right with probability `acc`. One wrong statement is planted in the first
report. This tests the decision rule, NOT how a real LLM behaves. Prints aggregates only.
Usage: python3 analysis/memory_policy_simulation.py
"""
import collections
import concurrent.futures as cf
import functools
import json
import re
import sys

import numpy as np

sys.dont_write_bytecode = True
from finding_shelf_life import TEXT  # noqa: E402
from label_evidence import DATA, exam_date, field  # noqa: E402

FINDINGS = ["enlarged left ventricle", "mitral regurgitation", "pulmonary hypertension", "pericardial effusion"]
FLAG = 1.386                                        # |log-odds| below this = belief between 20% and 80%
logit = lambda p: np.log(p / (1 - p))
expit = lambda x: 1 / (1 + np.exp(-x))


def load():
    kids = collections.defaultdict(dict)
    for p in json.load(open(DATA, encoding="utf-8")):
        day = exam_date(p["基本信息"].get("申请日期"))
        if day:
            kids[(p["基本信息"].get("姓名"), p["基本信息"].get("性别"))].setdefault(day, p)
    out = []
    for v in kids.values():
        if len(v) > 1:
            ps = [v[k] for k in sorted(v)]
            imp = [" ".join(p.get("超声提示") or []) for p in ps]
            out.append((sorted(v), {f: np.array([bool(re.search(TEXT[f], t)) for t in imp]) for f in FINDINGS},
                        [field(p, "射血") for p in ps]))
    return out


def transitions(kids, names):
    """P(present | present before), P(present | absent before), prevalence; add-one smoothing."""
    n = np.ones((2, 2))
    prev = [1, 1]
    for _, s, _ in kids:
        for f in names:
            for a, b in zip(s[f], s[f][1:]):
                n[int(a), int(b)] += 1
            prev[int(s[f][0])] += 1
    return n[1, 1] / n[1].sum(), n[0, 1] / n[0].sum(), prev[1] / sum(prev)


@functools.lru_cache(maxsize=None)
def load_once():
    return load()


@functools.lru_cache(maxsize=None)
def run(policy, acc, believed=None, rho=0.5, bias=0.0, plant=True, reps=200, seed=0, stay_err=0.0):
    """rho: chance that a second look repeats the first look's answer; bias: chance that a reader error on
    a finding is systematic, i.e. recurs at every exam of that child; stay_err: overstate persistence."""
    kids = load_once()
    rng = np.random.default_rng(seed)
    believed = believed or acc
    llr = logit(believed)
    fold = np.arange(len(kids)) % 5
    params = {}
    for k in range(5):
        train = [x for x, g in zip(kids, fold) if g != k]
        pooled = transitions(train, FINDINGS)
        params[k] = {f: (pooled if "one rate" in policy else transitions(train, [f])) for f in FINDINGS}
    m = collections.defaultdict(list)
    for i, (_, seqs, _) in enumerate(kids):
        r = collections.defaultdict(list)
        for f in FINDINGS:
            s = seqs[f]
            stay, onset, prev = params[fold[i]][f]
            shift = stay_err - (.10 if "cautious" in policy else 0)   # cautious: assume findings change more often
            stay = min(.995, stay + shift)
            onset = max(.005, onset - shift)
            fixed = rng.random(reps) < bias          # systematic error for this child and finding
            wrong_sys = rng.random(reps) < 1 - acc

            def look():
                return s_t ^ np.where(fixed, wrong_sys, rng.random(reps) < 1 - acc)

            def relook(first):
                return np.where(rng.random(reps) < rho, first, look())

            s_t = s[0]
            y = np.full(reps, not s[0]) if plant else look()
            L = logit(prev) + np.where(y, llr, -llr)
            alive, length = np.ones(reps, bool), np.zeros(reps)
            for t in range(1, len(s)):
                s_t, y0 = s[t], y
                o = look()
                looks, flag = np.ones(reps), np.zeros(reps, bool)
                if policy == "no history":
                    y = o
                elif policy == "no history, 3 looks":
                    y = (o.astype(int) + relook(o) + relook(o)) >= 2
                    looks += 2
                elif policy.startswith("no history + base rate"):   # knows how common a finding is, not this child
                    L0 = logit(prev) + np.where(o, llr, -llr)
                    if "3 looks" in policy:
                        for _ in range(2):
                            L0 = L0 + np.where(relook(o), llr, -llr) * (1 - rho)
                        looks += 2
                    y, flag = L0 > 0, np.abs(L0) < FLAG
                elif policy == "copy previous report":
                    y = y0
                elif policy == "on conflict, follow history half the time":
                    y = np.where(rng.random(reps) < .5, y0, o)
                elif policy == "count repeated statements":   # carried-over text counted as new evidence
                    L = L + np.where(o, llr, -llr)
                    y = L > 0
                    L = L + np.where(y, llr, -llr)
                else:
                    p = expit(L)
                    if "last report only" in policy:      # ablation: no state carried beyond the previous conclusion
                        p = np.where(y0, believed, 1 - believed)
                    L = logit(np.clip(p * stay + (1 - p) * onset, 1e-6, 1 - 1e-6))
                    expect = L > 0
                    L = L + np.where(o, llr, -llr)
                    if "re-look" in policy:           # re-measure only when image and memory disagree
                        c = o != expect
                        for _ in range(2):
                            o2 = relook(o)
                            L = L + np.where(c, np.where(o2, llr, -llr) * (1 - rho), 0)
                            looks += c
                    y, flag = L > 0, np.abs(L) < FLAG
                    if "repeats counted" in policy:      # ablation: the copied sentence is stored as fresh evidence
                        L = L + np.where(y, llr, -llr)
                r["error"].append(np.mean(y != s_t))
                r["looks"].append(np.mean(looks))
                if t == 1 and s[1] == s[0]:
                    r["carry"].append(np.mean(y != s_t))
                same = s[t] == s[t - 1]
                r["false change" if same else "missed change"].append(np.mean(y != y0) if same else np.mean(y != s_t))
                r["flagged"].append(np.mean(flag))
                if not same:
                    r["missed, not flagged"].append(np.mean((y != s_t) & ~flag))
                alive &= y != s_t
                length += alive
            r["chain"].append(np.mean(length))
        for k, v in r.items():
            m[k].append((i, np.mean(v)))          # one value per child
    return {k: dict(v) for k, v in m.items()}


POLICIES = ["no history", "no history, 3 looks", "copy previous report", "on conflict, follow history half the time",
            "count repeated statements", "no history + base rate, 3 looks", "filter, one rate for all",
            "filter, one rate for all + re-look", "filter by type", "filter by type + re-look",
            "filter by type + re-look, repeats counted", "filter by type + re-look, cautious",
            "last report only, by type + re-look", "last report only, by type + re-look, cautious"]
OURS = "filter by type + re-look, cautious"
avg = lambda d: np.mean(list(d.values()))


def gain(control, key, plant, **kw):
    """Ours minus control, mean over children with a 95% bootstrap interval over children."""
    a, b = run(OURS, plant=plant, **kw)[key], run(control, plant=plant, **kw)[key]
    v = np.array([a[i] - b[i] for i in a if i in b])
    bs = np.random.default_rng(1).choice(v, (4000, len(v))).mean(1)
    return f"{v.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"


def table(title, policies=POLICIES, **kw):
    out = [f"\n{title}\n  {'rule':44s}{'carry':>7s}{'chain':>7s}{'false chg':>10s}{'missed chg':>11s}{'silent miss':>12s}{'flagged':>8s}{'error':>7s}{'looks':>7s}"]
    for p in policies:
        a, b = run(p, plant=True, **kw), run(p, plant=False, **kw)
        out.append(f"  {p:44s}{avg(a['carry']):7.2f}{avg(a['chain']):7.2f}{avg(b['false change']):10.2f}{avg(b['missed change']):11.2f}"
                   f"{avg(b['missed, not flagged']):12.2f}{avg(b['flagged']):8.2f}{avg(b['error']):7.2f}{avg(b['looks']):7.2f}")
    return "\n".join(out)


def gains(acc):
    return "\n".join(f"  acc {acc:.2f} vs {c:36s} " + "  ".join(f"{n} {gain(c, k, pl, acc=acc)}" for n, k, pl in (
        ("error", "error", False), ("false", "false change", False), ("missed", "missed change", False), ("carry", "carry", True)))
        for c in ("no history", "no history + base rate, 3 looks", "on conflict, follow history half the time"))


def main():
    kids = load_once()
    print(f"children {len(kids)}; follow-up steps {sum(len(d) - 1 for d, _, _ in kids)}")
    for f in FINDINGS:
        st, on, pv = transitions(kids, [f])
        ch = sum(int((s[f][1:] != s[f][:-1]).sum()) for _, s, _ in kids)
        print(f"  {f:26s} still present {st:.2f}   newly appears {on:.2f}   at first exam {pv:.2f}   changes {ch}")
    print("\ncarry: planted error still in the next report; chain: consecutive follow-ups with it;")
    print("false chg / missed chg / error: no planted error; silent miss: missed and not sent to a doctor; looks: image reads per finding")
    few = ["no history", "no history + base rate, 3 looks", "filter by type + re-look", OURS]
    with cf.ProcessPoolExecutor(4) as ex:
        main_t = [ex.submit(table, f"reader accuracy {a:.2f}", acc=a) for a in (.95, .85, .75, .65)]
        stress = [ex.submit(table, t, few, **kw) for t, kw in (
            ("second look always repeats the first (rho=1)", dict(acc=.85, rho=1.0)),
            ("second look independent (rho=0)", dict(acc=.85, rho=0.0)),
            ("half of reader errors recur at every exam of the child", dict(acc=.85, bias=.5)),
            ("harness believes 0.95, reader is 0.85", dict(acc=.85, believed=.95)),
            ("harness believes 0.85, reader is 0.65", dict(acc=.65, believed=.85)),
            ("persistence overstated by 0.10", dict(acc=.85, stay_err=.10)))]
        gs = [ex.submit(gains, a) for a in (.95, .85, .75, .65)]
        for f in main_t:
            print(f.result())
        print("\n=== stress tests at reader accuracy 0.85 unless stated ===")
        for f in stress:
            print(f.result())
        print(f"\n=== '{OURS}' minus control, 95% bootstrap interval over children (negative = ours better) ===")
        for f in gs:
            print(f.result())
    print("\n[EF] spread of the change between consecutive exams, points")
    gap, diff = [], []
    for days, _, ef in kids:
        for a, b, x, y in zip(days, days[1:], ef, ef[1:]):
            if x and y and max(x, y) <= 100:
                gap.append((b - a).days)
                diff.append(y - x)
    gap, diff = np.array(gap), np.array(diff)
    for lo, hi in ((1, 7), (8, 14), (15, 90), (91, 9999)):
        v = diff[(gap >= lo) & (gap <= hi)]
        mad = 1.4826 * np.median(np.abs(v - np.median(v)))
        print(f"  {lo:3d}-{hi:4d} d: n={len(v):3d}  SD {v.std(ddof=1):.1f}  robust SD {mad:.1f}  |change|>=5: {np.mean(abs(v) >= 5):.2f}  >=10: {np.mean(abs(v) >= 10):.2f}")


if __name__ == "__main__":
    main()
