"""Does each layer of a three-layer follow-up memory earn its place? See docs/research_story_three_contributions.md.

Real: cohort A finding sequences, exam order in calendar time, post-operative/defect status.
Simulated: the image reader. Its accuracy differs by finding x condition x view (spread `sd`), and for
some child/finding/view it is always wrong (`sysrate`, e.g. unusual anatomy). A doctor checks every
flagged item plus a random `audit` share of the rest. The flag threshold is tuned so that every policy
sends the same share of items to the doctor. This tests the design logic, NOT a real LLM.
Prints aggregates only. Usage: python3 analysis/layered_memory_simulation.py
"""
import collections
import concurrent.futures as cf
import json
import re
import sys

import numpy as np

sys.dont_write_bytecode = True
from finding_shelf_life import TEXT  # noqa: E402
from label_evidence import DATA, exam_date, field  # noqa: E402

FINDINGS = ["enlarged left ventricle", "mitral regurgitation", "pulmonary hypertension", "pericardial effusion"]
VIEWS, RHO, MEAN, BUDGET = 3, .5, .85, .10
logit = lambda p: np.log(p / (1 - p))
expit = lambda x: 1 / (1 + np.exp(-x))

# name -> (patient state, child-specific corrections, reader experience, archive re-scoring, looks without memory)
POLICIES = {
    "no memory, 1 look": (0, 0, "", 0, 1),
    "no memory, 3 looks": (0, 0, "", 0, 3),
    "patient state only": (1, 0, "", 0, 0),
    "+ child corrections": (1, 1, "", 0, 0),
    "+ reader experience": (1, 0, "full", 0, 0),
    "+ both": (1, 1, "full", 0, 0),
    "+ both, trust per view only": (1, 1, "view", 0, 0),
    "+ both, coarse-to-fine trust": (1, 1, "shrunk", 0, 0),
    "+ both, re-score archived looks": (1, 1, "full", 1, 0),
}
FULL = "+ both"


def load():
    kids = collections.defaultdict(dict)
    for p in json.load(open(DATA, encoding="utf-8")):
        day = exam_date(p["基本信息"].get("申请日期"))
        if day:
            kids[(p["基本信息"].get("姓名"), p["基本信息"].get("性别"))].setdefault(day, p)
    exams, trans, prev = [], np.ones((4, 2, 2)), np.ones((4, 2))
    for i, v in enumerate(kids.values()):
        last = None
        txt = {k: " ".join(p.get("超声提示") or []) for k, p in v.items()}
        cond = int(any(re.search(r"术后|修补|缺损|未闭", t) for t in txt.values()))
        for t, day in enumerate(sorted(v)):
            s = np.array([bool(re.search(TEXT[f], txt[day])) for f in FINDINGS])
            exams.append((day, i, t, cond, s, last))
            if last is None:
                prev[np.arange(4), s.astype(int)] += 1
            else:
                trans[np.arange(4), last.astype(int), s.astype(int)] += 1
            last = s
    exams.sort(key=lambda e: (e[0], e[1]))
    stay = trans[:, 1, 1] / trans[:, 1].sum(1) - .10          # cautious: assume findings change more often
    onset = trans[:, 0, 1] / trans[:, 0].sum(1) + .10
    return exams, len(kids), stay, onset, prev[:, 1] / prev.sum(1)


def run(policy, thr, sd=.08, sysrate=.10, audit=.10, plant=False, reps=60, seed=0):
    state, child, exper, archive, fixed = POLICIES[policy]
    exams, n, stay, onset, prev = load()
    rng = np.random.default_rng(seed)
    R = np.arange(reps)
    acc = np.clip(MEAN + sd * rng.normal(size=(reps, 4, 2, VIEWS)), .55, .99)
    broken = rng.random((reps, n, 4, VIEWS)) < sysrate
    ok, tot = np.zeros((reps, 4, 2, VIEWS)), np.zeros((reps, 4, 2, VIEWS))      # layer 3
    cok, ctot = np.zeros((reps, n, 4, VIEWS)), np.zeros((reps, n, 4, VIEWS))    # layer 2: corrections
    L = np.tile(logit(prev), (reps, n, 1))                                      # layer 2: state
    doubts = []
    past = collections.defaultdict(list)                                        # layer 1: raw looks
    final = np.zeros((reps, n, 4), bool)
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    step = lambda x, f: logit(np.clip(expit(x) * stay[f] + (1 - expit(x)) * onset[f], 1e-4, 1 - 1e-4))

    def rel(i, f, c):
        if exper in ("full", "shrunk"):
            a, b = ok[:, f, c], tot[:, f, c]
        elif exper == "view":
            a, b = ok.sum((1, 2)), tot.sum((1, 2))
        else:
            a = b = 0
        base = MEAN
        if exper == "shrunk":                                 # fine cells borrow from the view's overall record
            base = (MEAN * 10 + ok.sum((1, 2))) / (10 + tot.sum((1, 2)))
        r = np.broadcast_to((base * 10 + a) / (10 + b), (reps, VIEWS))
        if child:
            r = (3 * r + cok[:, i, f]) / (3 + ctot[:, i, f])
        return np.clip(r, .5, .97)

    for _, i, t, c, s, last in exams:
        for f in range(4):
            r = rel(i, f, c)
            order = np.argsort(-(r - 1e-6 * np.arange(VIEWS)), 1) if exper or child else np.tile(np.arange(VIEWS), (reps, 1))
            if not state:
                prior = np.full(reps, logit(prev[f]))
            elif archive and t:
                prior = np.full(reps, logit(prev[f]))                 # replay the archive with today's reliabilities
                for obs, used, views, seen in past[i, f]:
                    for k in range(VIEWS):
                        w = logit(r[R, views[:, k]]) * np.where(k, 1 - RHO, 1)
                        prior = prior + used[:, k] * np.where(obs[:, k], w, -w)
                    prior = np.where(seen >= 0, np.where(seen > 0, 4., -4.), prior)
                    prior = step(prior, f)
            else:
                prior = step(L[:, i, f], f) if t else np.full(reps, logit(prev[f]))
            right = np.zeros((reps, VIEWS), bool)
            for k in range(VIEWS):
                v = order[:, k]
                ind = rng.random(reps) < acc[R, f, c, v]
                right[:, k] = ind if not k else np.where(rng.random(reps) < RHO, right[:, 0], ind)
            right &= ~broken[R[:, None], i, f, order]
            wrong_report = plant and t == 0
            if wrong_report:
                right[:] = False
            obs = np.where(right, s[f], ~s[f])
            w = logit(r[R[:, None], order]) * np.where(np.arange(VIEWS), 1 - RHO, 1)
            ev = np.where(obs, w, -w)
            used = np.zeros((reps, VIEWS), bool)
            used[:, 0] = True
            x = prior + ev[:, 0]
            if fixed:
                used[:, :fixed] = True
                x = prior + ev[:, :fixed].sum(1)
            elif t:
                clash = obs[:, 0] != (prior > 0)
                for k in (1, 2):
                    used[:, k] = clash
                    x = x + np.where(clash, ev[:, k], 0)
            doubt = np.abs(x) + 1e-3 * rng.random(reps)       # tiny noise breaks ties so budgets match
            y, flag = x > 0, doubt < thr
            chk = np.zeros(reps, bool) if wrong_report else flag | (rng.random(reps) < audit)
            if t:
                doubts.append(doubt)
                m = out[i]
                m["error"].append(np.mean(y != s[f]))
                m["silent error"].append(np.mean((y != s[f]) & ~flag))
                m["flagged"].append(np.mean(flag))
                m["looks"].append(used.sum(1).mean())
                same = last[f] == s[f]
                m["false change" if same else "missed change"].append(np.mean((y != last[f]) & ~flag) if same else np.mean((y != s[f]) & ~flag))
                if t == 1 and same:
                    m["carry"].append(np.mean((y != s[f]) & ~flag))
            final[:, i, f] = np.where(chk, s[f], y)
            L[:, i, f] = np.where(chk, np.where(s[f], 4., -4.), x)
            past[i, f].append((obs, used, order, np.where(chk, int(s[f]), -1)))
            for k in range(VIEWS):                                    # doctor feedback teaches layers 2 and 3
                g = chk & used[:, k]
                np.add.at(tot, (R[g], f, c, order[g, k]), 1)
                np.add.at(ok, (R[g], f, c, order[g, k]), right[g, k])
                np.add.at(ctot, (R[g], i, f, order[g, k]), 1)
                np.add.at(cok, (R[g], i, f, order[g, k]), right[g, k])
    res = {k: {i: np.mean(m[k]) for i, m in out.items() if k in m} for k in ("error", "silent error", "flagged", "looks", "false change", "missed change", "carry")}
    # threshold that would send `BUDGET` of follow-up items to the doctor, each child weighted equally
    w = np.concatenate([np.full(reps, 1 / len(out[i]["error"])) for _, i, t, *_ in exams if t for _ in range(4)])
    d = np.concatenate(doubts)
    o = np.argsort(d)
    res["thr"] = d[o][np.searchsorted(np.cumsum(w[o]) / w.sum(), BUDGET)]
    return res


def tuned(policy, **kw):
    thr = 1.
    for _ in range(3):                                        # feedback changes the memory, so iterate
        thr = run(policy, thr, reps=15, **kw)["thr"]
    a = run(policy, thr, **kw)
    a["carry"] = run(policy, thr, plant=True, **kw)["carry"]
    return a


SCENES = {
    "main: accuracy differs by finding/condition/view (SD 0.08), 10% child-specific blind spots": {},
    "reader equally good everywhere, no blind spots": dict(sd=0., sysrate=0.),
    "accuracy differs, no blind spots": dict(sysrate=0.),
    "blind spots 20%": dict(sysrate=.20),
    "doctor checks only flagged items (no random audit)": dict(audit=0.),
}
COLS = ("silent error", "error", "false change", "missed change", "carry", "looks", "flagged")


def job(a):
    return tuned(a[0], **SCENES[a[1]])


def ef_baseline():
    """Real data: is the child's own running average a better reference for the next EF than the last value?"""
    kids = collections.defaultdict(dict)
    for p in json.load(open(DATA, encoding="utf-8")):
        day, ef = exam_date(p["基本信息"].get("申请日期")), field(p, "射血")
        if day and ef and ef <= 100:
            kids[(p["基本信息"].get("姓名"), p["基本信息"].get("性别"))].setdefault(day, ef)
    rows = []
    for v in kids.values():
        e = [v[k] for k in sorted(v)]
        r = [(abs(e[t] - e[t - 1]), abs(e[t] - np.mean(e[max(0, t - 3):t])), abs(e[t] - np.mean(e[:t]))) for t in range(2, len(e))]
        if r:
            rows.append((np.mean(r, 0), np.mean([[x >= 10 for x in q] for q in r], 0)))
    a, b = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(f"\n[real EF] children with >=3 exams: {len(a)}. Distance from the next EF to a reference taken from earlier exams")
    for k, n in enumerate(("last value", "mean of last 3", "mean of all earlier")):
        d = a[:, k] - a[:, 0]
        ci = np.percentile(np.random.default_rng(1).choice(d, (4000, len(d))).mean(1), (2.5, 97.5))
        print(f"  {n:22s} mean abs difference {a[:, k].mean():.2f} points (vs last value {d.mean():+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]); looks like a >=10-point change {b[:, k].mean():.2f}")


def main():
    ef_baseline()
    jobs = [(p, sc) for sc in SCENES for p in POLICIES]
    with cf.ProcessPoolExecutor(4) as ex:
        res = dict(zip(jobs, ex.map(job, jobs)))
    print("Follow-up exams only. All error columns except 'error' count mistakes that were not sent to the doctor.")
    print("carry: wrong statement planted in the first report, still there at the next exam.")
    for sc in SCENES:
        print(f"\n{sc}\n  {'memory':42s}" + "".join(f"{c:>14s}" for c in COLS))
        for p in POLICIES:
            print(f"  {p:42s}" + "".join(f"{np.mean(list(res[p, sc][c].values())):14.3f}" for c in COLS))
        for ref in ("no memory, 1 look", "no memory, 3 looks", "patient state only", "+ child corrections", "+ reader experience"):
            v = {c: np.array([res[FULL, sc][c][i] - x for i, x in res[ref, sc][c].items()]) for c in ("silent error", "false change", "missed change", "carry")}
            ci = lambda d: np.percentile(np.random.default_rng(1).choice(d, (3000, len(d))).mean(1), (2.5, 97.5))
            print(f"    ours minus {ref:27s} " + "  ".join(f"{c} {d.mean():+.3f} [{ci(d)[0]:+.3f}, {ci(d)[1]:+.3f}]" for c, d in v.items()))


if __name__ == "__main__":
    main()
