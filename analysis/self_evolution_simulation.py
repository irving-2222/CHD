"""If every exam is checked against its report, does a reader with fixed parameters get better with use?
See docs/research_plan.md.

Real: which findings each child of cohort A had, and the order of the exams. Simulated: the reader. It has
VIEWS x WAYS ways of reading, each with its own accuracy for every finding x condition, and uses LOOKS of them per
exam. "Learning" = keeping a score card per way, updated after each answer is handed in, and picking and weighing ways by it.
Some mistakes are shared: a poor clip (`poor`), or a child that a view always misreads (`stuck`; `shared` = share
of those in which every view is wrong the same way). Tests the design logic, NOT a real model. Aggregates only.
Usage: python3 analysis/self_evolution_simulation.py
"""
import collections
import concurrent.futures as cf
import re
import sys

import numpy as np

sys.dont_write_bytecode = True
from common import children  # noqa: E402

FINDINGS = (r"左室[^,，。;；]{0,6}增大|左心增大|全心增大|左房、左室[^,，。;；]{0,6}增大",      # enlarged left ventricle
            r"二尖瓣[^,，。;；]{0,3}反流|二、三尖瓣反流", r"肺动脉高压", r"心包(腔)?积液(?!消失)")  # MR, PH, effusion
VIEWS, WAYS, LOOKS, MEAN, K, NF = 4, 3, 2, .80, 10, len(FINDINGS)
V = VIEWS * WAYS
VIEW = np.repeat(np.arange(VIEWS), WAYS)
logit = lambda p: np.log(p / (1 - p))
expit = lambda x: 1 / (1 + np.exp(-x))


def load():
    kids = children()
    exams, trans, prev = [], np.ones((NF, 2, 2)), np.ones((NF, 2))
    for i, v in enumerate(kids.values()):
        txt, last = {d: " ".join(p.get("超声提示") or []) for d, p in v.items()}, None
        cond = int(any(re.search(r"术后|修补|缺损|未闭", t) for t in txt.values()))        # structural disease or not
        for t, day in enumerate(sorted(v)):
            s = np.array([bool(re.search(f, txt[day])) for f in FINDINGS])
            exams.append((day, i, t, cond, s))
            if last is None:
                prev[np.arange(NF), s.astype(int)] += 1
            else:
                trans[np.arange(NF), last.astype(int), s.astype(int)] += 1
            last = s
    exams.sort(key=lambda e: (e[0], e[1]))
    stay = trans[:, 1, 1] / trans[:, 1].sum(1) - .10          # cautious: assume findings change more often
    onset = trans[:, 0, 1] / trans[:, 0].sum(1) + .10
    return exams, len(kids), stay, onset, prev[:, 1] / prev.sum(1)


def run(learn, copies=1, sd=.12, stuck=.06, shared=.25, poor=.06, reps=40, seed=0):
    """copies: repeat the cohort as new children. sd: how much the ways of reading differ in accuracy."""
    exams, n, stay, onset, prev = load()
    exams = [(d, i + a * n, *e) for d, i, *e in exams for a in range(copies)]
    n *= copies
    rng = np.random.default_rng(seed)
    q = np.clip(MEAN + sd * rng.normal(size=(reps, NF, 2, V, 2)), .5, .98)      # P(correct | way, truth 0/1)
    every = rng.random((reps, n, NF)) < stuck * shared
    bad = ((rng.random((reps, n, NF, VIEWS)) < stuck * (1 - shared)) | every[..., None])[..., VIEW]
    val = (rng.random((reps, n, NF, VIEWS)) < .5)[..., VIEW]
    val = np.where(every[..., None], val[..., :1], val)
    C = np.zeros((reps, NF, 2, V, 2, 2))                                        # score card: [truth, right?]
    hist = collections.defaultdict(list)                                       # (child, finding) -> evidence per exam
    wrong = []

    def llr(r, o):                                                             # log P(o|1)/P(o|0)
        return np.where(o, np.log(r[..., 1] / (1 - r[..., 0])), np.log((1 - r[..., 1]) / r[..., 0]))

    for _, i, _, c, s in exams:
        for f in range(NF):
            m = C[:, f, c].sum(-1)                                             # reps x V x truth
            r = np.clip((MEAN * K + C[:, f, c, ..., 1]) / (K + m), .3, .98)
            # pick ways from different views: at random, or by sampled quality (which keeps exploring)
            score = r.sum(-1) - 1 + rng.normal(size=(reps, V)) / np.sqrt(m.sum(-1) + K) if learn else rng.random((reps, V))
            top = score == score.reshape(reps, VIEWS, WAYS).max(-1)[:, VIEW]
            used = np.zeros((reps, V), bool)
            np.put_along_axis(used, np.argsort(-(score + 100 * top), 1)[:, :LOOKS], True, 1)
            ok = (rng.random((reps, V)) < q[:, f, c, :, int(s[f])]) & ~(rng.random((reps, VIEWS)) < poor)[:, VIEW]
            o = np.where(bad[:, i, f], np.where(rng.random((reps, V)) < .92, val[:, i, f], ~val[:, i, f]), np.where(ok, s[f], ~s[f]))
            # answer from this child's exams so far
            H = hist[i, f]
            H.append((o, used, c))
            x = np.full(reps, logit(prev[f]))
            for k, (oo, uu, cc) in enumerate(H):
                if k:
                    p = expit(x)
                    x = logit(np.clip(p * stay[f] + (1 - p) * onset[f], 1e-5, 1 - 1e-5))
                rr = np.clip((MEAN * K + C[:, f, cc, ..., 1]) / (K + C[:, f, cc].sum(-1)), .3, .98)
                x = x + (llr(rr, oo) * uu).sum(1)
            wrong.append((x > 0) != s[f])
            if learn:                                                          # only now open the report
                C[:, f, c, :, int(s[f]), 1] += used & (o == s[f])
                C[:, f, c, :, int(s[f]), 0] += used & (o != s[f])
    return np.stack(wrong)


SCENES = {"239 children (cohort A)": {}, "717 children (cohort A three times)": dict(copies=3),
          "717 children, all ways equally good": dict(copies=3, sd=0.)}


def job(a):
    return run(a[1], **SCENES[a[0]])


def main():
    jobs = [(s, learn) for s in SCENES for learn in (False, True)]
    with cf.ProcessPoolExecutor(4) as ex:
        res = dict(zip(jobs, ex.map(job, jobs)))
    print(f"{'error by quarter of the exam stream':40s}{'':18s}" + "".join(f"{q:>8s}" for q in ("1st", "2nd", "3rd", "4th")))
    for (s, learn), e in res.items():
        part = np.arange(len(e)) * 4 // len(e)
        print(f"{s:40s}{'checks answers' if learn else 'no learning':18s}" + "".join(f"{e[part == a].mean():8.3f}" for a in range(4)))


if __name__ == "__main__":
    main()
