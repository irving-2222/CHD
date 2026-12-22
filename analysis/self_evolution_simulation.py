"""Can a follow-up harness get better with use when nobody tells it what was right?
See docs/research_story_self_evolving.md.

Real: cohort A finding sequences and exam order. Simulated: the reader. The harness has VIEWS x WAYS ways of
reading (view x tool/prompt); each has its own sensitivity/specificity for every finding x condition. Ways that
share a view also share mistakes: a poor clip (`poor`), or a child this view always misreads (`stuck`; `shared` =
share of those in which every view is wrong the same way). At each exam it uses LOOKS ways from different views.
It keeps a score card per finding x condition x way; the methods differ only in WHO grades a look.
Answers are always given before later exams are seen. Tests the design logic, NOT a real LLM. Aggregates only.
Usage: python3 analysis/self_evolution_simulation.py
"""
import collections
import concurrent.futures as cf
import sys

import numpy as np

sys.dont_write_bytecode = True
from layered_memory_simulation import load  # noqa: E402

VIEWS, WAYS, LOOKS, MEAN, K = 4, 3, 2, .80, 10
V = VIEWS * WAYS
VIEW = np.repeat(np.arange(VIEWS), WAYS)
logit = lambda p: np.log(p / (1 - p))
expit = lambda x: 1 / (1 + np.exp(-x))
NOBODY, SELF, NOW, SAME, OURS, DOCTOR = ("nobody (no evolution)", "its own final answer", "other views, same exam",
                                         "same view, other exams", "other views + other exams", "doctor (upper bound)")
ALL = "nobody, uses all 12 ways"
WARM = {"old reports, then frozen": None, "old reports, then its own answer": SELF, "old reports, then views + exams": OURS}


def run(grader, sd=.12, stuck=.06, shared=.25, poor=.06, looks=LOOKS, copies=1, shift=0., reps=20, seed=0):
    """copies: repeat the cohort as new children. shift: share of score-card cells whose true quality is
    redrawn half way (new machine or new kind of patient)."""
    exams, n, stay, onset, prev = load()
    exams = [(d, i + a * n, *e) for d, i, *e in exams for a in range(copies)]
    base_n, n = n, n * copies
    rng = np.random.default_rng(seed)
    R = np.arange(reps)
    q = np.clip(MEAN + sd * rng.normal(size=(reps, 4, 2, V, 2)), .5, .98)       # P(correct | view, truth 0/1)
    q2 = np.clip(MEAN + sd * rng.normal(size=q.shape), .5, .98)
    q2 = np.where(rng.random(q.shape[:-1])[..., None] < shift, q2, q)
    every = rng.random((reps, n, 4)) < stuck * shared
    bad = ((rng.random((reps, n, 4, VIEWS)) < stuck * (1 - shared)) | every[..., None])[..., VIEW]
    val = (rng.random((reps, n, 4, VIEWS)) < .5)[..., VIEW]
    val = np.where(every[..., None], val[..., :1], val)
    C = np.zeros((reps, 4, 2, V, 2, 2))                                         # score card: [truth, right?]
    hist = collections.defaultdict(list)                                       # (child, finding) -> [(obs, used)] per exam
    given = {}                                                                 # what each look contributed so far
    out = []

    def rates(f, c):
        r = (MEAN * K + C[:, f, c, :, :, 1]) / (K + C[:, f, c].sum(-1))         # reps x V x truth
        return np.clip(r, .3, .98)

    def llr(r, o):                                                             # log P(o|1)/P(o|0)
        return np.where(o, np.log(r[..., 1] / (1 - r[..., 0])), np.log((1 - r[..., 1]) / r[..., 0]))

    def step(x, f, back=False):
        p = expit(x)
        if back:
            a, b = p * stay[f] + (1 - p) * (1 - stay[f]), p * onset[f] + (1 - p) * (1 - onset[f])
            return np.log(a / b)
        return logit(np.clip(p * stay[f] + (1 - p) * onset[f], 1e-5, 1 - 1e-5))

    first_grader = DOCTOR if grader in WARM else grader
    for e, (_, i, t, c, s, _) in enumerate(exams):
        late = 2 * e >= len(exams)
        g_now = WARM.get(grader, grader) if late else first_grader
        qq = q2 if late else q
        for f in range(4):
            H = hist[i, f]
            r = rates(f, c)
            # pick ways from different views: at random without evolution, else by sampled quality (keeps exploring)
            if grader == NOBODY:
                score = rng.random((reps, V))
            else:
                m = C[:, f, c].sum((-1, -2)) + K
                score = r.sum(-1) - 1 + rng.normal(size=(reps, V)) / np.sqrt(m)
            top = score == score.reshape(reps, VIEWS, WAYS).max(-1)[:, VIEW]    # best way of each view
            used = np.zeros((reps, V), bool)
            np.put_along_axis(used, np.argsort(-(score + 100 * top), 1)[:, :looks], True, 1)
            ok = rng.random((reps, V)) < qq[:, f, c, :, int(s[f])]
            clip = (rng.random((reps, VIEWS)) < poor)[:, VIEW]
            ok &= ~clip
            o = np.where(bad[:, i, f], np.where(rng.random((reps, V)) < .92, val[:, i, f], ~val[:, i, f]), np.where(ok, s[f], ~s[f]))
            H.append((o, used, c, late))
            # answer now, from this child's exams so far
            x = np.full(reps, logit(prev[f]))
            for k, (oo, uu, cc, _) in enumerate(H):
                x = (step(x, f) if k else x) + (llr(rates(f, cc), oo) * uu).sum(1)
            out.append((i, t, (x > 0) != s[f], np.maximum(expit(x), expit(-x))))
            if g_now in (NOBODY, None):
                continue
            # Grade the looks of this child again, now that one more exam is known. Each look is judged by a
            # reference that leaves out whatever shares its mistakes; the reference may itself be wrong, so
            # credit is split between "look right" and "reference wrong" (the usual EM step).
            first = max(0, t - 4) if g_now in (SAME, OURS) else t
            L = [llr(rates(f, cc), oo) * uu for oo, uu, cc, _ in H]                # evidence of every look
            for v in range(V):
                same = VIEW == VIEW[v]
                if g_now in (NOW, OURS):
                    w = [a[:, ~same].sum(1) for a in L]                        # a view never vouches for itself
                elif g_now == SAME:
                    w = [a[:, same].sum(1) for a in L]
                else:
                    w = [a.sum(1) - a[:, v] for a in L]
                F = [np.full(reps, logit(prev[f]))]
                if g_now in (SAME, OURS):
                    for k in range(t):
                        F.append(step(F[-1] + w[k], f))
                B = np.zeros(reps)
                for k in range(t, first - 1, -1):
                    oo, uu, cc, _ = H[k]
                    if g_now == DOCTOR:
                        p = np.full(reps, float(s[f]))
                    elif g_now == SELF:
                        p = (x > 0).astype(float)                              # its own answer counts as the truth
                    elif g_now == NOW:
                        p = expit(logit(prev[f]) + w[k] + L[k][:, v])
                    elif g_now == SAME:
                        p = expit(F[k] + B + L[k][:, v])                       # only other exams of the same view
                    else:
                        p = expit(F[k] + w[k] + B + L[k][:, v])
                    g = np.zeros((reps, 2, 2))
                    g[:, 1, 1], g[:, 1, 0] = np.where(oo[:, v], p, 0), np.where(oo[:, v], 0, p)
                    g[:, 0, 0], g[:, 0, 1] = np.where(oo[:, v], 1 - p, 0), np.where(oo[:, v], 0, 1 - p)
                    g *= uu[:, v][:, None, None]
                    if grader in WARM and late and (i, f, k, v) in given and k < t and H[k][3] == 0:
                        B = step(w[k] + B, f, back=True)
                        continue
                    old = given.get((i, f, k, v), 0)
                    C[:, f, cc, v] += g - old
                    given[i, f, k, v] = g
                    B = step(w[k] + B, f, back=True)
    # how well does the score card know which views are good?
    est, tru = ((MEAN * K + C[..., 1]) / (K + C.sum(-1))).mean(-1), q2.mean(-1)
    corr = np.mean([np.corrcoef(est[a].ravel(), tru[a].ravel())[0, 1] if est[a].std() > 1e-9 and tru[a].std() > 1e-9 else 0 for a in range(reps)])
    return np.stack([a[2] for a in out]), np.stack([a[3] for a in out]), np.array([a[0] % base_n for a in out]), np.array([a[1] for a in out]), corr


STD = (NOBODY, ALL, SELF, NOW, SAME, OURS, DOCTOR)
SCENES = {
    "239 children (cohort A)": ({}, STD),
    "717 children": (dict(copies=3), STD),
    "717 children, ways equally good": (dict(copies=3, sd=0.), (NOBODY, SELF, OURS, DOCTOR)),
    "717 children, no shared mistakes": (dict(copies=3, stuck=0., poor=0.), (NOBODY, SELF, OURS, DOCTOR)),
    "717 children, half of the score card changes half way": (dict(copies=3, shift=.5), (NOBODY, SELF, OURS, DOCTOR, *WARM)),
}


def job(a):
    g, sc = a
    kw = dict(SCENES[sc][0])
    if g == ALL:
        g, kw["looks"] = NOBODY, V
    return run(g, **kw)


def main():
    jobs = [(g, sc) for sc in SCENES for g in SCENES[sc][1]]
    jobs.sort(key=lambda a: -SCENES[a[1]][0].get("copies", 1))
    with cf.ProcessPoolExecutor(4) as ex:
        res = dict(zip(jobs, ex.map(job, jobs)))
    for sc, (_, names) in SCENES.items():
        print(f"\n{sc}\n  {'who grades a look':38s} error by quarter of the exam stream       last quarter: confidence  sure(>.95) but wrong   card vs truth (r)")
        base = res[NOBODY, sc][0]
        part = np.arange(len(base)) * 4 // len(base)
        for g in names:
            e, cf_, k, t, corr = res[g, sc]
            L = part == 3
            print(f"  {g:38s} " + "  ".join(f"{e[part == a].mean():.3f}" for a in range(4)) + f"{'':18s}{cf_[L].mean():.3f}{'':14s}{(e & (cf_ > .95))[L].mean():.3f}{'':18s}{corr:.2f}")
        L = part == 3
        pairs = [(OURS, g) for g in names if g not in (OURS, DOCTOR, *WARM)]
        if OURS in names and list(WARM)[0] in names:
            pairs += [(list(WARM)[2], g) for g in list(WARM)[:2]]
        for me, g in pairs:
            e, _, k, _, _ = res[me, sc]
            d = np.array([(e[L & (k == a)].astype(float) - res[g, sc][0][L & (k == a)]).sum() for a in np.unique(k[L])])
            w = np.array([(L & (k == a)).sum() * e.shape[1] for a in np.unique(k[L])])
            b = np.random.default_rng(1).integers(len(d), size=(3000, len(d)))
            ci = np.percentile(d[b].sum(1) / w[b].sum(1), (2.5, 97.5))
            print(f"    {me} minus {g:34s} last quarter {d.sum() / w.sum():+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")


if __name__ == "__main__":
    main()
