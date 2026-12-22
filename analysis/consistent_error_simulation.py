"""Is the child really like this, or does the reader always see this child wrongly?
See docs/research_story_three_contributions.md.

Real: cohort A finding sequences and exam order. Simulated: a reader with occasional random errors plus
stuck views, i.e. for some child x finding x view it gives the same answer at every visit whatever the truth.
`shared` = share of stuck cases in which all views of the child are stuck the same way.
Budget is equal for all memories: LOOKS looks per item, FLAG of the items sent to the doctor, who is always right.
With signed=True the doctor signs every report, so after each visit every item of the draft is corrected.
This tests the design logic, NOT a real LLM. Prints aggregates only.
Usage: python3 analysis/consistent_error_simulation.py
"""
import concurrent.futures as cf
import itertools
import sys

import numpy as np

sys.dont_write_bytecode = True
from layered_memory_simulation import load  # noqa: E402

V, NOISE, LOOKS, FLAG = 3, .08, 1.4, .10
# hidden state: finding present or not, and for each view fine / stuck on 0 / stuck on 1
S = np.array(list(itertools.product((0, 1), *[(0, 1, 2)] * V)))
POLICIES = ("no memory", "belief, same view", "belief, look again on conflict", "belief, change view each visit",
            "belief, correction locked", "child state + reader habit")
OURS = POLICIES[-1]


def run(policy, stuck=.12, shared=.25, noise=NOISE, drift=0., assume=None, signed=False, reps=60, seed=0):
    exams, n, stay, onset, prev = load()
    rng = np.random.default_rng(seed)
    R = np.arange(reps)
    # truth of the reader: a view is stuck with probability `stuck`, sometimes all of them together
    together = rng.random((reps, n, 4)) < stuck * shared
    one = rng.random((reps, n, 4, V)) < stuck * (1 - shared)
    bad = one | together[..., None]
    value = rng.random((reps, n, 4, V)) < .5
    value = np.where(together[..., None], value[..., :1], value)
    joint = policy == OURS
    # prior over the stuck pattern, matching the generator (assumed known; see the misspecified run)
    q = assume or stuck
    a = q * (1 - shared)
    pat = np.prod(np.where(S[:, 1:] == 0, 1 - a, a / 2), 1) * (1 - q * shared)
    pat += q * shared * .5 * ((S[:, 1:] == 1).all(1) + 0. + (S[:, 1:] == 2).all(1))
    eff = noise + stuck / 2                                    # error rate seen by a memory that ignores its source
    like = np.empty((V, 2, len(S)))                            # P(answer | hidden state) for every view
    for v in range(V):
        p1 = np.select([S[:, 1 + v] == 0, S[:, 1 + v] == 1], [np.where(S[:, 0] == 1, 1 - noise, noise), noise], 1 - noise)
        like[v, 1], like[v, 0] = p1, 1 - p1
    B = np.zeros((reps, n, 4, len(S)))
    P = np.zeros((reps, n, 4))
    locked = np.zeros((reps, n, 4), bool)
    rows, hist = [], {}
    for _, i, t, _, s, last in exams:
        if t and drift:                                        # the reader's habit on this child is redrawn
            new = rng.random((reps, 4)) < drift
            tg = rng.random((reps, 4)) < stuck * shared
            nb = (rng.random((reps, 4, V)) < stuck * (1 - shared)) | tg[..., None]
            nv = rng.random((reps, 4, V)) < .5
            nv = np.where(tg[..., None], nv[..., :1], nv)
            bad[:, i] = np.where(new[..., None], nb, bad[:, i])
            value[:, i] = np.where(new[..., None], nv, value[:, i])
        for f in range(4):
            lock = locked[:, i, f] if policy == "belief, correction locked" else np.zeros(reps, bool)
            tr = lambda p: np.where(lock, .98 * p + .02 * (1 - p), p * stay[f] + (1 - p) * onset[f])
            def see(v):
                fair = np.where(rng.random(reps) < noise, ~s[f], s[f])
                fixed = np.where(rng.random(reps) < noise, ~value[R, i, f, v], value[R, i, f, v])
                return np.where(bad[R, i, f, v], fixed, fair).astype(int)
            fresh = t == 0 or policy == "no memory"
            if joint:
                b = np.where(S[:, 0], prev[f], 1 - prev[f]) * pat * np.ones((reps, 1)) if t == 0 else B[:, i, f]
                if t:                                          # the child may change, the reader's habit does not
                    h = len(S) // 2
                    hi = b[:, h:] * stay[f] + b[:, :h] * onset[f]
                    b = np.concatenate([b[:, :h] + b[:, h:] - hi, hi], 1)
                present = lambda b: b[:, len(S) // 2:].sum(1)
                def gain(b):                                   # expected drop in the error rate for one more look
                    now = np.minimum(present(b), 1 - present(b))
                    g = []
                    for v in range(V):
                        after = 0
                        for o in (0, 1):
                            w = b * like[v, o]
                            q = w[:, len(S) // 2:].sum(1)
                            after = after + np.minimum(q, w.sum(1) - q)
                        g.append(now - after)
                    return np.stack(g, 1)
                def update(b, v, o, m):
                    w = b * like[v, o]
                    return np.where(m[:, None], w / w.sum(1, keepdims=True), b)
                v = np.argmax(gain(b) + 1e-9 * rng.random((reps, V)), 1)
                b = update(b, v, see(v), np.ones(reps, bool))
                g = gain(b)
                g[R, v] = -1
                need, v2 = g.max(1), g.argmax(1)
                p, state = present(b), b
            else:
                p = np.full(reps, prev[f]) if fresh else tr(P[:, i, f])
                up = lambda p, o: np.where(o, p * (1 - eff), p * eff) / (np.where(o, p * (1 - eff), p * eff) + np.where(o, (1 - p) * eff, (1 - p) * (1 - eff)))
                v = np.full(reps, t % V if policy == "belief, change view each visit" else 0)
                o = see(v)
                before = p
                p = up(p, o)
                v2 = (v + 1) % V
                # conflict first, then the least certain ones, until the same number of looks is used
                need = -np.abs(p - .5) + (1. if policy == "belief, look again on conflict" else 0.) * ((before > .5) != (o == 1))
                if policy == "no memory":
                    need = rng.random(reps)
            need = need + 1e-6 * rng.random(reps)              # ties would break the equal budget
            o2 = see(v2)
            # the look threshold is a quantile learned from earlier items of the same policy
            past = hist.setdefault(t > 0, [[], []])
            cut = np.quantile(np.concatenate(past[0][-60:]), 1 - (LOOKS - 1)) if past[0] else np.quantile(need, 1 - (LOOKS - 1))
            past[0].append(need)
            again = need > cut
            if joint:
                b = update(state, v2, o2, again)
                p = present(b)
            else:
                p = np.where(again, up(p, o2), p)
            y = p > .5
            conf = np.maximum(p, 1 - p) + 1e-6 * rng.random(reps)
            fcut = np.quantile(np.concatenate(past[1][-60:]), FLAG) if past[1] else np.quantile(conf, FLAG)
            past[1].append(conf)
            flag = conf < fcut
            always = bad[:, i, f, 0] & (value[:, i, f, 0] != s[f])   # the usual view misreads this child
            fix = np.ones(reps, bool) if signed else flag
            locked[:, i, f] |= fix & (y != s[f])
            rows.append((i, t, y != s[f], flag, conf, 1 + again, always, last is not None and last[f] != s[f], fix))
            # the doctor's correction is stored: it settles the child's state and exposes a stuck view
            if joint:
                b = np.where(fix[:, None], b * (S[:, 0] == s[f]) + 1e-12, b)
                B[:, i, f] = b / b.sum(1, keepdims=True)
            else:
                P[:, i, f] = np.where(fix, np.where(s[f], .98, .02), p)
    return rows


def summary(policy, kw):
    rows = run(policy, **kw)
    kid = np.array([r[0] for r in rows]); t = np.array([r[1] for r in rows])
    err, flag, conf, looks, always, changed, fix = (np.stack([np.broadcast_to(r[k], rows[0][2].shape) for r in rows]) for k in range(2, 9))
    silent = err & ~flag
    fu = t > 0
    by = lambda x, m=fu: {k: x[(kid == k) & m].mean() for k in np.unique(kid[m])}
    ch = changed.astype(bool)
    out = {
        "silent": by(silent), "error": err[fu].mean(), "draft": by(err), "looks": looks[fu].mean(), "flag": flag[fu].mean(),
        "false change": silent[fu][~ch[fu]].mean(), "missed change": silent[fu][ch[fu]].mean(),
        "sure but wrong": (err & (conf > .95))[fu].mean(),
        "visits": [(conf[m].mean(), 1 - err[m].mean()) for m in (t == 0, t == 1, (t >= 2) & (t <= 3), t >= 4)],
    }
    # what happens at the next visit when the doctor has just corrected this item
    at, back, late = {}, {}, {}
    for r, (k, tt) in enumerate(zip(kid, t)):
        q = at.get((k, r % 4, tt - 1))
        if q is not None:
            fixed = err[q].astype(bool) & fix[q].astype(bool)
            d = (late if ch[r].any() else back).setdefault(k, [0, 0])
            d[0] += (fixed & err[r]).sum()
            d[1] += fixed.sum()
        at[k, r % 4, tt] = r
    rate = lambda d: sum(v[0] for v in d.values()) / max(sum(v[1] for v in d.values()), 1)
    out["error returns"], out["misses change after fix"], out["back"] = rate(back), rate(late), back
    al = always.astype(bool)
    out["habit"] = [err[m][al[m]].mean() if al[m].any() else np.nan for m in (t == 0, t == 1, (t >= 2) & (t <= 3), t >= 4)]
    return out


SCENES = {
    "main: 12% of child/finding/view stuck, a quarter of them in all views": {},
    "doctor signs every report": dict(signed=True),
    "doctor signs every report, stuck views always shared": dict(signed=True, shared=.999),
    "doctor signs every report, only random errors": dict(signed=True, stuck=1e-6, noise=.14),
    "doctor signs every report, habit redrawn at 30% of visits": dict(signed=True, drift=.3),
    "no stuck views, only random errors": dict(stuck=1e-6, noise=.14),
    "stuck views never shared": dict(shared=0.),
    "stuck views always shared (another view cannot help)": dict(shared=.999),
    "habit redrawn at 30% of visits": dict(drift=.3),
    "habit redrawn at every visit (errors do not persist)": dict(drift=1.),
    "memory assumes 4% stuck, truth 12%": dict(assume=.04),
    "memory assumes 30% stuck, truth 12%": dict(assume=.30),
}
COLS = ("error", "false change", "missed change", "error returns", "misses change after fix", "sure but wrong", "looks", "flag")


def main():
    jobs = [(p, sc) for sc in SCENES for p in POLICIES]
    with cf.ProcessPoolExecutor(4) as ex:
        res = dict(zip(jobs, ex.map(summary, [p for p, _ in jobs], [SCENES[s] for _, s in jobs])))
    for sc in SCENES:
        print(f"\n{sc}\n  {'memory':36s}{'silent error':>14s}" + "".join(f"{c:>25s}" for c in COLS))
        for p in POLICIES:
            r = res[p, sc]
            print(f"  {p:36s}{np.mean(list(r['silent'].values())):14.3f}" + "".join(f"{r[c]:25.3f}" for c in COLS))
        key = "draft" if SCENES[sc].get("signed") else "silent"
        for p in POLICIES[1:-1]:
            d = np.array([res[OURS, sc][key][k] - x for k, x in res[p, sc][key].items()])
            rng, a, b = np.random.default_rng(1), res[OURS, sc]["back"], res[p, sc]["back"]
            ci = np.percentile(rng.choice(d, (3000, len(d))).mean(1), (2.5, 97.5))
            ids = sorted(set(a) | set(b))
            m = np.array([[*a.get(k, (0, 0)), *b.get(k, (0, 0))] for k in ids], float)[rng.integers(len(ids), size=(3000, len(ids)))].sum(1)
            r = np.percentile(m[:, 0] / m[:, 1] - m[:, 2] / m[:, 3], (2.5, 97.5))
            print(f"    ours minus {p:32s} {key} error {d.mean():+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]   error returns {res[OURS, sc]['error returns'] - res[p, sc]['error returns']:+.3f} [{r[0]:+.3f}, {r[1]:+.3f}]")
        print("  confidence/accuracy at visit 1, 2, 3-4, 5+  |  error rate when the usual view misreads this child")
        for p in POLICIES[1:]:
            print(f"  {p:36s}" + "   ".join(f"{c:.3f}/{a:.3f}" for c, a in res[p, sc]["visits"]) + "  |  " + "  ".join(f"{x:.2f}" for x in res[p, sc]["habit"]))


if __name__ == "__main__":
    main()
