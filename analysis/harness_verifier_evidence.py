"""Evidence for docs/research_story_harness.md: which measurement faults can a harness detect?

1. How often human-written reports break deterministic relations between measurements.
2. Fault injection on clean reports: transcription-type faults vs acquisition faults that a
   tool pipeline propagates consistently (misplaced cursor, wrong end-systolic frame).
3. Whether a longitudinal check (same child, previous exam <= 8 days) recovers the latter.

Prints aggregates only. Usage: python3 analysis/harness_verifier_evidence.py
"""
import collections
import json
import re

import numpy as np

from label_evidence import DATA, age_years, exam_date, field, teichholz_ml as T, text

rng = np.random.default_rng(0)
HR_RANGE = [(0, 1, 90, 190), (1, 5, 70, 170), (5, 12, 60, 140), (12, 99, 45, 130)]  # plausible bpm by age (years)


def record(p):
    g = lambda k: field(p, k)
    r = dict(dd=g("左室舒张末期内径"), ds=g("左室收缩末期内径"), edv=g("舒张末期容量"), esv=g("收缩末期容量"),
             sv=g("每博量"), ef=g("射血"), fs=g("缩短[率串]"), co=g("心输出量"), age=age_years(p["基本信息"].get("年龄")))
    m = re.search(r"LVEF\s*[=＝:：约]?\s*(\d+(\.\d+)?)", text(p))
    r["ef_text"] = float(m.group(1)) if m else r["ef"]
    return r


def violations(r):
    """Deterministic (algebraic / physiological) constraints; None if not checkable."""
    if any(r[k] is None for k in ("dd", "ds", "edv", "esv", "sv", "ef", "fs", "co")) or not r["sv"]:
        return None
    if r["ds"] >= r["dd"] or not (5 <= r["ef"] <= 90 and 8 <= r["dd"] <= 90):
        return {"range": True}
    hr = r["co"] * 1000 / r["sv"]
    lo, hi = next((l, h) for a0, a1, l, h in HR_RANGE if a0 <= r["age"] < a1)
    return {
        "range": False,
        "EF~Teichholz(diameters)": abs((T(r["dd"]) - T(r["ds"])) / T(r["dd"]) * 100 - r["ef"]) > 5,
        "FS~diameters": abs((r["dd"] - r["ds"]) / r["dd"] * 100 - r["fs"]) > 3,
        "EDV~Teichholz(LVIDd)": abs(T(r["dd"]) - r["edv"]) > max(6, 0.08 * r["edv"]),
        "SV=EDV-ESV": abs(r["edv"] - r["esv"] - r["sv"]) > 3,
        "LVEF text=table": abs(r["ef_text"] - r["ef"]) > 1,
        "HR=CO/SV in age range": not (lo <= hr <= hi),
    }


def flagged(r):
    v = violations(r)
    return True if v is None else any(v.values())


def pipeline(r):
    """What an automated tool chain outputs: every derived value recomputed from the diameters."""
    r = dict(r)
    r["edv"], r["esv"] = round(T(r["dd"])), round(T(r["ds"]))
    r["sv"] = r["edv"] - r["esv"]
    r["ef"] = r["ef_text"] = round(r["sv"] / r["edv"] * 100, 1)
    r["fs"] = round((r["dd"] - r["ds"]) / r["dd"] * 100, 1)
    r["co"] = round(r["sv"] * r["_hr"] / 1000, 2)
    return r


def shift_one_decimal(r):
    k = rng.choice(["dd", "ds", "edv", "sv", "co"])
    return {**r, k: r[k] * 10}


FAULTS = {
    "transcription: one field x10": shift_one_decimal,
    "transcription: LVIDd/LVIDs swapped": lambda r: {**r, "dd": r["ds"], "ds": r["dd"]},
    "transcription: EF (table and text) off by 8": lambda r: {**r, "ef": r["ef"] + 8, "ef_text": r["ef"] + 8},
    "provenance: table EF overwritten, text not": lambda r: {**r, "ef": r["ef"] + 8},
    "acquisition: cursor misplaced, both diameters +3 mm": lambda r: pipeline({**r, "dd": r["dd"] + 3, "ds": r["ds"] + 3}),
    "acquisition: wrong end-systolic frame, LVIDs +2 mm": lambda r: pipeline({**r, "ds": r["ds"] + 2}),
}


def main():
    d = json.load(open(DATA, encoding="utf-8"))
    recs = [record(p) for p in d]
    checkable = [(r, violations(r)) for r in recs if violations(r) is not None]
    bad = sum(any(v.values()) for _, v in checkable)
    print(f"[human reports] checkable {len(checkable)}; violating >=1 deterministic constraint: {bad} ({bad / len(checkable):.0%})")
    names = sorted({k for _, v in checkable for k in v})
    print("  per constraint:", {k: sum(v.get(k, False) for _, v in checkable) for k in names})

    clean = [dict(r, _hr=r["co"] * 1000 / r["sv"]) for r, v in checkable if not any(v.values())]
    print(f"\n[fault injection] {len(clean)} clean reports; detected by deterministic constraints:")
    for name, f in FAULTS.items():
        print(f"  {name:55s} {np.mean([flagged(f(r)) for r in clean]):.2f}")

    # longitudinal check against the same child's previous exam (<= 8 days)
    groups = collections.defaultdict(list)
    for p in d:
        b = p["基本信息"]
        if exam_date(b.get("申请日期")):
            groups[(b.get("姓名"), b.get("性别"))].append(p)
    pairs = []
    for v in groups.values():
        v.sort(key=lambda p: exam_date(p["基本信息"]["申请日期"]))
        for a, b in zip(v, v[1:]):
            if (exam_date(b["基本信息"]["申请日期"]) - exam_date(a["基本信息"]["申请日期"])).days <= 8:
                ra, rb = record(a), record(b)
                if violations(ra) is not None and violations(rb) is not None and not flagged(rb):
                    pairs.append((ra, dict(rb, _hr=rb["co"] * 1000 / rb["sv"])))
    delta = lambda ra, rb: np.array([abs(rb["dd"] - ra["dd"]), abs(rb["ds"] - ra["ds"]), abs(rb["ef"] - ra["ef"])])
    clean_delta = np.array([delta(a, b) for a, b in pairs])
    thr = np.percentile(clean_delta, 95, axis=0)
    print(f"\n[longitudinal check] {len(pairs)} clean pairs <= 8 d; 95th pct |dLVIDd|, |dLVIDs|, |dEF| = {thr.round(1)}; "
          f"false-alarm rate on clean pairs = {(clean_delta > thr).any(1).mean():.2f} (detection at this level = chance)")
    for name in [k for k in FAULTS if k.startswith("acquisition")]:
        hit = np.array([(delta(a, FAULTS[name](b)) > thr).any() for a, b in pairs])
        small = np.array([b["dd"] < 40 for _, b in pairs])
        print(f"  {name:55s} {hit.mean():.2f} (LVIDd<40 mm: {hit[small].mean():.2f}; >=40 mm: {hit[~small].mean():.2f})")


if __name__ == "__main__":
    main()
