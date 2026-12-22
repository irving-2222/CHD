"""Evidence for docs/research_story_chd_harness.md: does the defect explain the heart failure?

Unrepaired CHD reports in cohort A are grouped by a rule that reads ONLY the lesion (type and
width / aortic-root diameter), never the left ventricle. LV findings are then compared between
groups, so the comparison is not circular. Prints aggregates only.

Usage: python3 analysis/chd_hf_mismatch.py
"""
import collections
import json
import re
import sys
from math import comb

import numpy as np

sys.dont_write_bytecode = True
from label_evidence import DATA, age_years, exam_date, field  # noqa: E402

SHUNT = r"室间隔缺损|房间隔缺损|小房缺|动脉导管(未闭|结扎|封堵)|房室间隔缺损"
OTHER = r"法洛|主动脉(弓)?(缩窄|离断)|弓离断|降主动脉(缩窄|狭窄)|肺动脉(闭锁|瓣狭窄|狭窄)|冠状动脉(异常)?起源(异常|于肺动脉)"
REPAIRED = r"术后|修补|结扎|封堵|根治|缝合"
STRUCTURAL = r"法洛|肺动脉闭锁|房室间隔缺损|主动脉(弓)?(缩窄|离断)|弓离断|降主动脉(缩窄|狭窄)"
CORONARY = r"冠状动脉(异常)?起源(异常|于肺动脉)"
MYOCARDIAL = r"心内膜[^。;；]{0,14}增厚|心内膜[^。;；]{0,20}回声增强|球形|疏松层|致密化不全|肌小梁增多|心肌回声改变"


def impression(p):
    return " ".join(p.get("超声提示") or [])


def description(p):
    return " ".join(p.get("超声描述") or [])


def widest_mm(txt, anchor):
    """Largest 'mm' value in the sentences that describe the lesion (skips sentences reporting no defect)."""
    out = [0.0]
    for s in re.split(r"[。;；]|(?<=\s)\d+\.\s", txt):
        if re.search(anchor, s) and not re.search(r"未(见|探及|测及)[^,，]{0,6}回声失落|无明显回声失落", s):
            out += [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*mm(?!Hg|HG)", s)]
    return max(out)


def lesion_group(p, cut):
    """'coronary' | 'can load LV' | 'cannot explain' -- from the lesion alone."""
    imp, des, ao = impression(p), description(p), field(p, "主动脉根部内径")
    if re.search(CORONARY, imp):
        return "coronary"
    if re.search(STRUCTURAL, imp) or "大型室间隔缺损" in imp:
        return "can load LV"
    width = 0.0  # only post-tricuspid shunts (VSD, PDA) volume-load the LV; ASD/PFO load the right heart
    if re.search(r"室间隔缺损(?!自然闭合)", imp):
        width = max(width, widest_mm(des, r"室间隔.*回声失落|膜周部"))
    if "动脉导管未闭" in imp:
        width = max(width, widest_mm(des, r"动脉导管"))
    if width and ao is None:
        return "can load LV" if width >= 4 else "cannot explain"
    return "can load LV" if width and width / ao >= cut else "cannot explain"


def fisher(a, b, c, d):
    """Two-sided Fisher exact p for [[a, b], [c, d]]."""
    n, r, k = a + b + c + d, a + b, a + c
    pr = lambda x: comb(r, x) * comb(n - r, k - x) / comb(n, k)
    p0 = pr(a)
    return sum(pr(x) for x in range(max(0, k - (n - r)), min(r, k) + 1) if pr(x) <= p0 * (1 + 1e-9))


def permutation_p(x, y, n=20000, seed=0):
    rng, z, obs = np.random.default_rng(seed), np.r_[x, y], abs(np.median(x) - np.median(y))
    hits = 0
    for _ in range(n):
        rng.shuffle(z)
        hits += abs(np.median(z[:len(x)]) - np.median(z[len(x):])) >= obs
    return (hits + 1) / (n + 1)


def main():
    d = json.load(open(DATA, encoding="utf-8"))
    who = lambda p: (p["基本信息"].get("姓名"), p["基本信息"].get("性别"))
    ef = lambda p: (lambda e: e if e and e <= 100 else None)(field(p, "射血"))
    dys = sum(bool(re.search(r"心功能(不全|减低|衰竭)", impression(p))) for p in d)
    efs = np.array([ef(p) for p in d if ef(p)])
    print(f"[selection] impression says 心功能不全/减低/衰竭: {dys}/{len(d)}; EF >= 58: {(efs >= 58).sum()}/{len(efs)}")

    chd = [p for p in d if re.search(SHUNT + "|" + OTHER, impression(p)) and ef(p)]
    native = [p for p in chd if not re.search(REPAIRED, impression(p))]
    post = [p for p in chd if re.search(REPAIRED, impression(p))]
    print(f"[CHD in cohort A] {len(chd)} reports / {len({who(p) for p in chd})} children; "
          f"unrepaired {len(native)}/{len({who(p) for p in native})}, post-repair {len(post)}/{len({who(p) for p in post})}")

    first = {}
    for p in sorted(native, key=lambda p: str(exam_date(p["基本信息"].get("申请日期")))):
        first.setdefault(who(p), p)
    kids = list(first.values())
    print(f"\n[unrepaired, first exam per child, n={len(kids)}] grouped by lesion only")
    for cut in (0.20, 0.25, 0.33, 0.40):
        g = collections.defaultdict(list)
        for p in kids:
            g[lesion_group(p, cut)].append(p)
        myo = {k: sum(bool(re.search(MYOCARDIAL, description(p) + impression(p))) for p in v) for k, v in g.items()}
        a, b = g["cannot explain"], g["can load LV"]
        print(f"  shunt/aorta cut {cut:.2f}: " + "; ".join(
            f"{k} n={len(v)} EF {np.median([ef(p) for p in v]):.0f} myocardial signs {myo[k]}/{len(v)}" for k, v in sorted(g.items()))
            + f" | Fisher p={fisher(myo['cannot explain'], len(a) - myo['cannot explain'], myo['can load LV'], len(b) - myo['can load LV']):.4f}"
            + f", EF permutation p={permutation_p([ef(p) for p in a], [ef(p) for p in b]):.2f}")

    pf = {}
    for p in sorted(post, key=lambda p: str(exam_date(p["基本信息"].get("申请日期")))):
        pf.setdefault(who(p), p)
    def residual_mm(p):
        """Widest residual shunt in mm; 0 if none. Skips '未探及...分流' (no shunt found)."""
        w = [0.0]
        for part in re.split(r"[。;；]", description(p)):
            if re.search(r"(?<!未)探及[^。;；]{0,20}分流", part):
                w += [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*mm(?!Hg|HG)", part)] or [0.1]
        return max(w)

    val = lambda p: bool(re.search(r"(二尖瓣|主动脉瓣)反流\((中|重)", impression(p)))
    w = [residual_mm(p) for p in pf.values()]
    print(f"\n[post-repair, first exam per child, n={len(pf)}] any residual/remaining shunt {sum(x > 0 for x in w)}, "
          f"widest {max(w):.1f} mm; moderate+ left-valve regurgitation {sum(map(val, pf.values()))}; "
          f"shunt < 3 mm and no such regurgitation {sum(x < 3 and not val(p) for x, p in zip(w, pf.values()))} "
          "(time since surgery is not in the data)")

    # must-check evidence: coronary origin in infants/toddlers with a dilated, failing LV
    y = {}
    for p in sorted(d, key=lambda p: str(exam_date(p["基本信息"].get("申请日期")))):
        if ef(p) and ef(p) < 45 and age_years(p["基本信息"].get("年龄")) < 3 and re.search(r"左室[^,，。;；]{0,6}增大|左心增大|全心增大", impression(p)):
            y.setdefault(who(p), []).append(description(p) + impression(p))
    silent = sum("冠" not in " ".join(t) for t in y.values())
    print(f"\n[coronary arteries] children <3 y with EF<45 and enlarged LV: n={len(y)}; "
          f"no mention of the coronaries in any of their cohort-A reports: {silent}")


if __name__ == "__main__":
    main()
