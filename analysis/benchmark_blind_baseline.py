"""Evidence for docs/research_story_benchmark.md: how far can an echo report be written without looking?

(1) share of description sentences that are stock phrases; (2) accuracy of always answering "absent";
(3) how often the reporting doctor says a structure could not be assessed. One exam per child
(earliest in cohort A). Rules are regular expressions, not doctor-verified. Prints aggregates only.

Usage: python3 analysis/benchmark_blind_baseline.py
"""
import collections
import json
import re
import sys

import numpy as np

sys.dont_write_bytecode = True
from label_evidence import DATA, exam_date  # noqa: E402

ABNORMAL = {  # finding -> pattern in the impression; repaired defects are removed first
    "coarctation / interrupted arch": r"主动脉(弓)?(缩窄|离断)|弓离断|降主动脉(缩窄|狭窄)",
    "ventricular septal defect": r"室间隔缺损(?!自然闭合)",
    "patent ductus": r"动脉导管未闭",
    "atrial septal defect / PFO": r"房间隔缺损|小房缺|卵圆孔未闭",
    "anomalous coronary origin": r"冠状动脉(异常)?起源|冠状动脉起源异常",
    "pericardial effusion": r"心包(腔)?积液(?!消失)",
    "pulmonary hypertension": r"肺动脉高压",
    "enlarged left ventricle": r"左室[^,，。;；]{0,6}增大|左心增大|全心增大|左房、左室",
}
LIMITED = r"显示(欠佳|不清|不佳|欠清)|探查不清|透声(条件)?(差|受限|极差|欠佳)|显示不满意"
NEGATIVE = r"未见|未探及|未测及|无明显|正常|活动可|无特殊|无缩窄"


def norm(s):
    return re.sub(r"\s+", "", re.sub(r"\d+(\.\d+)?", "#", re.sub(r"^\s*\d+[.、]\s*", "", s)))


def main():
    d = json.load(open(DATA, encoding="utf-8"))
    kids = collections.defaultdict(list)
    for p in d:
        kids[(p["基本信息"].get("姓名"), p["基本信息"].get("性别"))].append(p)
    first = [min(v, key=lambda p: str(exam_date(p["基本信息"].get("申请日期")))) for v in kids.values()]
    des = [" ".join(p.get("超声描述") or []) for p in first]
    imp = [" ".join(p.get("超声提示") or []) for p in first]
    n = len(first)

    sents = [[norm(x) for x in re.split(r"[。;；]", t) if len(norm(x)) > 5] for t in des]
    count = collections.Counter(x for s in sents for x in set(s))
    allx = [x for s in sents for x in s]
    print(f"children {n}, sentences {len(allx)}")
    print(f"negative/normal sentences: {np.mean([bool(re.search(NEGATIVE, x)) for x in allx]):.2f}; "
          f"identical (numbers masked) in >=5 children: {np.mean([count[x] >= 5 for x in allx]):.2f}")

    print("always answering 'absent', accuracy per finding:")
    acc = []
    for k, rx in ABNORMAL.items():
        clean = [re.sub(r"(室间隔缺损|房间隔缺损|动脉导管未闭|卵圆孔未闭)[^0-9]{0,8}(修补|缝合|结扎|封堵)[^0-9]*", "", t) for t in imp]
        pos = sum(bool(re.search(rx, t)) for t in clean)
        acc.append(1 - pos / n)
        print(f"  {k:32s} present {pos:3d}/{n}  blind accuracy {acc[-1]:.2f}  blind sensitivity 0.00")
    print(f"  mean over findings {np.mean(acc):.2f}")

    lim = [bool(re.search(LIMITED, a + b)) for a, b in zip(des, imp)]
    allim = [bool(re.search(LIMITED, " ".join((p.get("超声描述") or []) + (p.get("超声提示") or [])))) for p in d]
    print(f"doctor states something could not be assessed or image quality was limited: {sum(lim)}/{n} children, {sum(allim)}/{len(d)} reports")
    struct = collections.Counter()
    for p in d:
        for s in re.split(r"[。;；]", " ".join(p.get("超声描述") or [])):
            if re.search(r"显示(欠佳|不清|不佳|欠清)|探查不清", s):
                for k, rx in {"coronary": "冠", "arch / descending aorta": "弓|降主动脉|远端", "pulmonary artery": "肺动脉", "septum": "间隔"}.items():
                    struct[k] += bool(re.search(rx, s))
    print("  structure named in 'not clearly shown' sentences (all reports):", dict(struct))
    views = collections.Counter(len(p.get("常规检查") or []) for p in d)
    print("ticked-view list length:", dict(sorted(views.items())))


if __name__ == "__main__":
    main()
