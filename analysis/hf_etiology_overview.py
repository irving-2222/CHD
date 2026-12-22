"""What causes the reported ventricular dysfunction in cohort A? Counts children by clinical diagnosis.

Uses only the 临床诊断 field (written by the referring clinician), not the echo report, so the
cause label is separate from the echo findings. The field is cut off after about 16 characters in
the export, so counts are lower bounds. Categories overlap. Prints aggregates only.

Usage: python3 analysis/hf_etiology_overview.py
"""
import collections
import json
import re
import sys

import numpy as np

sys.dont_write_bytecode = True
from label_evidence import DATA, age_years, exam_date, field  # noqa: E402

CAUSES = {
    "congenital heart disease": r"室间隔缺损|房间隔缺损|动脉导管未闭|房室间隔|法洛|主动脉(弓)?(缩窄|离断|狭窄)|弓离断|肺动脉(闭锁|瓣?狭窄)|冠状动脉(异常)?起源|冠状动脉起源异常|左冠状动脉.{0,6}肺动脉|先天性心脏病|先心病|大动脉转位|单心室|右室双出口|肺静脉异位|主动脉瓣上狭窄|先天性二尖瓣",
    "muscular dystrophy": r"肌营养不良",
    "tachycardia-related": r"心动过速",
    "myocarditis": r"心肌炎",
    "cardiomyopathy (any)": r"心肌病|致密化不全|心内膜弹力",
    "kidney disease": r"肾脏病|肾功能|尿毒症|肾病|肾炎|肾衰|CKD|血透|狼疮性肾",
    "tumour / chemotherapy": r"肿瘤|化学治疗|化疗|白血病|淋巴瘤|母细胞瘤|肉瘤",
    "Kawasaki / coronary": r"川崎|黏膜皮肤淋巴结|冠状动脉(动脉)?瘤|心肌梗死|冠状动脉搭桥",
    "arteritis / hypertension": r"大动脉炎|高血压",
}


def main():
    d = json.load(open(DATA, encoding="utf-8"))
    kids = collections.defaultdict(list)
    for p in d:
        kids[(p["基本信息"].get("姓名"), p["基本信息"].get("性别"))].append(p)
    first, dx = {}, {}
    for k, ps in kids.items():
        ps.sort(key=lambda p: str(exam_date(p["基本信息"].get("申请日期"))))
        first[k] = next((p for p in ps if field(p, "射血") and field(p, "射血") <= 100), None)
        dx[k] = " | ".join(str(p["基本信息"].get("临床诊断") or "") for p in ps)
    member = {c: [k for k in kids if re.search(r, dx[k])] for c, r in CAUSES.items()}
    known = set().union(*member.values())
    member["no cause in these categories"] = [k for k in kids if k not in known]
    print(f"children {len(kids)}; categories overlap; EF at first exam")
    for c, ks in sorted(member.items(), key=lambda kv: -len(kv[1])):
        e = np.array([field(first[k], "射血") for k in ks if first[k]])
        a = np.array([age_years(first[k]["基本信息"].get("年龄")) for k in ks if first[k]], float)
        q = np.percentile(e, [25, 50, 75])
        print(f"  {c:30s} n={len(ks):3d}  age median {np.nanmedian(a):4.1f}  EF median {q[1]:.0f} [{q[0]:.0f}, {q[2]:.0f}]")
    print("children in >=2 categories:", sum(sum(k in v for v in member.values()) >= 2 for k in kids))
    rest = member["no cause in these categories"]
    generic = [k for k in rest if re.search(r"心功能不全|心力衰竭|心脏扩大|心室扩大|心脏增大|心源性休克|心衰", dx[k])]
    print(f"of the {len(rest)} without a category: {len(generic)} carry a heart-failure/enlarged-heart label but no listed cause")
    return dx, member


if __name__ == "__main__":
    main()
