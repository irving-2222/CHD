"""Do the cohort A reports state heart failure? Counts wording by field, and checks what 超声号 encodes.

超声号 looks like TTE<number><letters>: the number identifies the child, the letters count visits.
Prints aggregates only. Usage: python3 analysis/hf_label_wording.py
"""
import collections
import json
import re
import sys

sys.dont_write_bytecode = True
from label_evidence import DATA, exam_date  # noqa: E402


def main():
    d = json.load(open(DATA, encoding="utf-8"))
    info = lambda p, k: str(p["基本信息"].get(k) or "")
    who = lambda p: (info(p, "姓名"), info(p, "性别"))
    fields = {"超声提示 (echo impression)": lambda p: " ".join(p.get("超声提示") or []),
              "临床诊断 (clinical diagnosis, truncated)": lambda p: info(p, "临床诊断")}
    for name, get in fields.items():
        print(name)
        for rx in ("心力衰竭|心衰", "心功能衰竭", "心功能不全", "NYHA", "心源性休克", "心力衰竭|心衰|心功能不全|NYHA|心源性休克"):
            hit = [p for p in d if re.search(rx, get(p))]
            print(f"  {rx}: {len(hit)} reports / {len({who(p) for p in hit})} children")

    visits = collections.defaultdict(list)
    for p in d:
        m = re.fullmatch(r"\s*[A-Z]*\s*(\d+)\s*([A-Z]*)\s*", info(p, "超声号").upper())
        day = exam_date(info(p, "申请日期"))
        if m and day:
            order = 0
            for c in m[2]:
                order = order * 26 + ord(c) - 64
            visits[m[1]].append((day, order))
    pairs = [(a, b) for v in visits.values() for a, b in zip(sorted(v), sorted(v)[1:]) if a[0] < b[0]]
    print(f"超声号: {len(visits)} numbers; suffix increases with date in {sum(b[1] > a[1] for a, b in pairs)}/{len(pairs)} consecutive visits")
    print(f"  children whose first cohort-A exam is already suffix B or later (earlier exams exist): "
          f"{sum(min(v)[1] > 1 for v in visits.values())}/{len(visits)}")
    print(f"  exams implied by each child's last suffix: about {sum(max(v)[1] for v in visits.values())}; in cohort A: {sum(map(len, visits.values()))}")


if __name__ == "__main__":
    main()
