"""Shared helpers for reading data/all_people.json (cohort A, 599 structured reports)."""
import collections
import datetime
import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "all_people.json"
SECTIONS = ["一、普通心脏M型超声检查", "二、普通二维超声心动图和彩色多普勒超声检查", "三、左心功能及血液动力学测定"]


def num(x):
    m = re.search(r"\d+(\.\d+)?", str(x)) if x is not None else None
    return float(m.group()) if m else None


def field(p, pattern):
    """First numeric value whose (noisy) key matches pattern; tolerates key typos/unit variants."""
    for sec in SECTIONS:
        for k, v in (p.get(sec) or {}).items():
            if re.search(pattern, k):
                x = num(v)
                if x is not None:
                    return x
    return None


def exam_date(s):
    m = re.findall(r"\d+", s or "")
    try:
        return datetime.date(int(m[0]), int(m[1]), int(m[2]))
    except (IndexError, ValueError):
        return None


def reports():
    return json.load(open(DATA, encoding="utf-8"))


def child(p):
    return p["基本信息"].get("姓名"), p["基本信息"].get("性别")


def children():
    """(name, sex) -> {exam date: first report of that day}."""
    kids = collections.defaultdict(dict)
    for p in reports():
        day = exam_date(p["基本信息"].get("申请日期"))
        if day:
            kids[child(p)].setdefault(day, p)
    return kids
