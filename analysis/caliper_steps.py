"""Find the doctor's calipers on an M-mode still and say at which step another reading went wrong.
See docs/research_story_self_evolving.md. Needs pydicom. Prints measurements only, no patient details.

The step label comes from geometry and replay, not from a language model's opinion:
  1 image   the reading used another image than the doctor
  2 moment  same image, but another time point (horizontal offset)
  3 border  same moment, but the upper or lower point is off (vertical offset)
  4 sum     the points are right, the reported number does not follow from them
Usage: python3 analysis/caliper_steps.py [dicom files]   (default: the samples)
"""
import collections
import glob
import json
import os
import sys

import numpy as np
import pydicom

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
MM, MS = 2., 40.                 # tolerances; to be replaced by the doctors' own repeat variation


def shapes():
    """The two caliper marks of this machine: pure white strokes with a black outline, 19 x 19 pixels."""
    plus, cross = np.zeros((19, 19), int), np.zeros((19, 19), int)          # 1 white, -1 black, 0 anything
    for a in (slice(2, 7), slice(12, 17)):
        plus[8:11, a] = plus[a, 8:11] = 1
    for k in list(range(2, 8)) + list(range(11, 17)):
        cross[k, k] = cross[k, 18 - k] = 1
    for m in (plus, cross):
        w = m == 1
        near = np.zeros_like(w)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                near |= np.roll(np.roll(w, dy, 0), dx, 1)
        if m is plus:
            m[near & ~w] = -1
            m[7:12, 7:12] = 0                                                 # the centre stays see-through
    return {"+": plus, "x": cross}


def find(img, box):
    out = collections.defaultdict(list)
    x0, y0, x1, y1 = box
    for name, m in shapes().items():
        white, black = np.argwhere(m == 1), np.argwhere(m == -1)
        for y in range(y0, min(y1, img.shape[0]) - 19):
            row = np.ones(max(0, min(x1, img.shape[1]) - 19 - x0), bool)
            for dy, dx in white:
                row &= img[y + dy, x0 + dx:x0 + dx + len(row)] >= 250
                if not row.any():
                    break
            for dy, dx in black if row.any() else ():
                row &= img[y + dy, x0 + dx:x0 + dx + len(row)] <= 5
            out[name] += [(x0 + int(x) + 9, y + 9) for x in np.flatnonzero(row)]
    return out


def calipers(path):
    d = pydicom.dcmread(path, force=True)
    if int(d.get("NumberOfFrames", 1) or 1) > 1:
        return None
    img = d.pixel_array
    img = img.max(-1) if img.ndim == 3 else img
    res = []
    for r in d.get("SequenceOfUltrasoundRegions", []):
        if r.PhysicalUnitsXDirection != 4 or r.PhysicalUnitsYDirection != 3:  # time (s) by depth (cm): M-mode
            continue
        box = (r.RegionLocationMinX0, r.RegionLocationMinY0, r.RegionLocationMaxX1, r.RegionLocationMaxY1)
        for name, pts in find(img, box).items():
            if len(pts) == 2:
                res.append(dict(mark=name, points=sorted(pts, key=lambda p: p[1]), ms=r.PhysicalDeltaX * 1000, mm=r.PhysicalDeltaY * 10))
    return res


def step(doctor, points, reported, same_image=True, replay=None):
    """points: the agent's (upper, lower) pixels. replay: its value when told the doctor's moment (mm)."""
    (ux, uy), (lx, ly) = doctor["points"]
    (ax, ay), (bx, by) = points
    truth, own = (ly - uy) * doctor["mm"], (by - ay) * doctor["mm"]
    if abs(reported - truth) <= MM:
        return "right"
    if abs(reported - own) > .5:
        return f"4 sum: its points give {own:.1f} mm but it wrote {reported:.1f} mm"
    if not same_image:
        return "1 image: used another image than the doctor"
    late = ((ax + bx) - (ux + lx)) / 2 * doctor["ms"]
    if abs(late) > MS and replay is not None and abs(replay - truth) <= MM:
        return f"2 moment: {late:+.0f} ms from the doctor, right once moved there"
    up, low = (ay - uy) * doctor["mm"], (by - ly) * doctor["mm"]
    return f"3 border: upper point {up:+.1f} mm, lower point {low:+.1f} mm (down is +), total {low - up:+.1f} mm"


def main():
    files = sys.argv[1:] or sorted(f for f in glob.glob(os.path.join(HERE, "../samples/dicom/**/*"), recursive=True) if os.path.isfile(f))
    for i, f in enumerate(files):
        got = calipers(f)
        print(f"file {i + 1}: " + ("moving clip, skipped" if got is None else f"{len(got)} caliper pairs"))
        for c in got or ():
            (ux, uy), (lx, ly) = c["points"]
            print(f"   '{c['mark']}' distance {(ly - uy) * c['mm'] / 10:.2f} cm, time {abs(lx - ux) * c['ms']:.0f} ms, at {c['points']}")
        if got:
            c = max(got, key=lambda c: c["points"][1][1] - c["points"][0][1])
            (ux, uy), (lx, ly) = c["points"]
            px = lambda mm: round(mm / c["mm"])
            t = (ly - uy) * c["mm"]
            print("   made-up readings, to show the labels:")
            for pts, rep, kw in (([(ux, uy), (lx, ly)], t, {}), ([(ux, uy), (lx, ly - px(6))], t - 6, {}),
                                 ([(ux + 60, uy + px(3)), (lx + 60, ly - px(2))], t - 5, dict(replay=t - .5)),
                                 ([(ux, uy), (lx, ly)], t / 10, {})):
                print("     ", step(c, pts, rep, **kw))
    d = json.load(open(os.path.join(HERE, "../data/all_people.json"), encoding="utf-8"))
    print("machines in cohort A:", collections.Counter(str(p["基本信息"].get("检查仪器")).strip().lower().replace(" ", "") for p in d).most_common(8))


if __name__ == "__main__":
    main()
