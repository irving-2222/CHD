"""Feasibility check for 'retrieve the prior measurement act, reconstruct it now'.

1. Recover the sonographer's M-mode cursor line from the 2D thumbnail of an M-mode
   DICOM (overlay graphics are drawn with one fixed grey value; RANSAC line fit).
2. Reconstruct a virtual (anatomical) M-mode along an arbitrary line of a 2D cine.

Usage: python3 analysis/virtual_mmode_feasibility.py <mmode.dcm> <cine.dcm> <out.png>
Needs: pydicom, pylibjpeg, pylibjpeg-libjpeg, numpy, pillow.
The output figure contains image pixels only (no header fields), but it is still
patient imaging: keep it out of public repositories.
"""
import sys

import numpy as np
import pydicom
from PIL import Image, ImageDraw


def region_2d(ds):
    """Bounding box (x0, y0, x1, y1) and mm/pixel of the 2D (sector) region."""
    for r in ds.SequenceOfUltrasoundRegions:
        if r.RegionSpatialFormat == 1:
            return (r.RegionLocationMinX0, r.RegionLocationMinY0, r.RegionLocationMaxX1, r.RegionLocationMaxY1), r.PhysicalDeltaX * 10
    raise ValueError("no 2D region")


def recover_cursor(mmode_ds, overlay_value=224, sector_width=330, seed=0):
    """Fit the dotted M-mode cursor in the 2D thumbnail; returns (slope, intercept) of x = a*y + b in thumbnail pixels."""
    (x0, y0, x1, y1), _ = region_2d(mmode_ds)
    crop = mmode_ds.pixel_array[y0:y1, x0:x1]
    ys, xs = np.where(crop[:, :sector_width] == overlay_value)
    pts = np.c_[xs, ys].astype(float)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(3000):
        i, j = rng.choice(len(pts), 2, replace=False)
        p, q = pts[i], pts[j]
        if np.linalg.norm(q - p) < 40:
            continue
        n = np.array([-(q - p)[1], (q - p)[0]]) / np.linalg.norm(q - p)
        inl = np.abs((pts - p) @ n) < 1.5
        if best is None or inl.sum() > best.sum():
            best = inl
    a, b = np.polyfit(pts[best, 1], pts[best, 0], 1)
    return crop, a, b, int(best.sum()), len(pts)


def virtual_mmode(cine, p0, p1, n=360):
    """Sample cine (T, H, W) along the segment p0->p1 (x, y); returns depth x time."""
    t = np.linspace(0, 1, n)
    xs = np.round(p0[0] + t * (p1[0] - p0[0])).astype(int)
    ys = np.round(p0[1] + t * (p1[1] - p0[1])).astype(int)
    return cine[:, ys, xs].T


def main(mmode_path, cine_path, out_path):
    mm = pydicom.dcmread(mmode_path)
    crop, a, b, n_in, n_all = recover_cursor(mm)
    print(f"cursor: {n_in}/{n_all} overlay pixels on line x = {a:.3f}*y + {b:.1f} ({np.degrees(np.arctan(a)):.1f} deg from vertical)")

    cd = pydicom.dcmread(cine_path)
    cine = cd.pixel_array.astype(float)
    if cine.ndim == 4:
        cine = cine.mean(-1)
    p0, p1 = (400, 120), (400, 480)  # illustrative line; in the study this comes from the retrieved cursor
    vm = virtual_mmode(cine, p0, p1)
    _, mm_per_px = region_2d(cd)
    print(f"virtual M-mode: {cine.shape[0]} frames x {float(cd.FrameTime):.1f} ms; {mm_per_px:.2f} mm/px")

    th = Image.fromarray(crop).convert("RGB")
    ImageDraw.Draw(th).line([(b, 0), (a * crop.shape[0] + b, crop.shape[0])], fill=(255, 60, 60), width=1)
    h = th.height
    fr = Image.fromarray(cine[cine.shape[0] // 4].astype(np.uint8)).convert("RGB")
    ImageDraw.Draw(fr).line([p0, p1], fill=(60, 200, 255), width=3)
    fr = fr.resize((fr.width * h // fr.height, h))
    vmi = Image.fromarray(np.clip(np.repeat(vm, 6, axis=1), 0, 255).astype(np.uint8)).convert("RGB").resize((vm.shape[1] * 6, h))
    canvas = Image.new("RGB", (th.width + fr.width + vmi.width + 20, h))
    canvas.paste(th, (0, 0))
    canvas.paste(fr, (th.width + 10, 0))
    canvas.paste(vmi, (th.width + fr.width + 20, 0))
    canvas.save(out_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
