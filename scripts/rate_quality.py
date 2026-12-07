"""ROI vs baseline rate–quality comparison on one clip.

DeepLab person masks -> per-frame ΔQP maps (-d on people, +d elsewhere) -> Kvazaar at
QP 27/32/37/42 with and without --roi -> Y-PSNR on the full frame, the people and the
background (same DeepLab masks for both encodes). Writes results/rate_quality_<clip>_d<d>.csv and .png.

Usage: python scripts/rate_quality.py [--clip data/videos/FourPeople_1280x720_60.y4m] [--frames 120] [--d 4]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from focuscodec.bdrate import bd_rate
from focuscodec.metrics import psnr
from focuscodec.roi_map import roi_maps, write_roi_file
from focuscodec.segment import person_masks
from focuscodec.video_io import decode_to_yuv, kvazaar_encode, read_luma, read_rgb, y4m_info, y4m_to_yuv

QPS = [27, 32, 37, 42]
REGIONS = {"full": "Full frame", "roi": "People (ROI)", "bg": "Background"}
MODES = {"baseline": ("No ROI", "#2a78d6", "o"), "roi": ("ROI", "#eb6834", "s")}  # label, colour, marker
INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"


def mean_psnr(ref, dec, masks=None) -> float:
    """Mean of per-frame Y-PSNR; frames with an empty region are skipped."""
    masks = [None] * len(ref) if masks is None else masks
    return float(np.nanmean([psnr(r, d, m) for r, d, m in zip(ref, dec, masks)]))


def bd(rows, key) -> float:
    """BD-rate (%) of the ROI encode vs the baseline on one region; nan if the curves don't overlap."""
    a, t = ([(r["kbps"], r[key]) for r in rows if r["mode"] == m] for m in ("baseline", "roi"))
    try:
        return bd_rate(*zip(*a), *zip(*t))
    except ValueError:
        return float("nan")


def plot(rows, bds, title, path) -> None:
    matplotlib.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                                "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED})
    fig = Figure(figsize=(13, 4.2), facecolor=SURFACE, layout="constrained")
    axes = fig.subplots(1, 3)
    for ax, (key, name) in zip(axes, REGIONS.items()):
        ax.set_facecolor(SURFACE)
        for mode, (label, colour, marker) in MODES.items():
            x, y = zip(*sorted((r["kbps"], r[key]) for r in rows if r["mode"] == mode))
            ax.plot(x, y, color=colour, marker=marker, lw=2, ms=7, label=label)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"{name}  ·  BD-rate {bds[key]:+.1f}%", loc="left", fontsize=11)
        ax.set_xlabel("Bitrate (kbps, log scale)")
        ax.grid(color=MUTED, alpha=0.15, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Y-PSNR (dB)")
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.savefig(path, dpi=150, facecolor=SURFACE)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clip", default="data/videos/FourPeople_1280x720_60.y4m")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--d", type=int, default=4)
    a = ap.parse_args()

    clip = Path(a.clip)
    name = clip.stem.split("_")[0]
    w, h, fps = y4m_info(clip)
    work = Path("data/work") / clip.stem
    work.mkdir(parents=True, exist_ok=True)
    src, roi_file = work / "src.yuv", work / f"roi_d{a.d}.bin"

    y4m_to_yuv(clip, src, a.frames)
    ref = read_luma(src, w, h)
    masks = person_masks(read_rgb(src, w, h))
    maps = roi_maps(masks, a.d)
    write_roi_file(roi_file, maps)
    person_px, roi_ctus = float(masks.mean()), float(np.mean([(m < 0).mean() for m in maps]))
    print(f"{name}: {len(ref)} frames {w}x{h}@{fps:g}, people {person_px:.0%} of pixels, ROI {roi_ctus:.0%} of CTUs")

    rows = []
    for qp in QPS:
        for mode, roi in (("baseline", None), ("roi", roi_file)):
            hevc, dec = work / f"{mode}_qp{qp}.hevc", work / f"{mode}_qp{qp}.yuv"
            size = kvazaar_encode(src, hevc, w, h, qp, fps=round(fps), roi=roi, frames=a.frames)
            decode_to_yuv(hevc, dec)
            out = read_luma(dec, w, h)
            rows.append({"clip": name, "frames": len(ref), "d": a.d, "person_px": round(person_px, 4),
                         "roi_ctus": round(roi_ctus, 4), "mode": mode, "qp": qp,
                         "kbps": size * 8 * fps / len(ref) / 1000, "full": mean_psnr(ref, out),
                         "roi": mean_psnr(ref, out, masks), "bg": mean_psnr(ref, out, ~masks)})
            r = rows[-1]
            print(f"  {mode:8s} QP {qp}: {r['kbps']:8.1f} kbps  full {r['full']:.2f}  "
                  f"people {r['roi']:.2f}  background {r['bg']:.2f} dB")

    bds = {k: bd(rows, k) for k in REGIONS}
    print("  BD-rate (ROI vs no ROI):", "  ".join(f"{REGIONS[k]} {v:+.1f}%" for k, v in bds.items()))
    out = Path("results") / f"rate_quality_{name}_d{a.d}"
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, bds, f"{name} (720p, {len(ref)} frames): ROI coding with ΔQP ±{a.d} vs no ROI, "
                    f"Kvazaar QP {QPS[0]}–{QPS[-1]}", out.with_suffix(".png"))
    print(f"  wrote {out}.csv and {out}.png")


if __name__ == "__main__":
    main()
