"""ROI vs baseline rate–quality sweep.

Per clip: DeepLab person masks -> no-ROI baseline at QP 27/32/37/42 -> for every
(d, dilation, on) setting, per-frame ΔQP maps (-d on people, +d elsewhere) and the same
encodes with --roi. Each decode is scored with Y-PSNR on the full frame, the people and
the background (same DeepLab masks for every encode) and full-frame VMAF.
`on` is the CTU coverage a block needs to enter the ROI (it leaves below 0.6 * on).

Writes results/rate_quality_<clip>.csv (one row per encode) and results/bdrate_<clip>.csv
(one row per setting, BD-rate of the ROI encode vs the baseline); a rerun of a clip
replaces both. With a single setting it also plots results/rate_quality_<clip>.png.

--seg unet builds the ROI maps from our U-Net masks instead (files get a _unet suffix).
People and background PSNR are still scored on the DeepLab masks, so the only thing that
changes between the two runs is the ROI map.
--eval-seg unet scores people and background on the U-Net masks instead (suffix _evalunet).
It shows how much a result depends on whose masks define "people".

Usage: python scripts/rate_quality.py [--clips data/videos/FourPeople_1280x720_60.y4m ...]
           [--frames 120] [--d 2 4 6 8] [--dilation 0 1] [--on 0.2 0.5]
           [--seg unet] [--eval-seg unet] [--weights data/weights/unet.pt]
"""
from __future__ import annotations

import argparse
import csv
import itertools
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from focuscodec.bdrate import bd_rate
from focuscodec.metrics import psnr
from focuscodec.roi_map import TemporalSmoother, roi_maps, write_roi_file
from focuscodec.segment import Segmenter
from focuscodec.video_io import (decode_to_yuv, kvazaar_encode, read_luma, read_rgb, vmaf, y4m_info,
                                 y4m_to_yuv)

QPS = [27, 32, 37, 42]

# Regions scored with Y-PSNR, and all metrics (regions + VMAF), with their display names.
REGIONS = {"full": "Full frame", "roi": "People (ROI)", "bg": "Background"}
METRICS = {"full": "Full frame", "roi": "People (ROI)", "bg": "Background", "vmaf": "VMAF"}

# Plot style per mode: label, colour, marker.
MODES = {
    "baseline": ("No ROI", "#2a78d6", "o"),
    "roi": ("ROI", "#eb6834", "s"),
}
INK = "#0b0b0b"
MUTED = "#52514e"
SURFACE = "#fcfcfb"


def mean_psnr(ref, dec, masks=None) -> float:
    """Mean of per-frame Y-PSNR; frames with an empty region (nan) are skipped."""
    values = []
    for i in range(len(ref)):
        if masks is None:
            mask = None
        else:
            mask = masks[i]
        values.append(psnr(ref[i], dec[i], mask))
    return float(np.nanmean(values))


def curve(rows, key):
    """Bitrates and one metric from a list of result rows, as two lists."""
    rates = []
    values = []
    for row in rows:
        rates.append(row["kbps"])
        values.append(row[key])
    return rates, values


def bd(base, test, key) -> float:
    """BD-rate (%) of `test` vs `base` rows on one metric; nan if the curves don't overlap."""
    base_rates, base_values = curve(base, key)
    test_rates, test_values = curve(test, key)
    try:
        return bd_rate(base_rates, base_values, test_rates, test_values)
    except ValueError:
        return float("nan")


def bitrate_of(row) -> float:
    return row["kbps"]


def plain_number(value, _position) -> str:
    """Tick label without scientific notation: 500, 1000, 2000."""
    return f"{value:g}"


def plot(rows, bds, title, path) -> None:
    """One rate–quality panel per region: baseline and ROI curves, BD-rate in the title."""
    matplotlib.rcParams.update({
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": MUTED,
    })
    fig = Figure(figsize=(13, 4.2), facecolor=SURFACE, layout="constrained")
    axes = fig.subplots(1, 3)

    for ax, key in zip(axes, REGIONS):
        ax.set_facecolor(SURFACE)

        for mode in MODES:
            label, colour, marker = MODES[mode]
            mode_rows = []
            for row in rows:
                if row["mode"] == mode:
                    mode_rows.append(row)
            mode_rows.sort(key=bitrate_of)  # draw the line from low to high bitrate
            x, y = curve(mode_rows, key)
            ax.plot(x, y, color=colour, marker=marker, lw=2, ms=7, label=label)

        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(FuncFormatter(plain_number))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"{REGIONS[key]}  ·  BD-rate {bds[key]:+.1f}%", loc="left", fontsize=11)
        ax.set_xlabel("Bitrate (kbps, log scale)")
        ax.grid(color=MUTED, alpha=0.15, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Y-PSNR (dB)")
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.savefig(path, dpi=150, facecolor=SURFACE)


def write_csv(path, rows) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def roi_share(maps) -> float:
    """Average share of CTUs inside the ROI (negative ΔQP), over all frames."""
    shares = []
    for qp_map in maps:
        in_roi = qp_map < 0
        shares.append(in_roi.mean())
    return round(float(np.mean(shares)), 4)


def run_clip(clip: Path, frames: int, settings, eval_segmenter: Segmenter, roi_segmenter: Segmenter) -> None:
    name = clip.stem.split("_")[0]  # "FourPeople_1280x720_60" -> "FourPeople"
    w, h, fps = y4m_info(clip)
    work = Path("data/work") / clip.stem
    work.mkdir(parents=True, exist_ok=True)

    # Step 1: source frames and person masks (computed once per clip).
    src = work / "src.yuv"
    y4m_to_yuv(clip, src, frames)
    ref = read_luma(src, w, h)
    rgb = read_rgb(src, w, h)
    masks = eval_segmenter(rgb)  # scoring masks: people and background for every encode
    print(f"{name}: {len(ref)} frames {w}x{h}@{fps:g}, people {masks.mean():.0%} of pixels "
          f"({eval_segmenter.name})", flush=True)

    # Masks that decide the ROI map: the same scoring masks, or another model's.
    if roi_segmenter is eval_segmenter:
        roi_masks = masks
    else:
        roi_masks = roi_segmenter(rgb)
        overlap = (roi_masks & masks).sum()
        union = (roi_masks | masks).sum()
        print(f"  ROI from {roi_segmenter.name}: people {roi_masks.mean():.0%} of pixels, "
              f"IoU with the scoring masks {overlap / union:.3f}", flush=True)

    # Output names: no suffix for the default (DeepLab for both).
    suffix = ""
    if roi_segmenter.name != "deeplab":
        suffix += f"_{roi_segmenter.name}"
    if eval_segmenter.name != "deeplab":
        suffix += f"_eval{eval_segmenter.name}"
    del rgb  # 330 MB at 720p; not needed after segmentation

    def encode(tag, qp, roi=None) -> dict:
        """Encode at one QP, decode, and score the decode against the source."""
        hevc = work / f"{tag}_qp{qp}.hevc"
        dec = work / f"{tag}_qp{qp}.yuv"
        size = kvazaar_encode(src, hevc, w, h, qp, fps=round(fps), roi=roi, frames=frames)
        decode_to_yuv(hevc, dec)
        out = read_luma(dec, w, h)

        bits = size * 8
        kbps = bits * fps / len(ref) / 1000  # bits per frame x frames per second
        scores = {
            "qp": qp,
            "kbps": kbps,
            "full": mean_psnr(ref, out),
            "roi": mean_psnr(ref, out, masks),
            "bg": mean_psnr(ref, out, ~masks),
            "vmaf": vmaf(src, dec, w, h),
        }
        dec.unlink()  # 160+ MB per 720p decode; the .hevc stays

        print(f"  {tag:22s} QP {qp}: {scores['kbps']:7.1f} kbps  full {scores['full']:.2f}  "
              f"people {scores['roi']:.2f}  background {scores['bg']:.2f} dB  VMAF {scores['vmaf']:.2f}",
              flush=True)
        return scores

    # Columns shared by every row of this clip.
    common = {"clip": name, "frames": len(ref), "person_px": round(float(masks.mean()), 4)}

    # Step 2: the no-ROI baseline, encoded once.
    base = []
    for qp in QPS:
        row = dict(common)
        row.update({"mode": "baseline", "d": 0, "dilation": "", "on": "", "roi_ctus": 0.0})
        row.update(encode("baseline", qp))
        base.append(row)

    # Step 3: one ROI encode per setting, compared with the baseline.
    rows = list(base)
    bd_rows = []
    for d, dilation, on in settings:
        tag = f"roi_d{d}_dil{dilation}_on{on:g}"
        smoother = TemporalSmoother(on=on, off=0.6 * on)
        maps = roi_maps(roi_masks, d, dilation, smoother)
        roi_file = work / f"{tag}.bin"
        write_roi_file(roi_file, maps)
        setting = {"d": d, "dilation": dilation, "on": on, "roi_ctus": roi_share(maps)}

        test = []
        for qp in QPS:
            row = dict(common)
            row["mode"] = "roi"
            row.update(setting)
            row.update(encode(tag, qp, roi_file))
            test.append(row)
        rows.extend(test)

        bds = {}
        for key in METRICS:
            bds[key] = bd(base, test, key)

        bd_row = {"clip": name}
        bd_row.update(setting)
        for key in METRICS:
            bd_row[f"bd_{key}"] = round(bds[key], 2)
        bd_rows.append(bd_row)

        summary = []
        for key in METRICS:
            summary.append(f"{METRICS[key]} {bds[key]:+.1f}%")
        print(f"  {tag} (ROI {setting['roi_ctus']:.0%} of CTUs) BD-rate:", "  ".join(summary), flush=True)

    # Step 4: save the results.
    write_csv(Path("results") / f"rate_quality_{name}{suffix}.csv", rows)
    write_csv(Path("results") / f"bdrate_{name}{suffix}.csv", bd_rows)
    if len(settings) == 1:
        d, dilation, on = settings[0]
        title = (f"{name} ({w}x{h}, {len(ref)} frames): ΔQP ±{d}, dilation {dilation}, coverage ≥ {on:g} "
                 f"vs no ROI, Kvazaar QP {QPS[0]}–{QPS[-1]}, ROI from {roi_segmenter.name}")
        plot(rows, bds, title, Path("results") / f"rate_quality_{name}{suffix}.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clips", nargs="+", type=Path, default=[Path("data/videos/FourPeople_1280x720_60.y4m")])
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--d", nargs="+", type=int, default=[4])
    ap.add_argument("--dilation", nargs="+", type=int, default=[0])
    ap.add_argument("--on", nargs="+", type=float, default=[0.1])  # best people BD-rate in the 6-clip grid
    ap.add_argument("--seg", choices=["deeplab", "unet"], default="deeplab", help="masks for the ROI map")
    ap.add_argument("--eval-seg", choices=["deeplab", "unet"], default="deeplab",
                    help="masks that define people and background when scoring")
    ap.add_argument("--weights", type=Path, default=Path("data/weights/unet.pt"), help="U-Net weights")
    args = ap.parse_args()

    settings = list(itertools.product(args.d, args.dilation, args.on))  # every combination
    # Load each model once for all clips, and only if it is used.
    segmenters = {}
    for name in {args.seg, args.eval_seg}:
        if name == "unet":
            segmenters[name] = Segmenter("unet", weights=args.weights)
        else:
            segmenters[name] = Segmenter("deeplab")
    roi_segmenter = segmenters[args.seg]
    eval_segmenter = segmenters[args.eval_seg]

    for clip in args.clips:
        run_clip(clip, args.frames, settings, eval_segmenter, roi_segmenter)


if __name__ == "__main__":
    main()
