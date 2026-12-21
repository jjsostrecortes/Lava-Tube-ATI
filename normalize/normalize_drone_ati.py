"""
normalize_drone_ati.py
----------------------
Relative ATI for drone-flown ATI rasters: express every pixel as a
fractional departure from a reference median.

    ati_relative = (ATI - median) / median

This is the same normalization ati_pipeline/normalize_ati.py applies to the
Landsat ATI scenes, with the input changed from a pipeline output folder
(``<ati-dir>/ati.tif``) to any single drone ATI GeoTIFF. By default the
median is the scene median over valid (non-NaN) pixels of the drone raster.
Pass ``--background-median`` to use a supplied background instead -- for
example the median of known non-lava-tube pixels -- so 0 means the pixel
matches that background, +0.25 means 25% above it, -0.25 means 25% below.

Dividing by the median removes the overall magnitude of the ATI field, which
is set as much by the time separation between the day and night flights, the
season, and the sensor calibration as by the surface, so relative fields from
different flights, different sites, or from Landsat are directly comparable
in a way the raw 1/K values are not.

Name the ATI raster with --ati-tif. Without --background-median or
--scene-median it asks which median to normalize against when run at a
terminal, and uses the scene median otherwise:

    python normalize_drone_ati.py --ati-tif ../uav/outputs/SB/ati.tif --scene-median
    python normalize_drone_ati.py --ati-tif ../uav/outputs/GC/ati.tif \\
        --nodata -9999 --background-median 0.0380320493131876

Reads only; results go to ``outputs/<tif-stem>_relative`` beside this script
(or ``outputs/<tif-stem>_relative_background`` when a background median is
given) unless you pass ``--out``. An output folder that already holds results
is left alone unless you pass ``--force``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform_bounds

HERE = Path(__file__).resolve().parent

OUTPUT_FILES = ("ati_relative.tif", "normalization.json", "ati_relative.png")

# Longest side, in pixels, of the map panel in the quicklook. Drone ATI grids
# run to tens of thousands of pixels; the figure is decimated for display only.
QUICKLOOK_MAX_PX = 2000


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Normalize a drone ATI raster to fractional departures from its scene median.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--ati-tif", type=Path, required=True,
                        help="Drone-based ATI GeoTIFF, e.g. uav/outputs/SB/ati.tif.")
    parser.add_argument("--band", type=int, default=1,
                        help="Band holding the ATI values.")
    parser.add_argument(
        "--nodata",
        type=float,
        default=None,
        help="Extra pixel value to treat as no-data on top of the value tagged "
             "in the GeoTIFF, for the padding drone exports carry outside the "
             "flight footprint. Pass 'nan' to keep every value and skip the "
             "padding check.",
    )
    parser.add_argument(
        "--background-median",
        type=float,
        default=None,
        help="Reference ATI median in 1/K (e.g. the median of known "
             "non-lava-tube pixels). Asked for if omitted, where the default "
             "answer is the median of valid pixels in this raster.",
    )
    parser.add_argument("--scene-median", action="store_true",
                        help="Normalize against this raster's own median without "
                             "asking. Mutually exclusive with --background-median.")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output folder (default: outputs/<tif-stem>_relative "
                             "beside this script, or outputs/<tif-stem>_relative_background "
                             "when --background-median is set).")
    parser.add_argument("--force", action="store_true",
                        help="Allow writing into an output directory that already "
                             "holds results (off by default, so nothing is overwritten).")
    args = parser.parse_args(argv)
    if args.scene_median and args.background_median is not None:
        parser.error("--scene-median and --background-median ask for different references.")
    return args


def interactive() -> bool:
    """True when there is a person at the keyboard to answer prompts."""
    return sys.stdin is not None and sys.stdin.isatty()


def ask(prompt: str) -> str:
    """One line of input, with Ctrl-C / Ctrl-D treated as 'stop here'."""
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        raise SystemExit("Cancelled.")


def ask_yes_no(prompt: str, default: bool = True) -> bool:
    hint = "[Y/n]" if default else "[y/N]"
    while True:
        answer = ask(f"{prompt} {hint}: ").lower()
        if not answer:
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("  Please answer y or n.")


def prompt_for_median(scene_median: float, n_valid: int) -> float | None:
    """
    Ask what to normalize against. None means this raster's own median.

    The scene median is shown first because it is both the default and the
    number you would compare any background value against.
    """
    print("\nWhich median should 0 mean?")
    print(f"  This raster's scene median is {scene_median:.6f} 1/K "
          f"over {n_valid} valid pixels.")
    print("  Press Enter to use it, or type a background median in 1/K")
    print("  (e.g. the median of known non-lava-tube pixels).")
    while True:
        answer = ask("\nBackground median [scene median]: ")
        if not answer:
            return None
        try:
            value = float(answer)
        except ValueError:
            print(f"  '{answer}' is not a number.")
            continue
        if value == 0.0:
            print("  A zero median leaves the relative field undefined.")
            continue
        return value


def read_ati(path: Path, band: int = 1, extra_nodata: float | None = None):
    """
    Read one band of a drone ATI GeoTIFF as float64 with no-data as NaN.

    Returns the array plus the georeferencing needed to write the relative
    field back onto exactly the same grid.
    """
    with rasterio.open(path) as src:
        if band < 1 or band > src.count:
            raise SystemExit(f"{path} has {src.count} band(s); --band {band} is out of range.")
        if src.crs is None:
            raise SystemExit(f"{path} has no CRS; georeference it before normalizing.")
        arr = src.read(band).astype("float64")
        nodata = src.nodata
        mask = src.read_masks(band) == 0
        profile = {
            "crs": src.crs,
            "transform": src.transform,
            "width": src.width,
            "height": src.height,
            "dtype": src.dtypes[band - 1],
            "nodata": nodata,
            "bounds": tuple(src.bounds),
        }

    arr[mask] = np.nan
    if nodata is not None and np.isfinite(nodata):
        arr[arr == nodata] = np.nan
    if extra_nodata is not None:
        arr[arr == extra_nodata] = np.nan
    return arr, profile


def suspected_fill_value(ati: np.ndarray, min_fraction: float = 0.05) -> float | None:
    """
    The value padding the area outside the flight footprint, if there is one.

    Drone ATI exports are rectangles around an irregular flight footprint, and
    the padding is often written as an ordinary value with no nodata tag. Left
    in, it drags the scene median towards itself. A constant that fills all
    four corners and at least `min_fraction` of the raster is the giveaway.
    """
    corners = [ati[0, 0], ati[0, -1], ati[-1, 0], ati[-1, -1]]
    if not all(np.isfinite(c) for c in corners):
        return None
    if not all(c == corners[0] for c in corners):
        return None
    fraction = float(np.count_nonzero(ati == corners[0])) / ati.size
    return float(corners[0]) if fraction >= min_fraction else None


def relative_to_median(
    ati: np.ndarray, median: float | None = None,
) -> tuple[np.ndarray, float]:
    """(ATI - median) / median; NaN stays NaN.

    If ``median`` is None it is computed from the finite pixels of ``ati``.
    """
    if median is None:
        finite = ati[np.isfinite(ati)]
        if finite.size == 0:
            raise SystemExit("The ATI raster has no valid pixels to take a median over.")
        median = float(np.median(finite))
    median = float(median)
    if median == 0.0:
        raise SystemExit("Reference median ATI is zero; the relative field is undefined.")
    return (ati - median) / median, median


def describe(array: np.ndarray) -> dict:
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return {"n_valid": 0}
    return {
        "n_valid": int(finite.size),
        "min": float(np.min(finite)),
        "p05": float(np.percentile(finite, 5)),
        "median": float(np.median(finite)),
        "mean": float(np.mean(finite)),
        "p95": float(np.percentile(finite, 95)),
        "max": float(np.max(finite)),
    }


def write_geotiff(path: Path, array: np.ndarray, profile: dict) -> Path:
    """Write a single-band float32 GeoTIFF on the source grid, NaN as nodata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path, "w",
        driver="GTiff",
        height=profile["height"],
        width=profile["width"],
        count=1,
        dtype="float32",
        crs=profile["crs"],
        transform=profile["transform"],
        nodata=np.nan,
        compress="deflate",
        predictor=3,
        tiled=True,
    ) as dst:
        dst.write(array.astype("float32"), 1)
    return path


def pixel_size_meters(profile: dict, bbox_lonlat: tuple) -> tuple:
    """
    Pixel size in metres. Projected grids report their own units directly;
    geographic grids are converted at the latitude of the scene centre.
    """
    px = abs(profile["transform"].a)
    py = abs(profile["transform"].e)
    if not profile["crs"].is_geographic:
        return (px, py)
    mid_lat = 0.5 * (bbox_lonlat[1] + bbox_lonlat[3])
    m_per_deg_lat = 111_132.0
    m_per_deg_lon = m_per_deg_lat * math.cos(math.radians(mid_lat))
    return (px * m_per_deg_lon, py * m_per_deg_lat)


def write_quicklook(
    path: Path,
    relative: np.ndarray,
    median: float,
    title: str,
    reference_label: str = "scene median",
) -> Path:
    """Diverging map of the relative field, symmetric about the reference median."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    finite = relative[np.isfinite(relative)]
    limit = float(np.percentile(np.abs(finite), 98)) if finite.size else 1.0

    step = max(1, math.ceil(max(relative.shape) / QUICKLOOK_MAX_PX))
    display = relative[::step, ::step]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)

    image = axes[0].imshow(display, cmap="RdBu_r", vmin=-limit, vmax=limit,
                           interpolation="nearest", aspect="equal")
    axes[0].set_title(f"(ATI - {reference_label}) / {reference_label}", fontsize=12)
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    bar = fig.colorbar(image, ax=axes[0], shrink=0.85, pad=0.02)
    bar.set_label(f"fraction of {reference_label}", fontsize=10)

    axes[1].hist(finite, bins=60, color="0.35")
    axes[1].axvline(0.0, color="crimson", lw=1.5,
                    label=f"{reference_label} ATI = {median:.5f} 1/K")
    axes[1].set_xlabel(f"Relative ATI (fraction of {reference_label})")
    axes[1].set_ylabel("Pixels")
    axes[1].legend(fontsize=9)

    fig.suptitle(title, fontsize=13)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    args = parse_args(argv)

    ati_path = Path(args.ati_tif)
    if not ati_path.exists():
        raise FileNotFoundError(f"No such ATI raster: {ati_path}")

    ati, profile = read_ati(ati_path, args.band, args.nodata)
    nodata_applied = args.nodata

    fill = suspected_fill_value(ati) if args.nodata is None else None
    if fill is not None:
        share = 100.0 * np.count_nonzero(ati == fill) / ati.size
        message = (
            f"\n{fill:g} fills the corners and {share:.1f}% of this raster but is not "
            f"tagged as no-data, so it would set the scene median. It is almost "
            f"certainly the padding outside the flight footprint."
        )
        if not interactive():
            raise SystemExit(
                f"{message} Re-run with --nodata {fill:g}, or with --nodata nan "
                f"if the value is real data."
            )
        print(message)
        if ask_yes_no(f"Mask {fill:g} as no-data?", default=True):
            ati[ati == fill] = np.nan
            nodata_applied = fill

    finite = ati[np.isfinite(ati)]
    if finite.size == 0:
        raise SystemExit("The ATI raster has no valid pixels to take a median over.")
    scene_median = float(np.median(finite))

    if args.background_median is not None:
        background_median = args.background_median
    elif args.scene_median or not interactive():
        background_median = None
    else:
        background_median = prompt_for_median(scene_median, int(finite.size))

    using_background = background_median is not None
    suffix = "_relative_background" if using_background else "_relative"
    out_dir = Path(args.out) if args.out else HERE / "outputs" / f"{ati_path.stem}{suffix}"
    if out_dir.resolve() == ati_path.resolve().parent:
        raise SystemExit("Refusing to write next to the input raster; pass a different --out.")
    existing = [name for name in OUTPUT_FILES if (out_dir / name).exists()]
    if existing and not args.force:
        overwrite = interactive() and ask_yes_no(
            f"\n{out_dir}\nalready holds {len(existing)} output file(s) "
            f"(e.g. {existing[0]}). Overwrite them?",
            default=False,
        )
        if not overwrite:
            raise SystemExit(
                f"{out_dir} already holds {len(existing)} output file(s) "
                f"(e.g. {existing[0]}). Pass --out with a new directory, or --force "
                f"to overwrite."
            )
    out_dir.mkdir(parents=True, exist_ok=True)

    relative, median = relative_to_median(ati, background_median)
    reference_label = "background median" if using_background else "scene median"
    print()

    bbox_lonlat = transform_bounds(
        profile["crs"], "EPSG:4326", *profile["bounds"], densify_pts=21
    )
    pixel_m = pixel_size_meters(profile, bbox_lonlat)

    print(f"ATI raster            : {ati_path}")
    print(f"Grid                  : {profile['width']} x {profile['height']} px "
          f"@ {pixel_m[0]:g} m, {profile['crs'].to_string()}")
    print(f"Scene median ATI      : {scene_median:.6f} 1/K over {int(finite.size)} valid pixels")
    if using_background:
        print(f"Background median ATI : {median:.16f} 1/K (user-supplied, non-lava-tube)")
    if not np.issubdtype(np.dtype(profile["dtype"]), np.floating):
        print(f"WARNING: the input is {profile['dtype']}, not float. If these are stretched "
              f"display values rather than ATI in 1/K, the relative field is only correct "
              f"when the stretch is linear through zero.")

    write_geotiff(out_dir / "ati_relative.tif", relative, profile)

    stats = describe(relative)
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_ati_tif": str(ati_path),
        "source": "drone",
        "band": args.band,
        "formula": (
            "(ATI - background_median) / background_median"
            if using_background else
            "(ATI - median(ATI)) / median(ATI)"
        ),
        "reference": "background_median" if using_background else "scene_median",
        "scene_median_ati_per_K": scene_median,
        "units": f"dimensionless fraction of the {reference_label} ATI",
        "n_valid_pixels": int(finite.size),
        "grid": {
            "crs": str(profile["crs"]),
            "width": profile["width"],
            "height": profile["height"],
            "pixel_size_m": list(pixel_m),
            "pixel_size_native": [abs(profile["transform"].a), abs(profile["transform"].e)],
            "crs_is_geographic": bool(profile["crs"].is_geographic),
            "bounds_projected": list(profile["bounds"]),
        },
        "roi_bbox_lonlat": list(bbox_lonlat),
        "source_dtype": str(profile["dtype"]),
        "nodata_applied": (
            None if nodata_applied is None or not np.isfinite(nodata_applied)
            else float(nodata_applied)
        ),
        "statistics": {"ati": describe(ati), "ati_relative": stats},
    }
    if using_background:
        summary["background_median_ati_per_K"] = median
        summary["background_median_source"] = "user-supplied non-lava-tube background"
    (out_dir / "normalization.json").write_text(json.dumps(summary, indent=2))

    title_kind = "Background-relative ATI" if using_background else "Scene-relative ATI"
    quicklook = write_quicklook(
        out_dir / "ati_relative.png", relative, median,
        f"{title_kind}   {ati_path.stem}",
        reference_label=reference_label,
    )

    print(f"\nRelative ATI (fraction of {reference_label})")
    for key in ("min", "p05", "median", "mean", "p95", "max"):
        print(f"  {key:<8}: {stats[key]:+.4f}  ({100.0 * stats[key]:+7.2f}%)")

    print(f"\nWrote ati_relative.tif + normalization.json + {quicklook.name} to")
    print(f"  {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
