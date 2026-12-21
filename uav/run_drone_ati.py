"""
run_drone_ati.py
----------------
Apparent thermal inertia from a drone day/night thermal pair:

    ATI = (1 - albedo) / (T_day - T_night)

Name the rasters. A preset only fills in the ones you leave out.

    python run_drone_ati.py --day day.tif --night night.tif --albedo albedo.tif
    python run_drone_ati.py --preset SB
    python run_drone_ati.py --preset GC --albedo calibrated/albedo.tif --name GC_cal

Temperatures are read as degrees Celsius (the difference is in kelvin).
Albedo is either the raster you pass or the broadband weighted sum of the
multispectral reflectance bands, using the solar-spectrum mix
0.44*G + 0.20*R + 0.17*RE + 0.19*NIR (--albedo-weights overrides it).
Both are warped onto the day thermal grid
through each raster's own GeoTIFF georeferencing (ArcGIS .aux.xml
adjustments are not used), plus registration.json for any layer whose path
matches the one registration.py fit. Without a registration.json the run
stops, since the unregistered layers sit up to ~2 m apart; pass
--no-registration to run anyway.

Pixels with a non-positive day-night difference are left empty: night warmer
than day is a co-registration or calibration artefact, not a thermal inertia.
Albedo outside [0, 1) is left empty too. If that is most of the mosaic, the
reflectance scale is wrong and the run stops. The run also stops when the
median albedo is below MIN_MEDIAN_ALBEDO, which means the multispectral
mosaic is not calibrated to reflectance; pass --accept-dark-albedo to keep it.

Writes outputs/<name>/ : day_C.tif, night_C.tif, delta_t_K.tif, albedo.tif,
ati.tif, summary.json, ati.png. An existing summary is left alone unless
you pass --force.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import drone_io
import georef
import raster_pipeline as rp
import registration

HERE = Path(__file__).resolve().parent
OUTPUT_FILES = ("day_C.tif", "night_C.tif", "delta_t_K.tif", "albedo.tif", "ati.tif",
                "summary.json", "ati.png")
# Even fresh basalt reflects more than this; a lower median means the
# multispectral values are not reflectance.
MIN_MEDIAN_ALBEDO = 0.03
# Narrowband-to-broadband solar mix at the Mavic 3M bands G, R, RE, NIR in
# file order (drone_io.MS_BANDS). These are not the MicaSense panel
# reflectance (~0.51) and not that panel's spectrum (0.222, 0.220, 0.217,
# 0.342). Used as given, not renormalised.
SOLAR_SPECTRUM_WEIGHTS = {"G": 0.44, "R": 0.20, "RE": 0.17, "NIR": 0.19}
DEFAULT_ALBEDO_WEIGHTS = ",".join(f"{w:.2f}" for w in SOLAR_SPECTRUM_WEIGHTS.values())


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apparent thermal inertia from drone day/night thermals and an albedo.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    drone_io.add_raster_arguments(parser)
    parser.add_argument("--ms-bands", default="1,2,3,4",
                        help="1-based multispectral bands combined into albedo.")
    parser.add_argument("--albedo-weights", default=DEFAULT_ALBEDO_WEIGHTS,
                        help="Comma-separated weights, one per --ms-bands entry, for the broadband albedo "
                             "sum. Default is the solar-spectrum mix "
                             "0.44*G + 0.20*R + 0.17*RE + 0.19*NIR.")
    parser.add_argument("--reflectance-scale", type=float, default=None,
                        help="Multiply the multispectral mosaic by this to get reflectance in [0, 1]. "
                             "Defaults to the preset's reflectance_scale in config.yaml, else 1. "
                             "Use 10 on the Pisgah float mosaics (panel R stored as 0.051 instead of 0.51). "
                             "Use 1 after a rebuild with panel reflectance ~0.51. Use 1/32768 only on "
                             "16-bit DNs (32768 = 100%%); do not combine that with 10.")
    parser.add_argument("--accept-dark-albedo", action="store_true",
                        help=f"Keep an albedo whose median is below {MIN_MEDIAN_ALBEDO} instead of stopping.")
    parser.add_argument("--temperature-band", type=int, default=1,
                        help="1-based band holding the temperature, degrees C.")
    parser.add_argument("--max-px", type=int, default=None,
                        help="Decimate the day grid so its longest side is at most this many pixels.")
    parser.add_argument("--registration", type=Path, default=None,
                        help="registration.json from registration.py. "
                             "Defaults to <out>/<name>/registration.json when that file exists.")
    parser.add_argument("--no-registration", action="store_true",
                        help="Do not apply a registration.json even if one is sitting in the output folder.")
    parser.add_argument("--out", type=Path, default=HERE / "outputs",
                        help="Folder the <name> output directory is created in.")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite an output folder that already holds a summary.")
    args = parser.parse_args(argv)
    if args.temperature_band < 1:
        parser.error("--temperature-band is a 1-based band number.")
    if args.reflectance_scale is not None and args.reflectance_scale <= 0:
        parser.error("--reflectance-scale must be positive.")
    return args


def parse_bands(text: str) -> list[int]:
    try:
        bands = [int(part) for part in text.split(",") if part.strip()]
    except ValueError as exc:
        raise SystemExit(f"--ms-bands must be 1-based integers, e.g. 1,2,3,4 ({exc}).") from exc
    if not bands or any(band < 1 for band in bands):
        raise SystemExit("--ms-bands must be 1-based integers, e.g. 1,2,3,4.")
    return bands


def parse_weights(text: str, n_bands: int) -> list[float]:
    try:
        weights = [float(part) for part in text.split(",") if part.strip()]
    except ValueError as exc:
        raise SystemExit(f"--albedo-weights must be numbers, e.g. {DEFAULT_ALBEDO_WEIGHTS} ({exc}).") from exc
    if len(weights) != n_bands:
        raise SystemExit(
            f"--albedo-weights has {len(weights)} values but --ms-bands names {n_bands} bands; "
            "give one weight per band."
        )
    return weights


def weighted_reflectance(cube: np.ndarray, scale: float,
                         weights) -> tuple[np.ndarray, int, int]:
    """
    Broadband albedo as the weighted sum of reflectance bands.

    ``cube`` is (band, row, col) and ``weights`` has one value per band. A
    pixel missing any band is empty. Values outside [0, 1) after scaling are
    empty too, and counted in the third return value so a wrong scale can be
    reported instead of used.
    """
    scaled = np.asarray(cube, dtype="float64") * scale
    w = np.asarray(weights, dtype="float64")
    if w.ndim != 1 or w.shape[0] != scaled.shape[0]:
        raise ValueError(f"{w.size} weights for {scaled.shape[0]} bands; need one weight per band.")
    valid = np.isfinite(scaled).all(axis=0)
    albedo = np.full(scaled.shape[1:], np.nan, dtype="float64")
    if valid.any():
        albedo[valid] = np.tensordot(w, scaled[:, valid], axes=1)
    bad = valid & ((albedo < 0.0) | (albedo >= 1.0))
    albedo[bad] = np.nan
    return albedo, int(valid.sum()), int(bad.sum())


def same_raster(a, b) -> bool:
    return Path(a).resolve() == Path(b).resolve()


def default_registration(args, out_dir: Path) -> Path:
    """<out>/<name>/registration.json, else the preset's, which is where registration.py writes."""
    own = out_dir / "registration.json"
    presets = getattr(args, "preset", None) or []
    if own.exists() or len(presets) != 1:
        return own
    preset = args.out / presets[0] / "registration.json"
    return preset if preset.exists() else own


def load_registration(path: Path | None) -> dict | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text())


def georef_for(raster: Path, role: str, reg: dict | None) -> georef.Georef:
    """The raster's own georeferencing, plus a registration correction when it was fit to this file."""
    g = georef.load_georef(raster)
    if reg is None:
        return g
    entry = reg.get("layers", {}).get(role)
    if entry is None:
        print(f"  {role}: registration.json has no entry for this layer; left unregistered")
        return g
    if not same_raster(entry["path"], raster):
        print(f"  {role}: registration was fit to {entry['path']}, not this file; left off")
        return g
    g.chain.extend(registration._polys_from_entry(entry))
    g.notes.append(f"Registered to {entry['reference']}.")
    return g


def read_temperature(path: Path, band: int, grid, g: georef.Georef) -> np.ndarray:
    return drone_io.read_on_grid(path, [band], grid, resampling="bilinear", g=g)[0]


def stats(arr: np.ndarray) -> dict:
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {"n": 0}
    lo, mid, hi = np.percentile(finite, [5, 50, 95])
    return {
        "n": int(finite.size),
        "min": float(finite.min()),
        "p05": float(lo),
        "median": float(mid),
        "p95": float(hi),
        "max": float(finite.max()),
    }


def write_quicklook(path: Path, label: str, delta_t, albedo, ati) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    step = max(1, math.ceil(max(ati.shape) / 1400))
    panels = (
        ("Day - night (K)", delta_t[::step, ::step], "magma"),
        ("Albedo", albedo[::step, ::step], "cividis"),
        ("ATI (1/K)", ati[::step, ::step], "turbo"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2), constrained_layout=True)
    for ax, (title, img, cmap) in zip(axes, panels):
        finite = img[np.isfinite(img)]
        if finite.size:
            vmin, vmax = np.percentile(finite, [2, 98])
        else:
            vmin, vmax = 0.0, 1.0
        shown = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(shown, ax=ax, shrink=0.8)
    med = stats(ati).get("median")
    med_txt = "no valid pixels" if med is None else f"median ATI {med:.4f} 1/K"
    fig.suptitle(f"{label}: apparent thermal inertia, {med_txt}", fontsize=12)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run_site(site: drone_io.Site, args, bands: list[int], weights: list[float] | None = None) -> dict:
    if weights is None:
        weights = parse_weights(args.albedo_weights, len(bands))
    out_dir = args.out / site.code
    summary_path = out_dir / "summary.json"
    if summary_path.exists() and not args.force:
        raise SystemExit(
            f"{out_dir} already holds a summary. Pass --force to overwrite, or --name for a new folder."
        )

    reg_path = None if args.no_registration else (args.registration or default_registration(args, out_dir))
    reg = load_registration(reg_path)
    if reg is not None:
        print(f"  registration: {reg_path}")
    elif not args.no_registration:
        raise SystemExit(
            f"{site.label}: no registration.json (looked for {reg_path}). Unregistered, the layers sit "
            "up to ~2 m apart. Run registration.py first, or pass --no-registration to run anyway."
        )

    day_g = georef_for(site.day, "day thermal", reg)
    if day_g.is_affine:
        grid = drone_io.grid_from_georef(day_g)
    else:
        # A 2nd- or 3rd-order registration cannot be written as one affine.
        # Keep the day mosaic's affine frame and let the warp follow the polynomial.
        grid = drone_io.grid_from_georef(georef.load_georef(site.day))
        print("  day registration is higher than first order; the output grid stays the affine day frame")
    if args.max_px:
        grid = drone_io.scaled_grid(grid, args.max_px)
    print(f"  grid {grid.width} x {grid.height} @ {drone_io.grid_pixel_m(grid) * 100:.1f} cm")

    print("  reading day thermal")
    day = read_temperature(site.day, args.temperature_band, grid, day_g)
    print("  reading night thermal")
    night_g = georef_for(site.night, "night thermal", reg)
    night = read_temperature(site.night, args.temperature_band, grid, night_g)

    if site.albedo is not None:
        print(f"  reading albedo {site.albedo.name}")
        albedo = drone_io.read_on_grid(site.albedo, [1], grid, g=georef_for(site.albedo, "albedo", reg))[0]
        albedo = albedo.astype("float64")
        valid = np.isfinite(albedo)
        bad = valid & ((albedo < 0.0) | (albedo >= 1.0))
        albedo[bad] = np.nan
        n_valid, n_bad = int(valid.sum()), int(bad.sum())
        albedo_source = {"kind": "raster", "path": str(site.albedo), "scale": 1.0}
    else:
        print(f"  reading multispectral {site.ms.name} bands {bands}")
        ms_g = georef_for(site.ms, "ms", reg)
        cube = drone_io.read_on_grid(site.ms, bands, grid, g=ms_g)
        scale = args.reflectance_scale or site.reflectance_scale or 1.0
        print(f"  reflectance scale {scale:g}")
        albedo, n_valid, n_bad = weighted_reflectance(cube, scale, weights)
        albedo_source = {
            "kind": "weighted sum of multispectral reflectance (solar-spectrum mix)",
            "path": str(site.ms),
            "bands": bands,
            "weights": weights,
            "scale": scale,
        }
    if n_valid and n_bad / n_valid > 0.5:
        raise SystemExit(
            f"{site.label}: {n_bad} of {n_valid} albedo pixels fall outside [0, 1). "
            "Pass --albedo, or --reflectance-scale so the multispectral values land in that range."
        )
    finite_albedo = albedo[np.isfinite(albedo)]
    med_albedo = float(np.median(finite_albedo)) if finite_albedo.size else None
    if med_albedo is not None and med_albedo < MIN_MEDIAN_ALBEDO and not args.accept_dark_albedo:
        raise SystemExit(
            f"{site.label}: median albedo {med_albedo:.4f} is below {MIN_MEDIAN_ALBEDO}, darker than any "
            "natural surface here, so the multispectral mosaic is not calibrated reflectance. Apply the "
            "panel calibration (or pass --albedo / --reflectance-scale), or --accept-dark-albedo to keep it."
        )

    delta_t = day.astype("float64") - night.astype("float64")
    ati = rp.compute_ati(day, night, albedo=albedo)
    n_nonpositive = int(np.sum(np.isfinite(day) & np.isfinite(night) & np.isfinite(albedo) & (delta_t <= 0)))
    if not np.isfinite(ati).any():
        raise SystemExit(
            f"{site.label}: no pixel has a day temperature, a night temperature, and an albedo "
            "with night cooler than day. The rasters may not overlap, or the temperatures may be swapped."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    written = {
        "day_C": drone_io.write_geotiff(out_dir / "day_C.tif", day, grid),
        "night_C": drone_io.write_geotiff(out_dir / "night_C.tif", night, grid),
        "delta_t_K": drone_io.write_geotiff(out_dir / "delta_t_K.tif", delta_t, grid),
        "albedo": drone_io.write_geotiff(out_dir / "albedo.tif", albedo, grid),
        "ati": drone_io.write_geotiff(out_dir / "ati.tif", ati, grid),
    }
    write_quicklook(out_dir / "ati.png", site.label, delta_t, albedo, ati)

    albedo_stats = stats(albedo)
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "name": site.code,
        "label": site.label,
        "formula": "ATI = (1 - albedo) / (T_day - T_night)",
        "units": {"temperature": "degrees Celsius", "delta_t": "kelvin", "albedo": "dimensionless",
                  "ati": "1/K"},
        "inputs": {
            "day": str(site.day),
            "night": str(site.night),
            "ms": None if site.ms is None else str(site.ms),
            "albedo": None if site.albedo is None else str(site.albedo),
            "visible": None if site.visible is None else str(site.visible),
        },
        "georeference": "internal GeoTIFF transforms; ArcGIS .aux.xml adjustments not used",
        "registration": None if reg is None else str(reg_path),
        "dark_albedo_accepted": bool(med_albedo is not None and med_albedo < MIN_MEDIAN_ALBEDO),
        "grid": {"width": grid.width, "height": grid.height,
                 "pixel_m": drone_io.grid_pixel_m(grid)},
        "albedo_source": albedo_source,
        "n_albedo_out_of_range": n_bad,
        "n_nonpositive_delta_t": n_nonpositive,
        "stats": {
            "day_C": stats(day),
            "night_C": stats(night),
            "delta_t_K": stats(delta_t),
            "albedo": albedo_stats,
            "ati_per_K": stats(ati),
        },
        "outputs": {key: str(path) for key, path in written.items()},
    }
    summary_path.write_text(json.dumps(report, indent=2))
    def _med(block):
        return block.get("median")

    med_day, med_night = _med(report["stats"]["day_C"]), _med(report["stats"]["night_C"])
    med_dt, med_a = _med(report["stats"]["delta_t_K"]), _med(albedo_stats)
    med_ati = _med(report["stats"]["ati_per_K"])
    if med_ati is None:
        print("  no pixels had a day temperature, a night temperature, and an albedo together")
    else:
        print(f"  day {med_day:.2f} C, night {med_night:.2f} C, dT {med_dt:.2f} K, "
              f"albedo {med_a:.4f}, ATI {med_ati:.4f} 1/K "
              f"over {report['stats']['ati_per_K']['n']} pixels")
    if med_a is not None and med_a < 0.05:
        print(f"  albedo median is {med_a:.4f}. (1 - albedo) is nearly 1, so this ATI is close to 1/dT. "
              "Pass --albedo if you have a calibrated broadband raster.")
    if n_nonpositive:
        print(f"  {n_nonpositive} pixels dropped because night was not cooler than day")
    print(f"  wrote {out_dir}")
    return report


def main(argv=None) -> int:
    args = parse_args(argv)
    bands = parse_bands(args.ms_bands)
    weights = parse_weights(args.albedo_weights, len(bands))
    sites = drone_io.sites_from_args(
        args, required=("day", "night", "albedo_or_ms"), default_all=False,
    )
    for site in sites:
        print(f"\n{site.label} ({site.code})")
        run_site(site, args, bands, weights)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
