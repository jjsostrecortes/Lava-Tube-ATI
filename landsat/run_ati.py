"""
run_ati.py
----------
End-to-end driver: Apparent Thermal Inertia over a lat/lon region of
interest from a Landsat 8 day/night Level-1 pair.

    ATI = (1 - albedo) / (LST_day - LST_night)

The thermal side applies the USGS Level-2-equivalent calibration chain to
Level-1 data (there is no Level-2 Surface Temperature product for the
night-time, ascending-node scenes, which is why Level-1 is the starting
point):

    Band 10 DN
      -> TOA spectral radiance          (MTL radiance rescaling)
      -> at-sensor brightness temp      (MTL K1/K2 thermal constants)
      -> land surface temperature       (single-channel algorithm, driven by
                                         ERA5 total column water vapor and a
                                         per-pixel emissivity map)

applied independently to the day and night scenes, since column water vapor
differs between the two overpasses. The albedo side converts the day scene's
OLI bands to TOA reflectance and then to shortwave broadband albedo.

Example
-------
    python run_ati.py --bbox -116.378246 34.744131 -116.36458 34.752722 \\
        --day-dir data/LC08_L1TP_040036_20240824_20240831_02_T1 \\
        --night-dir data/LT09_L1GT_137208_20240824_20240824_02_T2 \\
        --era5 data/era5_watervapor_aug24_pisgah.nc

Albedo, NDVI and emissivity always come from the day scene, so the night
scene may be a TIRS-only (thermal-only) product. The paper's exact commands
are in the repository README.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import raster_pipeline as rp  # noqa: E402
import reflectance as refl  # noqa: E402
import roi as roi_mod  # noqa: E402
import sc_lst  # noqa: E402
import water_vapor as wv  # noqa: E402
from mtl_utils import ALBEDO_BANDS, load_scene_info, scene_files  # noqa: E402

DEFAULT_OUT_ROOT = HERE / "outputs"

# Every raster the run writes, so an existing output folder can be detected
# before any of it is produced.
OUTPUT_LAYERS = (
    "lst_day_K", "lst_night_K", "delta_t_K", "albedo", "emissivity", "ndvi",
    "tcwv_day_gcm2", "tcwv_night_gcm2", "bt_day_K", "bt_night_K", "ati",
)

# Collection 2 product-ID prefixes -> platform/sensor, for the run summary.
SPACECRAFT = {
    "LC08": "Landsat 8 (OLI + TIRS)",
    "LT08": "Landsat 8 (TIRS only)",
    "LC09": "Landsat 9 (OLI-2 + TIRS-2)",
    "LT09": "Landsat 9 (TIRS-2 only)",
}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apparent Thermal Inertia over a lat/lon ROI from a Landsat 8 day/night pair.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        required=True,
        metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"),
        help="Region of interest as a WGS84 lon/lat bounding box.",
    )
    parser.add_argument("--day-dir", type=Path, required=True,
                        help="Unpacked Level-1 directory for the daytime scene.")
    parser.add_argument("--night-dir", type=Path, required=True,
                        help="Unpacked Level-1 directory for the nighttime scene.")
    parser.add_argument("--era5", type=Path, required=True,
                        help="ERA5 total column water vapour (tcwv) NetCDF.")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output directory (default: outputs/<day-date>_<night-date>).")
    parser.add_argument("--validate-st-b10", type=Path, default=None,
                        help="Optional USGS Level-2 ST_B10.TIF for the day scene, "
                             "used to report bias/RMSE/correlation against this retrieval.")
    parser.add_argument("--force", action="store_true",
                        help="Allow writing into an output directory that already "
                             "holds results (off by default, so nothing is overwritten).")
    return parser.parse_args(argv)


def describe(array: np.ndarray) -> dict:
    """Summary statistics over the finite pixels of an array."""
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


def build_reflectance_layers(day_files, day_scene, grid):
    """Day-scene TOA reflectance, NDVI, broadband albedo, and emissivity."""
    sza = refl.solar_zenith_degrees(
        roi_mod.read_on_grid(day_files.solar_zenith, grid, resampling="bilinear")
    )

    reflectances = {}
    for band in ALBEDO_BANDS:
        dn = roi_mod.read_on_grid(day_files.reflective[band], grid, resampling="bilinear")
        reflectances[band] = refl.toa_reflectance(
            dn,
            day_scene.reflectance.mult[band],
            day_scene.reflectance.add[band],
            sza,
        )

    ndvi = refl.ndvi(reflectances[4], reflectances[5])
    albedo = refl.broadband_albedo(reflectances)
    emissivity = refl.emissivity_from_ndvi(ndvi, reflectances[4], reflectances[7])
    return sza, reflectances, ndvi, albedo, emissivity


def write_quicklook(path: Path, layers: dict) -> Path:
    """2x3 panel PNG overview of the main output layers."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("Day LST (C)", layers["lst_day_c"], "inferno", None),
        ("Night LST (C)", layers["lst_night_c"], "inferno", None),
        ("Diurnal amplitude (K)", layers["delta_t"], "magma", None),
        ("Broadband albedo", layers["albedo"], "cividis", None),
        ("Emissivity (band 10)", layers["emissivity"], "viridis", None),
        ("ATI (1-a)/dT  [1/K]", layers["ati"], "turbo", (2, 98)),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    for ax, (title, data, cmap, stretch) in zip(axes.ravel(), panels):
        finite = data[np.isfinite(data)]
        if finite.size and stretch:
            vmin, vmax = np.percentile(finite, stretch)
        elif finite.size:
            vmin, vmax = float(np.min(finite)), float(np.max(finite))
        else:
            vmin = vmax = None
        image = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(image, ax=ax, shrink=0.85)

    fig.suptitle(layers["title"], fontsize=13)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    args = parse_args(argv)
    bbox = tuple(args.bbox)

    # Albedo/NDVI/emissivity come from the day scene, so only it needs the
    # reflective bands; the night scene may be a thermal-only product.
    day_files = scene_files(args.day_dir, require_reflective=True)
    night_files = scene_files(args.night_dir)
    day_scene = load_scene_info(day_files.mtl)
    night_scene = load_scene_info(night_files.mtl)

    if not Path(args.era5).exists():
        raise FileNotFoundError(f"ERA5 file not found: {args.era5}")

    out_dir = args.out or (
        DEFAULT_OUT_ROOT
        / f"{day_scene.acquired_utc:%Y%m%d}_{night_scene.acquired_utc:%Y%m%d}"
    )
    out_dir = Path(out_dir)
    existing = [
        name for name in (*(f"{n}.tif" for n in OUTPUT_LAYERS), "summary.json", "quicklook.png")
        if (out_dir / name).exists()
    ]
    if existing and not args.force:
        raise SystemExit(
            f"{out_dir} already holds {len(existing)} output file(s) "
            f"(e.g. {existing[0]}). Pass --out with a new directory, or --force "
            f"to overwrite."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    interval_h = (
        day_scene.acquired_utc - night_scene.acquired_utc
    ).total_seconds() / 3600.0

    print(f"Day scene   : {day_scene.product_id}  ({day_scene.acquired_utc:%Y-%m-%d %H:%M:%S} UTC)")
    print(f"Night scene : {night_scene.product_id}  ({night_scene.acquired_utc:%Y-%m-%d %H:%M:%S} UTC)")
    print(f"Separation  : {abs(interval_h):.2f} h "
          f"({'night precedes day' if interval_h > 0 else 'day precedes night'})")
    print(f"ROI bbox    : {bbox}")

    # ---- ROI grid, defined by the day scene's Band 10 pixel grid ----------
    grid = roi_mod.roi_grid_from_bbox(day_files.band10, bbox)
    px, py = grid.pixel_size
    print(f"ROI grid    : {grid.width} x {grid.height} px @ {px:g} m, {grid.crs}")

    # ---- Reflective bands: albedo + emissivity (day scene only) ----------
    sza, reflectances, ndvi, albedo, emissivity = build_reflectance_layers(
        day_files, day_scene, grid
    )

    # ---- ERA5 water vapor, interpolated onto the ROI pixels --------------
    lons, lats = grid.pixel_centers_lonlat()
    tcwv_day, wv_day_meta = wv.tcwv_on_grid(args.era5, day_scene.acquired_utc, lons, lats)
    tcwv_night, wv_night_meta = wv.tcwv_on_grid(args.era5, night_scene.acquired_utc, lons, lats)

    for label, meta in (("day", wv_day_meta), ("night", wv_night_meta)):
        w_gcm2 = meta["tcwv_kgm2_mean"] * 0.1
        print(f"ERA5 {label:<5}  : step {meta['era5_step_utc']} ({meta['era5_step_selection']}), "
              f"mean {meta['tcwv_kgm2_mean']:.2f} kg/m^2 = {w_gcm2:.3f} g/cm^2")
        low, high = sc_lst.W_VALID_RANGE_GCM2
        if not low <= w_gcm2 <= high:
            print(f"  WARNING: outside the {low}-{high} g/cm^2 range the psi fit was "
                  f"characterized over; LST may be biased.")

    # ---- Single-channel LST for both scenes ------------------------------
    day_lst = rp.compute_scene_lst(
        day_scene, day_files.band10, grid, tcwv_day, emissivity, wv_day_meta
    )
    night_lst = rp.compute_scene_lst(
        night_scene, night_files.band10, grid, tcwv_night, emissivity, wv_night_meta
    )

    # ---- Quality masking --------------------------------------------------
    day_qa = roi_mod.read_bitmask_on_grid(day_files.qa_pixel, grid)
    night_qa = roi_mod.read_bitmask_on_grid(night_files.qa_pixel, grid)
    day_ok = rp.quality_mask(day_qa)
    night_ok = rp.quality_mask(night_qa)
    valid = (
        day_ok
        & night_ok
        & np.isfinite(day_lst.lst_kelvin)
        & np.isfinite(night_lst.lst_kelvin)
        & np.isfinite(albedo)
        & np.isfinite(emissivity)
    )
    total = valid.size
    print(f"Valid pixels: {valid.sum()} / {total} ({100.0 * valid.sum() / total:.1f}%) "
          f"[day QA {100.0 * day_ok.mean():.1f}%, night QA {100.0 * night_ok.mean():.1f}%]")

    def masked(array):
        return np.where(valid, array, np.nan)

    lst_day = masked(day_lst.lst_kelvin)
    lst_night = masked(night_lst.lst_kelvin)
    delta_t = lst_day - lst_night
    ati = rp.compute_ati(lst_day, lst_night, albedo=masked(albedo))

    # ---- Outputs ----------------------------------------------------------
    layers = {
        "lst_day_K": lst_day,
        "lst_night_K": lst_night,
        "delta_t_K": delta_t,
        "albedo": masked(albedo),
        "emissivity": masked(emissivity),
        "ndvi": masked(ndvi),
        "tcwv_day_gcm2": masked(day_lst.water_vapor_gcm2),
        "tcwv_night_gcm2": masked(night_lst.water_vapor_gcm2),
        "bt_day_K": masked(day_lst.brightness_temp),
        "bt_night_K": masked(night_lst.brightness_temp),
        "ati": ati,
    }
    for name, array in layers.items():
        rp.write_geotiff(out_dir / f"{name}.tif", array, grid)

    validation = None
    if args.validate_st_b10:
        validation = rp.validate_against_st_b10(lst_day, args.validate_st_b10, grid)
        print(f"\nValidation vs official L2 ST_B10 ({args.validate_st_b10.name}):")
        print(f"  n = {validation['n_pixels']}, bias = {validation['bias_K']:.3f} K, "
              f"RMSE = {validation['rmse_K']:.3f} K, r = {validation['correlation']:.4f}")

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "roi_bbox_lonlat": list(bbox),
        "grid": {
            "crs": str(grid.crs),
            "width": grid.width,
            "height": grid.height,
            "pixel_size_m": list(grid.pixel_size),
            "bounds_projected": list(grid.bounds),
        },
        "day_night_separation_hours": abs(interval_h),
        "scenes": {
            role: {
                "product_id": scene.product_id,
                "spacecraft": SPACECRAFT.get(scene.product_id[:4], scene.product_id[:4]),
                "acquired_utc": scene.acquired_utc.isoformat(),
                "wrs_path_row": [scene.path, scene.row],
                "sun_elevation_deg": scene.sun_elevation,
                "scene_cloud_cover_pct": scene.cloud_cover,
                "band10": {
                    "radiance_mult": scene.band10.radiance_mult,
                    "radiance_add": scene.band10.radiance_add,
                    "k1": scene.band10.k1,
                    "k2": scene.band10.k2,
                },
            }
            for role, scene in (("day", day_scene), ("night", night_scene))
        },
        "water_vapor": {"day": wv_day_meta, "night": wv_night_meta},
        "algorithm": {
            "lst": "single-channel (Jimenez-Munoz et al. 2014), USGS L2-equivalent",
            "psi_coefficients": {
                "psi1": list(sc_lst.COEFF_PSI1),
                "psi2": list(sc_lst.COEFF_PSI2),
                "psi3": list(sc_lst.COEFF_PSI3),
            },
            "b_gamma_K": sc_lst.B_GAMMA_BAND10,
            "emissivity": (
                "NDVI threshold method (Sobrino et al. 2008), TIRS band 10 endmembers; "
                f"the water endmember also requires SWIR2 < {refl.WATER_SWIR2_MAX} so dark "
                "basalt with slightly negative NDVI is treated as rock, not water"
            ),
            "albedo": "Liang (2001) narrow-to-broadband from OLI B2/B4/B5/B6/B7",
            "ati": "(1 - albedo) / (LST_day - LST_night)",
            "qa_rejected_bits": list(rp.QA_REJECT),
            "notes": [
                note
                for note in (
                    "Radiance rescaling and K1/K2 are taken from each scene's own MTL, "
                    "so the night retrieval uses its own platform's calibration.",
                    (
                        "The psi1/psi2/psi3 atmospheric functions and b_gamma are the "
                        "published Landsat 8 TIRS band 10 values; they are applied to the "
                        "Landsat 9 TIRS-2 band 10 night scene as well, whose band 10 "
                        "spectral response is near-identical by design."
                        if day_scene.product_id[:4] != night_scene.product_id[:4]
                        else None
                    ),
                    (
                        "The night scene is a thermal-only product, so albedo, NDVI, and "
                        "emissivity are the day scene's, reprojected onto the shared ROI grid."
                        if not night_files.has_reflective
                        else None
                    ),
                )
                if note
            ],
        },
        "masking": {
            "total_pixels": int(total),
            "valid_pixels": int(valid.sum()),
            "valid_fraction": float(valid.mean()),
            "day_qa_pass_fraction": float(day_ok.mean()),
            "night_qa_pass_fraction": float(night_ok.mean()),
        },
        "statistics": {name: describe(array) for name, array in layers.items()},
        "validation_vs_st_b10": validation,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    quicklook = write_quicklook(
        out_dir / "quicklook.png",
        {
            "lst_day_c": lst_day - 273.15,
            "lst_night_c": lst_night - 273.15,
            "delta_t": delta_t,
            "albedo": masked(albedo),
            "emissivity": masked(emissivity),
            "ati": ati,
            "title": f"ATI  {day_scene.product_id}  /  {night_scene.product_id}\nROI {bbox}",
        },
    )

    # ---- Console report ---------------------------------------------------
    print("\nLayer statistics (valid pixels only)")
    for name in ("lst_day_K", "lst_night_K", "delta_t_K", "albedo", "emissivity", "ndvi", "ati"):
        s = summary["statistics"][name]
        if not s["n_valid"]:
            print(f"  {name:<16}: no valid pixels")
            continue
        print(f"  {name:<16}: min {s['min']:10.4f}  median {s['median']:10.4f}  "
              f"mean {s['mean']:10.4f}  max {s['max']:10.4f}")

    print(f"\nWrote {len(layers)} GeoTIFFs + summary.json + {quicklook.name} to")
    print(f"  {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
