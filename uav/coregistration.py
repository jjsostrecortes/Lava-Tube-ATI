"""
coregistration.py
-----------------
Measure how well the drone layers line up on the ground, so "the same GPS
point is the same pixel in every raster" is checked rather than assumed.

Each layer is put on a ~10 cm version of the site grid, reduced to edge
strength (gradient magnitude of a lightly smoothed image, which is
comparable across thermal, multispectral and visible even where the
contrast reverses), and cut into tiles. Phase correlation between matching
tiles gives the local offset of the layer relative to the reference; the
median over tiles is the bulk misregistration and the spread shows whether
there is rotation or warping on top of it.

    python coregistration.py                # both presets, report only
    python coregistration.py --preset GC
    python coregistration.py --day day.tif --night night.tif --ms ms.tif --visible vis.tif --name siteA

Writes outputs/<site>/coregistration.json beside this script.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import ndimage

import drone_io
import georef

HERE = Path(__file__).resolve().parent
TILE = 128
MIN_VALID = 0.9
MIN_PEAK = 0.04
TARGET_PX_M = 0.10


def edge_image(arr: np.ndarray) -> np.ndarray:
    """Gradient magnitude, standardised; NaN where the input was NaN."""
    valid = np.isfinite(arr)
    filled = np.where(valid, arr, np.nanmedian(arr) if valid.any() else 0.0)
    smooth = ndimage.gaussian_filter(filled.astype("float64"), 1.0)
    mag = np.hypot(ndimage.sobel(smooth, 0), ndimage.sobel(smooth, 1))
    mag[~ndimage.binary_erosion(valid, iterations=3)] = np.nan
    finite = mag[np.isfinite(mag)]
    if finite.size:
        mag = (mag - np.median(finite)) / (np.percentile(finite, 90) - np.percentile(finite, 10) + 1e-12)
    return mag


def phase_shift(ref: np.ndarray, mov: np.ndarray) -> tuple[float, float, float]:
    """
    (d_row, d_col, peak) such that `mov` shows the ground of `ref` displaced
    by (d_row, d_col) pixels, with sub-pixel parabolic refinement.
    """
    win = np.outer(np.hanning(ref.shape[0]), np.hanning(ref.shape[1]))
    a = np.nan_to_num(ref - np.nanmean(ref)) * win
    b = np.nan_to_num(mov - np.nanmean(mov)) * win
    cross = np.fft.fft2(b) * np.conj(np.fft.fft2(a))
    cross /= np.abs(cross) + 1e-12
    corr = np.fft.ifft2(cross).real
    r, c = np.unravel_index(np.argmax(corr), corr.shape)
    peak = float(corr[r, c])

    def refine(m1, p0, p1):
        denom = m1 - 2 * p0 + p1
        return 0.0 if denom == 0 else 0.5 * (m1 - p1) / denom

    n0, n1 = corr.shape
    dr = r + refine(corr[(r - 1) % n0, c], corr[r, c], corr[(r + 1) % n0, c])
    dc = c + refine(corr[r, (c - 1) % n1], corr[r, c], corr[r, (c + 1) % n1])
    if dr > n0 / 2:
        dr -= n0
    if dc > n1 / 2:
        dc -= n1
    return float(dr), float(dc), peak


def tile_offsets(ref_edges: np.ndarray, mov_edges: np.ndarray, px_m: float) -> dict:
    rows, cols, east, north, peaks = [], [], [], [], []
    h, w = ref_edges.shape
    for r0 in range(0, h - TILE + 1, TILE // 2):
        for c0 in range(0, w - TILE + 1, TILE // 2):
            a = ref_edges[r0:r0 + TILE, c0:c0 + TILE]
            b = mov_edges[r0:r0 + TILE, c0:c0 + TILE]
            if np.isfinite(a).mean() < MIN_VALID or np.isfinite(b).mean() < MIN_VALID:
                continue
            dr, dc, peak = phase_shift(a, b)
            if peak < MIN_PEAK:
                continue
            rows.append(r0 + TILE / 2)
            cols.append(c0 + TILE / 2)
            east.append(dc * px_m)
            north.append(-dr * px_m)
            peaks.append(peak)
    east, north = np.array(east), np.array(north)
    if east.size == 0:
        return {"n_tiles": 0}
    med_e, med_n = float(np.median(east)), float(np.median(north))
    spread = np.hypot(east - med_e, north - med_n)
    result = {
        "n_tiles": int(east.size),
        "median_east_m": med_e,
        "median_north_m": med_n,
        "median_offset_m": float(np.hypot(med_e, med_n)),
        "tile_spread_p50_m": float(np.median(spread)),
        "tile_spread_p90_m": float(np.percentile(spread, 90)),
        "median_peak": float(np.median(peaks)),
        "_tiles": {"row": rows, "col": cols, "east": east.tolist(), "north": north.tolist()},
    }
    return result


def layer_candidates(site: drone_io.Site) -> dict:
    """
    Layers to test, as (path, bands, Georef): the internal georeference the
    pipeline uses, plus the ArcGIS-adjusted versions for comparison only.
    """
    layers = {
        "night thermal": (site.night, [1], georef.load_georef(site.night)),
        "MS NIR": (site.ms, [drone_io.MS_BANDS["NIR"]], georef.load_georef(site.ms)),
        "visible": (site.visible, [1, 2, 3], georef.load_georef(site.visible)),
    }
    for name, path, bands in (("night thermal", site.night, [1]),
                              ("MS NIR", site.ms, [drone_io.MS_BANDS["NIR"]]),
                              ("visible", site.visible, [1, 2, 3])):
        arcgis = georef.load_georef(path, apply_xform=True)
        if arcgis.chain:
            layers[f"{name} (ArcGIS .aux.xml adjustment, comparison only)"] = (path, bands, arcgis)
        world = path.with_suffix(".tfwx")
        if world.exists():
            layers[f"{name} (.tfwx world file, comparison only)"] = (
                path, bands, georef.load_georef(path, base_world_file=world))
    return layers


def run_site(site: drone_io.Site, out_root: Path) -> dict:
    code = site.code
    full = drone_io.grid_from_raster(site.day)
    grid = drone_io.scaled_grid(full, int(max(full.width, full.height) * drone_io.grid_pixel_m(full) / TARGET_PX_M))
    px_m = drone_io.grid_pixel_m(grid)
    print(f"\n{site.label}: alignment grid {grid.width} x {grid.height} @ {px_m * 100:.1f} cm")

    reference = {"day thermal": drone_io.read_on_grid(site.day, [1], grid, use_overviews=True)[0]}
    vis = drone_io.read_on_grid(site.visible, [1, 2, 3], grid, use_overviews=True).mean(axis=0)
    reference["visible"] = vis
    ref_edges = {k: edge_image(v) for k, v in reference.items()}

    results = {}
    for name, (path, bands, g) in layer_candidates(site).items():
        arr = drone_io.read_on_grid(path, bands, grid, use_overviews=True, g=g).mean(axis=0)
        edges = edge_image(arr)
        results[name] = {}
        for ref_name, ref_e in ref_edges.items():
            if ref_name == name:
                continue
            res = tile_offsets(ref_e, edges, px_m)
            results[name][ref_name] = res
            if res["n_tiles"]:
                print(f"  {name:<46} vs {ref_name:<28}: east {res['median_east_m'] * 100:+6.1f} cm, "
                      f"north {res['median_north_m'] * 100:+6.1f} cm  "
                      f"(|d| {res['median_offset_m'] * 100:5.1f} cm, spread p50 "
                      f"{res['tile_spread_p50_m'] * 100:4.1f} / p90 {res['tile_spread_p90_m'] * 100:5.1f} cm, "
                      f"{res['n_tiles']} tiles, peak {res['median_peak']:.2f})")
            else:
                print(f"  {name:<46} vs {ref_name:<28}: no usable tiles")

    out_dir = out_root / code
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "site": code,
        "alignment_grid_px_m": px_m,
        "method": ("tile phase correlation of gradient-magnitude images, "
                   f"{TILE}-px tiles at 50% overlap, peak >= {MIN_PEAK}"),
        "sign_convention": "offset of the layer's ground features relative to the reference (east/north positive)",
        "results": {k: {r: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                        for r, v in d.items()} for k, d in results.items()},
    }
    (out_dir / "coregistration.json").write_text(json.dumps(report, indent=2))
    return results


def self_test() -> None:
    rng = np.random.default_rng(1)
    img = ndimage.gaussian_filter(rng.normal(size=(TILE, TILE)), 2)
    moved = ndimage.shift(img, (2.3, -1.6), order=3, mode="wrap")
    dr, dc, _ = phase_shift(img, moved)
    assert abs(dr - 2.3) < 0.2 and abs(dc + 1.6) < 0.2, (dr, dc)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    drone_io.add_raster_arguments(parser)
    parser.add_argument("--out", type=Path, default=HERE / "outputs")
    args = parser.parse_args(argv)
    self_test()
    required = ("day", "night", "ms", "visible")
    for site in drone_io.sites_from_args(args, required):
        run_site(site, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
