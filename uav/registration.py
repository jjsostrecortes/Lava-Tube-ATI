"""
registration.py
---------------
Put every drone layer of a site onto the GPS ground control, so one lon/lat
is one spot on the ground in the day thermal, night thermal, multispectral
and visible rasters alike.

Every layer starts from its own GeoTIFF georeferencing; the ArcGIS
adjustments in the .aux.xml sidecars are not used. Read that way the
layers sit up to ~2 m apart (SB night is 2.3 m off SB day). So:

  1. Visible -> GPS. The checkerboard GCP targets are located in the visible
     mosaic (gcp_targets.py) and the mosaic is translated so that, on
     average, each target centre sits on its surveyed position. With four or
     five GCPs per site and ~0.15 m GPS noise a translation is all the data
     support; the per-GCP residuals are reported.
  2. MS (or a broadband albedo raster), day thermal -> visible. Each layer's
     local offset from the GPS-tied visible mosaic is measured with tile
     phase correlation of edge images (coregistration.py), and a smooth
     correction is fitted: translation, affine, or a 2nd/3rd-order
     polynomial, chosen by spatial block cross-validation so the model only
     gets as flexible as the offsets justify. The correction is applied and
     the offsets are measured again to report what is left.
  3. Night thermal -> registered day thermal, the same way. The day and night
     mosaics share sensor and texture, so matching them directly pins the
     pairing ATI depends on far better than going through the visible
     mosaic twice.

The corrections are saved to outputs/<site>/registration.json and appended
to each layer's georeferencing by load_registered(), which is what
run_drone_ati.py reads through.

    python registration.py --preset SB
    python registration.py --day day.tif --night night.tif --ms ms.tif --visible vis.tif --gcp gcps.csv --name siteA
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import coregistration as coreg
import drone_io
import georef

HERE = Path(__file__).resolve().parent
REGISTRATION_ROOT = HERE / "outputs"
MAX_ORDER = 3
N_BLOCKS = 4
# A more flexible model must beat the next simpler one by this fraction of
# cross-validated RMS to be chosen.
MIN_IMPROVEMENT = 0.05
LAYER_BANDS = {
    "ms": [drone_io.MS_BANDS["G"], drone_io.MS_BANDS["R"]],
    "albedo": [1],
    "day thermal": [1],
    "night thermal": [1],
}


def registration_file(code: str, root: Path = REGISTRATION_ROOT) -> Path:
    return root / code / "registration.json"


def _polys_from_entry(entry: dict) -> list[georef.Polynomial]:
    return [georef.Polynomial(order=c["order"], source_gcps=np.array(c["source_gcps"]),
                              target_gcps=np.array(c["target_gcps"]))
            for c in entry["corrections"]]


def load_registered(code: str, role: str, root: Path = REGISTRATION_ROOT) -> georef.Georef | None:
    """`role`'s georeference with its saved registration appended, if any."""
    path = registration_file(code, root)
    if not path.exists():
        return None
    entry = json.loads(path.read_text())["layers"].get(role)
    if entry is None:
        return None
    g = georef.load_georef(entry["path"])
    g.chain.extend(_polys_from_entry(entry))
    g.notes.append(f"Registered to {entry['reference']} ({path.name}).")
    return g


# ---- model fitting --------------------------------------------------------

def _design(e: np.ndarray, n: np.ndarray, order: int) -> np.ndarray:
    if order == 0:
        return np.ones((e.size, 1))
    return np.stack([e ** (i - j) * n ** j for i in range(order + 1) for j in range(i + 1)], axis=-1)


def fit_offsets(e, n, de, dn, order, iterations=4):
    """Robust least squares of the offset field on local metric coords; returns (coefs, inliers)."""
    keep = np.ones(e.size, bool)
    a = _design(e, n, order)
    for _ in range(iterations):
        ce, *_ = np.linalg.lstsq(a[keep], de[keep], rcond=None)
        cn, *_ = np.linalg.lstsq(a[keep], dn[keep], rcond=None)
        resid = np.hypot(de - a @ ce, dn - a @ cn)
        mad = 1.4826 * np.median(resid[keep]) + 1e-6
        new_keep = resid < max(3 * mad, 0.05)
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    return (ce, cn), keep


def predict(coefs, e, n, order):
    a = _design(e, n, order)
    return a @ coefs[0], a @ coefs[1]


def cross_validate(e, n, de, dn, order) -> float:
    """RMS misfit on held-out spatial blocks (inlier tiles only)."""
    (_, _), keep = fit_offsets(e, n, de, dn, order)
    eb = np.digitize(e, np.quantile(e, np.linspace(0, 1, N_BLOCKS + 1)[1:-1]))
    nb = np.digitize(n, np.quantile(n, np.linspace(0, 1, N_BLOCKS + 1)[1:-1]))
    block = eb * N_BLOCKS + nb
    errs = []
    for b in np.unique(block):
        test = (block == b) & keep
        train = (block != b) & keep
        if test.sum() == 0 or train.sum() < 3 * _design(e[:1], n[:1], order).shape[1]:
            continue
        coefs, _ = fit_offsets(e[train], n[train], de[train], dn[train], order)
        pe, pn = predict(coefs, e[test], n[test], order)
        errs.append(np.hypot(de[test] - pe, dn[test] - pn) ** 2)
    return float(np.sqrt(np.mean(np.concatenate(errs)))) if errs else float("inf")


def choose_order(e, n, de, dn) -> tuple[int, dict]:
    scores = {order: cross_validate(e, n, de, dn, order) for order in range(MAX_ORDER + 1)}
    best = 0
    for order in range(1, MAX_ORDER + 1):
        if scores[order] < scores[best] * (1 - MIN_IMPROVEMENT):
            best = order
    return best, scores


# ---- corrections ----------------------------------------------------------

class LocalFrame:
    """Metric east/north about a lon/lat origin, for fitting offset fields."""

    def __init__(self, lon0: float, lat0: float):
        self.lon0, self.lat0 = lon0, lat0
        self.m_lon = float(georef.degrees_to_metres(1.0, 0.0, lat0))
        self.m_lat = float(georef.degrees_to_metres(0.0, 1.0, lat0))

    def to_en(self, lon, lat):
        return (np.asarray(lon) - self.lon0) * self.m_lon, (np.asarray(lat) - self.lat0) * self.m_lat

    def to_lonlat(self, e, n):
        return self.lon0 + np.asarray(e) / self.m_lon, self.lat0 + np.asarray(n) / self.m_lat


def correction_polynomial(frame: LocalFrame, coefs, order: int, extent_en: tuple) -> dict:
    """
    The map-to-map correction that undoes an offset field.

    Ground at true position P shows up in the layer at P + d(P); the
    correction takes layer coordinates Q = P + d(P) back to P. It is stored
    as control-point pairs on a grid over the layer and fitted (one order up
    from the offset model, at least 1) when loaded.
    """
    e0, n0, e1, n1 = extent_en
    ee, nn = np.meshgrid(np.linspace(e0, e1, 9), np.linspace(n0, n1, 9))
    ee, nn = ee.ravel(), nn.ravel()
    de, dn = predict(coefs, ee, nn, order)
    tgt = np.column_stack(frame.to_lonlat(ee, nn))
    src = np.column_stack(frame.to_lonlat(ee + de, nn + dn))
    return {"order": max(1, order), "source_gcps": src.tolist(), "target_gcps": tgt.tolist()}


def apply_correction(g: georef.Georef, correction: dict) -> georef.Georef:
    g.chain.append(georef.Polynomial(order=correction["order"],
                                     source_gcps=np.array(correction["source_gcps"]),
                                     target_gcps=np.array(correction["target_gcps"])))
    return g


# ---- per-site workflow -----------------------------------------------------

def register_visible(site: drone_io.Site, frame: LocalFrame) -> tuple[dict, georef.Georef]:
    import gcp_targets

    g = georef.load_georef(site.visible)
    found = gcp_targets.locate_targets(site, site.visible, [1, 2, 3], g)
    used = [f for f in found if f["covered"]]
    if len(used) < 2:
        raise SystemExit(f"{site.label}: fewer than two GCP targets found in the visible mosaic.")
    de = np.array([f["target_east_of_gps_m"] for f in used])
    dn = np.array([f["target_north_of_gps_m"] for f in used])
    shift_e, shift_n = float(np.mean(de)), float(np.mean(dn))
    lon = np.array([f["lon"] for f in used])
    lat = np.array([f["lat"] for f in used])
    e, n = frame.to_en(lon, lat)
    extent = (float(e.min()) - 200, float(n.min()) - 200, float(e.max()) + 200, float(n.max()) + 200)
    correction = correction_polynomial(frame, (np.array([shift_e]), np.array([shift_n])), 0, extent)
    apply_correction(g, correction)
    resid = np.hypot(de - shift_e, dn - shift_n)
    entry = {
        "path": str(site.visible),
        "reference": "GPS ground control points",
        "model": "translation",
        "shift_applied_east_m": -shift_e,
        "shift_applied_north_m": -shift_n,
        "gcps": [{"name": f["name"], "covered": f["covered"],
                  **({"target_east_of_gps_m": f["target_east_of_gps_m"],
                      "target_north_of_gps_m": f["target_north_of_gps_m"],
                      "ncc": f["ncc"]} if f["covered"] else {})} for f in found],
        "residual_after_m": {"per_gcp": resid.tolist(), "rms": float(np.sqrt(np.mean(resid ** 2))),
                             "max": float(resid.max())},
        "corrections": [correction],
    }
    print(f"  visible -> GPS : {len(used)} targets, mean offset {np.hypot(shift_e, shift_n) * 100:.1f} cm "
          f"(E {shift_e * 100:+.1f}, N {shift_n * 100:+.1f}); residual RMS "
          f"{entry['residual_after_m']['rms'] * 100:.1f} cm, max {resid.max() * 100:.1f} cm")
    return entry, g


def measure(ref_edges, grid, path, bands, g, frame):
    px_m = drone_io.grid_pixel_m(grid)
    arr = drone_io.read_on_grid(path, bands, grid, use_overviews=True, g=g).mean(axis=0)
    res = coreg.tile_offsets(ref_edges, coreg.edge_image(arr), px_m)
    if not res["n_tiles"]:
        return res, None
    tiles = res["_tiles"]
    lon, lat = grid.transform * (np.array(tiles["col"]), np.array(tiles["row"]))
    e, n = frame.to_en(lon, lat)
    return res, (e, n, np.array(tiles["east"]), np.array(tiles["north"]))


def register_layer(role, path, bands, ref_edges, grid, frame, extent, passes=2,
                   reference="visible mosaic (GPS-tied)"):
    g = georef.load_georef(path)
    corrections, history = [], []
    for k in range(passes):
        res, data = measure(ref_edges, grid, path, bands, g, frame)
        if data is None:
            raise SystemExit(f"{role}: no tiles matched the visible mosaic.")
        e, n, de, dn = data
        order, scores = choose_order(e, n, de, dn)
        coefs, keep = fit_offsets(e, n, de, dn, order)
        pe, pn = predict(coefs, e, n, order)
        history.append({
            "pass": k + 1,
            "n_tiles": int(e.size), "n_inliers": int(keep.sum()),
            "median_offset_m": float(np.hypot(np.median(de[keep]), np.median(dn[keep]))),
            "rms_offset_m": float(np.sqrt(np.mean(de[keep] ** 2 + dn[keep] ** 2))),
            "cv_rms_by_order_m": {str(o): s for o, s in scores.items()},
            "chosen_order": order,
            "max_model_offset_m": float(np.max(np.hypot(pe, pn))),
        })
        print(f"  {role:<14} pass {k + 1}: {keep.sum()}/{e.size} tiles, median offset "
              f"{history[-1]['median_offset_m'] * 100:5.1f} cm, RMS {history[-1]['rms_offset_m'] * 100:5.1f} cm; "
              f"CV RMS by order " + ", ".join(f"{o}:{s * 100:.1f}" for o, s in scores.items())
              + f" cm -> order {order}")
        correction = correction_polynomial(frame, coefs, order, extent)
        apply_correction(g, correction)
        corrections.append(correction)

    res, data = measure(ref_edges, grid, path, bands, g, frame)
    e, n, de, dn = data
    _, keep = fit_offsets(e, n, de, dn, 0)
    after = {
        "n_tiles": int(e.size), "n_inliers": int(keep.sum()),
        "median_east_m": float(np.median(de[keep])), "median_north_m": float(np.median(dn[keep])),
        "median_offset_m": float(np.hypot(np.median(de[keep]), np.median(dn[keep]))),
        "rms_offset_m": float(np.sqrt(np.mean(de[keep] ** 2 + dn[keep] ** 2))),
        "tile_spread_p50_m": res["tile_spread_p50_m"],
    }
    print(f"  {role:<14} after   : median offset {after['median_offset_m'] * 100:5.1f} cm "
          f"(E {after['median_east_m'] * 100:+.1f}, N {after['median_north_m'] * 100:+.1f}), "
          f"tile RMS {after['rms_offset_m'] * 100:.1f} cm")
    entry = {"path": str(path), "reference": reference, "bands_matched": bands,
             "passes": history, "residual_after": after, "corrections": corrections,
             "_tiles_before": None}
    return entry, g, (e, n, de, dn)


def write_figure(code: str, label: str, before: dict, after: dict, references: dict, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    roles = list(after)
    fig, axes = plt.subplots(2, len(roles), figsize=(5.2 * len(roles), 9.5), constrained_layout=True,
                             squeeze=False)
    for j, role in enumerate(roles):
        for i, (title, data) in enumerate((("before", before[role]), ("after", after[role]))):
            e, n, de, dn = data
            ax = axes[i, j]
            mag = np.hypot(de, dn)
            q = ax.quiver(e, n, de, dn, mag, cmap="viridis", angles="xy", scale_units="xy",
                          scale=1 / 20.0, clim=(0, 1.0))
            ax.set_aspect("equal")
            ax.set_title(f"{role} vs {references[role]}, {title}\nmedian |d| {np.median(mag) * 100:.0f} cm "
                         f"(arrows x20)", fontsize=10)
            ax.set_xlabel("east (m)")
            ax.set_ylabel("north (m)")
            fig.colorbar(q, ax=ax, shrink=0.7, label="tile offset (m)")
    fig.suptitle(f"{label}: tile offsets of each layer from its registration reference", fontsize=12)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def run_site(site: drone_io.Site, root: Path) -> dict:
    code = site.code
    print(f"\n{site.label} ({code})")
    full = drone_io.grid_from_raster(site.day)
    n_px = int(max(full.width, full.height) * drone_io.grid_pixel_m(full) / coreg.TARGET_PX_M)
    grid = drone_io.scaled_grid(full, n_px)
    left, bottom, right, top = grid.bounds
    frame = LocalFrame(0.5 * (left + right), 0.5 * (bottom + top))
    e0, n0 = frame.to_en(left, bottom)
    e1, n1 = frame.to_en(right, top)
    extent = (float(e0) - 20, float(n0) - 20, float(e1) + 20, float(n1) + 20)

    layers = {}
    visible_entry, vis_g = register_visible(site, frame)
    layers["visible"] = visible_entry
    vis = drone_io.read_on_grid(site.visible, [1, 2, 3], grid, use_overviews=True, g=vis_g).mean(axis=0)
    ref_edges = coreg.edge_image(vis)

    before, after, references = {}, {}, {}

    def register(role, path, ref, ref_name):
        bands = LAYER_BANDS[role]
        _, data0 = measure(ref, grid, path, bands, georef.load_georef(path), frame)
        entry, g, data1 = register_layer(role, path, bands, ref, grid, frame, extent,
                                         reference=ref_name)
        entry.pop("_tiles_before")
        layers[role] = entry
        before[role], after[role], references[role] = data0, data1, ref_name
        return g

    for role, path in (("ms", site.ms), ("albedo", site.albedo)):
        if path is not None:
            register(role, path, ref_edges, "visible mosaic (GPS-tied)")
    day_g = register("day thermal", site.day, ref_edges, "visible mosaic (GPS-tied)")
    day_edges = coreg.edge_image(drone_io.read_on_grid(site.day, [1], grid, use_overviews=True, g=day_g)[0])
    night_g = register("night thermal", site.night, day_edges, "day thermal (registered)")

    # Final day/night check on the registered pair, the alignment ATI depends on.
    night_arr = drone_io.read_on_grid(site.night, [1], grid, use_overviews=True, g=night_g)[0]
    tt = coreg.tile_offsets(day_edges, coreg.edge_image(night_arr), drone_io.grid_pixel_m(grid))
    thermal_pair = {k: v for k, v in tt.items() if not k.startswith("_")}
    print(f"  night vs day (both registered): median offset {tt['median_offset_m'] * 100:.1f} cm "
          f"(E {tt['median_east_m'] * 100:+.1f}, N {tt['median_north_m'] * 100:+.1f}), "
          f"tile spread p50 {tt['tile_spread_p50_m'] * 100:.1f} cm")

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "site": code,
        "alignment_grid_px_m": drone_io.grid_pixel_m(grid),
        "local_frame_origin_lonlat": [frame.lon0, frame.lat0],
        "georeference_base": "internal GeoTIFF transforms; ArcGIS .aux.xml adjustments not used",
        "layers": layers,
        "check_night_vs_day_after": thermal_pair,
    }
    out = registration_file(code, root)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    write_figure(code, site.label, before, after, references, out.parent / "registration.png")
    print(f"  wrote {out}")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    drone_io.add_raster_arguments(parser)
    parser.add_argument("--out", type=Path, default=REGISTRATION_ROOT)
    args = parser.parse_args(argv)
    required = ("day", "night", "albedo_or_ms", "visible", "gcp_csv")
    for site in drone_io.sites_from_args(args, required):
        run_site(site, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
