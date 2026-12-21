"""
gcp_targets.py
--------------
Locate the checkerboard ground-control targets in an orthomosaic.

The targets are ~45 cm squares split into four quadrants, black and white
on the diagonals, with a digit printed in one white quadrant. They are
found by normalized cross-correlation against a 2 x 2 checker template over
a range of rotations and sizes; the template covers the whole target, so
the digit only dents the match rather than moving it. The best match within
the search radius of the GPS position is the target centre, refined to
sub-pixel with a parabolic fit.

    python gcp_targets.py --preset SB
    python gcp_targets.py --visible vis.tif --gcp gcps.csv --name siteA
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage

import drone_io
import gcp_chips
import georef
import points

HERE = Path(__file__).resolve().parent
SEARCH_RADIUS_M = 1.2
CHIP_PX_M = 0.01
SIDES_M = (0.40, 0.45, 0.50)
N_ANGLES = 18


def checker_template(side_px: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """Zero-mean +/-1 2x2 checker rotated by `theta`, and its square support."""
    n = int(math.ceil(side_px * 1.5)) | 1
    yy, xx = np.mgrid[0:n, 0:n] - n // 2
    u = xx * math.cos(theta) + yy * math.sin(theta)
    v = -xx * math.sin(theta) + yy * math.cos(theta)
    half = side_px / 2
    support = (np.abs(u) <= half) & (np.abs(v) <= half)
    template = np.where(support, np.sign(u) * np.sign(v), 0.0)
    template[support] -= template[support].mean()
    return template, support.astype("float64")


def ncc_response(lum: np.ndarray, px_m: float) -> np.ndarray:
    from scipy.signal import fftconvolve

    img = np.nan_to_num(lum, nan=float(np.nanmedian(lum)))
    img = ndimage.gaussian_filter(img, 0.8)
    best = np.full(img.shape, -np.inf)
    for side_m in SIDES_M:
        side = int(round(side_m / px_m))
        for theta in np.linspace(0, math.pi / 2, N_ANGLES, endpoint=False):
            t, s = checker_template(side, theta)
            n = s.sum()
            num = fftconvolve(img, t[::-1, ::-1], mode="same")
            s1 = fftconvolve(img, s[::-1, ::-1], mode="same")
            s2 = fftconvolve(img ** 2, s[::-1, ::-1], mode="same")
            var = np.clip(s2 - s1 ** 2 / n, 1e-9, None)
            ncc = np.abs(num) / (np.sqrt(var) * np.sqrt((t ** 2).sum()))
            best = np.maximum(best, ncc)
    return best


def detect(lum: np.ndarray, px_m: float) -> tuple[float, float, float]:
    """(d_east_m, d_north_m, ncc) of the target centre from the chip centre."""
    resp = ncc_response(lum, px_m)
    h, w = resp.shape
    rr, cc = np.mgrid[0:h, 0:w]
    resp[np.hypot(rr - h / 2, cc - w / 2) * px_m > SEARCH_RADIUS_M] = -np.inf
    # The white quadrants are printed paper, brighter than any rock nearby.
    img = np.nan_to_num(lum, nan=float(np.nanmedian(lum)))
    near_white = ndimage.maximum_filter(img, size=int(round(0.2 / px_m))) >= np.percentile(img, 99.5)
    resp[~near_white] = -np.inf
    r, c = np.unravel_index(np.argmax(resp), resp.shape)

    def refine(m1, p0, p1):
        denom = m1 - 2 * p0 + p1
        return 0.0 if not np.isfinite(denom) or denom == 0 else 0.5 * (m1 - p1) / denom

    rf = r + refine(resp[r - 1, c], resp[r, c], resp[r + 1, c])
    cf = c + refine(resp[r, c - 1], resp[r, c], resp[r, c + 1])
    return ((cf + 0.5 - w / 2) * px_m, -(rf + 0.5 - h / 2) * px_m, float(resp[r, c]))


def locate_targets(site: drone_io.Site, path: Path, bands: list[int], g: georef.Georef) -> list[dict]:
    found = []
    for p in points.load_gcps(site.gcp_csv):
        grid = gcp_chips.chip_grid(p.lon, p.lat, SEARCH_RADIUS_M + 0.3, CHIP_PX_M)
        arr = drone_io.read_on_grid(path, bands, grid, use_overviews=True, g=g)
        lum = arr.mean(axis=0)
        if np.isfinite(lum).mean() < 0.8:
            found.append({"name": p.name, "lon": p.lon, "lat": p.lat, "covered": False})
            continue
        de, dn, contrast = detect(lum, CHIP_PX_M)
        found.append({"name": p.name, "lon": p.lon, "lat": p.lat, "covered": True,
                      "target_east_of_gps_m": de, "target_north_of_gps_m": dn,
                      "ncc": contrast, "chip": lum})
    return found


def overlay(site: drone_io.Site, found: list[dict], title: str, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = [f for f in found if f["covered"]]
    fig, axes = plt.subplots(1, len(shown), figsize=(3.6 * len(shown), 3.9), constrained_layout=True,
                             squeeze=False)
    for ax, f in zip(axes[0], shown):
        lum = f["chip"]
        n = lum.shape[0]
        ax.imshow(gcp_chips.stretch(lum), cmap="gray", interpolation="nearest")
        c = n / 2
        ax.plot([c], [c], "c+", ms=14, mew=1.5, label="GPS")
        tx = c + f["target_east_of_gps_m"] / CHIP_PX_M
        ty = c - f["target_north_of_gps_m"] / CHIP_PX_M
        ax.plot([tx], [ty], "rx", ms=12, mew=1.5, label="target centre")
        ax.set_title(f"{f['name']}: dE {f['target_east_of_gps_m'] * 100:+.0f} cm, "
                     f"dN {f['target_north_of_gps_m'] * 100:+.0f} cm", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0, 0].legend(fontsize=8, loc="lower left")
    fig.suptitle(title, fontsize=11)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    drone_io.add_raster_arguments(parser)
    parser.add_argument("--out", type=Path, default=HERE / "outputs")
    args = parser.parse_args(argv)
    for site in drone_io.sites_from_args(args, ("visible", "gcp_csv")):
        code = site.code
        found = locate_targets(site, site.visible, [1, 2, 3], georef.load_georef(site.visible))
        for f in found:
            if f["covered"]:
                print(f"{code} {f['name']}: target {f['target_east_of_gps_m'] * 100:+6.1f} cm E, "
                      f"{f['target_north_of_gps_m'] * 100:+6.1f} cm N of GPS (NCC {f['ncc']:.2f})")
            else:
                print(f"{code} {f['name']}: outside the mosaic")
        overlay(site, found, f"{site.label}: detected GCP targets in the visible mosaic",
                args.out / code / "gcp_targets_visible.png")
        (args.out / code / "gcp_targets_visible.json").write_text(json.dumps(
            [{k: v for k, v in f.items() if k != "chip"} for f in found], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
