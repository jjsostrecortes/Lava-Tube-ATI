"""
gcp_chips.py
------------
Visual check of absolute registration: every layer cut out around every
ground control point, with a crosshair on the surveyed GPS position. If a
layer is tied to the GPS, the GCP target sits under the crosshair.

    python gcp_chips.py --preset SB
    python gcp_chips.py --preset SB --registered
    python gcp_chips.py --visible vis.tif --ms ms.tif --day day.tif --night night.tif --gcp gcps.csv --name siteA

Writes outputs/<site>/gcp_chips[_registered].png beside this script.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from affine import Affine

import drone_io
import georef
import points
import registration

HERE = Path(__file__).resolve().parent
HALF_WIDTH_M = 2.5
CHIP_PX_M = 0.02


def chip_grid(lon: float, lat: float, half_width_m: float = HALF_WIDTH_M,
              px_m: float = CHIP_PX_M) -> drone_io.roi_mod.RoiGrid:
    m_lat = float(georef.degrees_to_metres(0.0, 1.0, lat))
    m_lon = float(georef.degrees_to_metres(1.0, 0.0, lat))
    n = int(round(2 * half_width_m / px_m))
    dx, dy = px_m / m_lon, px_m / m_lat
    left, top = lon - half_width_m / m_lon, lat + half_width_m / m_lat
    return drone_io.roi_mod.RoiGrid(
        crs=georef.WGS84, transform=Affine(dx, 0, left, 0, -dy, top), width=n, height=n,
        bbox_lonlat=(left, top - n * dy, left + n * dx, top))


def stretch(arr: np.ndarray, lo=2, hi=98) -> np.ndarray:
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros(arr.shape)
    a, b = np.percentile(finite, [lo, hi])
    return np.clip((arr - a) / (b - a + 1e-12), 0, 1)


def layer_specs(site: drone_io.Site, use_registration: bool, reg_root: Path) -> list:
    ms_bands = [drone_io.MS_BANDS[b] for b in ("NIR", "R", "G")]
    specs = []
    if site.visible is not None:
        specs.append(("visible", site.visible, [1, 2, 3], georef.load_georef(site.visible)))
    if site.ms is not None:
        specs.append(("MS (NIR-R-G)", site.ms, ms_bands, georef.load_georef(site.ms)))
    for role, path in (("day thermal", site.day), ("night thermal", site.night)):
        if path is None:
            continue
        g = registration.load_registered(site.code, role, reg_root) if use_registration else None
        specs.append((role, path, [1], g or georef.load_georef(path)))
    return specs


def render(site: drone_io.Site, out_root: Path, use_registration: bool, half_width_m: float = HALF_WIDTH_M,
           px_m: float = CHIP_PX_M, layers: list[str] | None = None, tag: str = "") -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    code = site.code
    gcps = points.load_gcps(site.gcp_csv)
    specs = [s for s in layer_specs(site, use_registration, out_root) if not layers or s[0] in layers]
    size = 3.1 if half_width_m >= 2 else 4.2
    fig, axes = plt.subplots(len(gcps), len(specs), figsize=(size * len(specs), size * len(gcps)),
                             constrained_layout=True, squeeze=False)
    for i, p in enumerate(gcps):
        grid = chip_grid(p.lon, p.lat, half_width_m, px_m)
        for j, (name, path, bands, g) in enumerate(specs):
            arr = drone_io.read_on_grid(path, bands, grid, use_overviews=True, g=g)
            if len(bands) == 3:
                img = np.dstack([stretch(b) for b in arr])
                img[~np.isfinite(arr).all(axis=0)] = 1.0
                axes[i, j].imshow(img, interpolation="nearest")
            else:
                axes[i, j].imshow(stretch(arr[0]), cmap="inferno", interpolation="nearest")
            c = grid.width / 2
            for r_m in (0.25, 0.5):
                axes[i, j].add_patch(plt.Circle((c, c), r_m / px_m, fill=False, color="cyan",
                                                lw=0.7, ls=":" if r_m > 0.3 else "-"))
            axes[i, j].axhline(c, color="cyan", lw=0.5)
            axes[i, j].axvline(c, color="cyan", lw=0.5)
            if half_width_m < 2:
                ticks = c + np.arange(-math.floor(half_width_m / 0.1), math.floor(half_width_m / 0.1) + 1) * 0.1 / px_m
                labels = [f"{(t - c) * px_m:+.1f}" if k % 5 == 0 else "" for k, t in
                          enumerate(ticks, start=-math.floor(half_width_m / 0.1))]
                axes[i, j].set_xticks(ticks, labels, fontsize=7)
                axes[i, j].set_yticks(ticks, labels[::-1], fontsize=7)
                axes[i, j].grid(True, color="yellow", lw=0.3, alpha=0.6)
            else:
                axes[i, j].set_xticks([])
                axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(name, fontsize=11)
        axes[i, 0].set_ylabel(f"{p.name}\nH_RMS {p.attributes['h_rms_m']:.2f} m", fontsize=10)
    kind = "thermal registered" if use_registration else "internal GeoTIFF georeferencing"
    fig.suptitle(f"{site.label}: GCPs, {2 * half_width_m:g} m chips, crosshair = GPS position "
                 f"(circles 25 / 50 cm) - {kind}", fontsize=12)
    out = out_root / code / f"gcp_chips{'_registered' if use_registration else ''}{tag}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"Wrote {out}")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    drone_io.add_raster_arguments(parser)
    parser.add_argument("--registered", action="store_true")
    parser.add_argument("--zoom", action="store_true",
                        help="3 m chips at 1 cm with a 10 cm grid, for reading target offsets.")
    parser.add_argument("--layer", action="append", help="Only these layers (by title).")
    parser.add_argument("--out", type=Path, default=HERE / "outputs")
    args = parser.parse_args(argv)
    for site in drone_io.sites_from_args(args, ("visible", "gcp_csv")):
        if args.zoom:
            render(site, args.out, args.registered, half_width_m=1.5, px_m=0.01,
                   layers=args.layer, tag="_zoom")
        else:
            render(site, args.out, args.registered, layers=args.layer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
