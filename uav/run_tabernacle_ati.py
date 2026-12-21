"""
Register the Tabernacle May 9 layers to the day thermal, then compute ATI.

Loc1A has no 15:49 mosaic and Loc1B has no 05:12 mosaic. The afternoon-minus-
pre-dawn pair that contains each named file is:

    Loc1A   day 09-1429 (14:29)   night 09-512 (05:12)
    Loc1B   day 09-1549 (15:49)   night 09-537 (05:37)

There is no checkerboard GCP survey to tie these to GPS, so the day thermal
is the reference and the night thermal and the multispectral mosaic are
shifted onto it. That is the alignment ATI uses. Albedo is the solar-spectrum
mix of the 4-band mosaic with reflectance scale 1: these mosaics were
calibrated to the MAPIR panel, so the 10x Pisgah factor does not apply.

The rasters are the `tabernacle_sites` entries of config.yaml. Run
prepare_inputs.py first; it writes the thermal VRTs this script reads.

    python run_tabernacle_ati.py
    python run_tabernacle_ati.py Loc1A
    python run_tabernacle_ati.py Loc1B
    python run_tabernacle_ati.py --out some/other/folder Loc1A
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import coregistration as coreg
import drone_io
import georef
import registration as regmod
import run_drone_ati

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
OUTPUTS = HERE / "outputs"


def load_sites() -> dict:
    """Day/night thermal VRTs (from prepare_inputs.py) and the multispectral mosaic per site."""
    sites = {}
    for code, spec in (drone_io.load_config().get("tabernacle_sites") or {}).items():
        sites[code] = {
            "label": spec.get("label", code),
            "day": INPUTS / f"{drone_io.config_path(spec['day']).stem}.vrt",
            "night": INPUTS / f"{drone_io.config_path(spec['night']).stem}.vrt",
            "ms": drone_io.config_path(spec["ms"]),
        }
    return sites


def register_to_day(code: str, spec: dict) -> Path:
    day, night, ms = spec["day"], spec["night"], spec["ms"]
    full = drone_io.grid_from_raster(day)
    n_px = int(max(full.width, full.height) * drone_io.grid_pixel_m(full) / coreg.TARGET_PX_M)
    grid = drone_io.scaled_grid(full, max(n_px, 1))
    left, bottom, right, top = grid.bounds
    frame = regmod.LocalFrame(0.5 * (left + right), 0.5 * (bottom + top))
    e0, n0 = frame.to_en(left, bottom)
    e1, n1 = frame.to_en(right, top)
    extent = (float(e0) - 20, float(n0) - 20, float(e1) + 20, float(n1) + 20)
    print(f"  alignment grid {grid.width} x {grid.height} @ {drone_io.grid_pixel_m(grid) * 100:.1f} cm")

    day_g = georef.load_georef(day)
    day_arr = drone_io.read_on_grid(day, [1], grid, use_overviews=True, g=day_g)[0]
    day_edges = coreg.edge_image(day_arr)

    layers = {}
    before, after, references = {}, {}, {}

    def register(role, path, bands):
        print(f"  registering {role}")
        _, data0 = regmod.measure(day_edges, grid, path, bands, georef.load_georef(path), frame)
        entry, _, data1 = regmod.register_layer(
            role, path, bands, day_edges, grid, frame, extent, reference="day thermal",
        )
        entry.pop("_tiles_before", None)
        layers[role] = entry
        if data0 is not None:
            before[role], after[role], references[role] = data0, data1, "day thermal"
        return entry

    register("ms", ms, [drone_io.MS_BANDS["G"], drone_io.MS_BANDS["R"]])
    register("night thermal", night, [1])

    out = OUTPUTS / code / "registration.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "site": code,
        "label": spec["label"],
        "alignment_grid_px_m": drone_io.grid_pixel_m(grid),
        "local_frame_origin_lonlat": [frame.lon0, frame.lat0],
        "georeference_base": "internal GeoTIFF transforms; ArcGIS .aux.xml adjustments not used",
        "reference": "day thermal (no GPS tie; checkerboard GCPs were not surveyed for this pair)",
        "layers": layers,
    }
    out.write_text(json.dumps(report, indent=2))
    if before:
        regmod.write_figure(code, spec["label"], before, after, references, out.parent / "registration.png")
    print(f"  wrote {out}")
    return out


def run_ati(code: str, spec: dict, registration: Path) -> None:
    argv = [
        "--day", str(spec["day"]),
        "--night", str(spec["night"]),
        "--ms", str(spec["ms"]),
        "--name", code,
        "--out", str(OUTPUTS),
        "--reflectance-scale", "1",
        "--registration", str(registration),
    ]
    # The CLI label is the folder name. The registration file carries the times.
    raise_code = run_drone_ati.main(argv)
    if raise_code:
        raise SystemExit(raise_code)


def main(argv: list[str] | None = None) -> int:
    global OUTPUTS
    chosen = list(argv if argv is not None else sys.argv[1:])
    if "--out" in chosen:
        i = chosen.index("--out")
        OUTPUTS = Path(chosen[i + 1])
        del chosen[i:i + 2]
    sites = load_sites()
    if not sites:
        raise SystemExit(f"No tabernacle_sites in {drone_io.config_file()}; copy config.example.yaml first.")
    codes = chosen or list(sites)
    unknown = [c for c in codes if c not in sites]
    if unknown:
        raise SystemExit(f"Unknown site {unknown}. Choose from {', '.join(sites)}.")
    for code in codes:
        spec = sites[code]
        print(f"\n{spec['label']} ({code})")
        for key in ("day", "night", "ms"):
            if not Path(spec[key]).exists():
                raise SystemExit(f"Missing {key}: {spec[key]}")
        registration = register_to_day(code, spec)
        run_ati(code, spec, registration)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
