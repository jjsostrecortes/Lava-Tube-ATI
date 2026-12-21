"""
drone_io.py
-----------
Raster I/O for the drone ATI pipeline, and the list of rasters a run uses.

A run is one set of rasters: a daytime thermal mosaic, a nighttime thermal
mosaic, and either a broadband albedo mosaic or a multispectral mosaic to
combine into albedo (solar-spectrum weighted sum). A visible mosaic and a ground-control CSV are only
needed for registration. Pass them on the command line, or start from a
named preset and replace whichever layers differ. Presets are the
`uav_sites` entries of config.yaml at the repository root (copy
config.example.yaml); set LAVA_TUBE_ATI_CONFIG to use a file elsewhere.

Every layer is put on one grid: the day thermal orthomosaic's own pixel
grid, the drone counterpart of the day scene's Band 10 grid that
landsat/roi.py builds the Landsat ROI on. The day temperatures are
therefore read without resampling; the night mosaic, the multispectral
mosaic, and the visible orthomosaic are warped onto that grid through their
own GeoTIFF georeferencing (georef.py) plus the corrections registration.py
fits, so a lon/lat lands on the same pixel in every output. ArcGIS .aux.xml
adjustments are not used.

Needs `rasterio` and `pyyaml`.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import Window

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
LANDSAT_PIPELINE = REPO / "landsat"
if str(LANDSAT_PIPELINE) not in sys.path:
    sys.path.insert(0, str(LANDSAT_PIPELINE))

import roi as roi_mod  # noqa: E402

import georef  # noqa: E402

# Band order of the Metashape multispectral exports (DJI Mavic 3M: G, R, RE,
# NIR), which is B1..B4 of the solar-spectrum albedo mix.
MS_BANDS = {"G": 1, "R": 2, "RE": 3, "NIR": 4}

NODATA = -9999.0


@dataclass
class Site:
    """The rasters (and optional ground control) one run reads."""

    code: str
    label: str
    day: Path | None = None
    night: Path | None = None
    ms: Path | None = None
    visible: Path | None = None
    gcp_csv: Path | None = None
    albedo: Path | None = None
    reflectance_scale: float | None = None


def config_file() -> Path:
    return Path(os.environ.get("LAVA_TUBE_ATI_CONFIG", REPO / "config.yaml"))


def load_config() -> dict:
    """config.yaml as a dict, or {} when there is none."""
    path = config_file()
    if not path.exists():
        return {}
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def config_path(value) -> Path | None:
    """A path from config.yaml; relative paths are taken from the config file's folder."""
    if value in (None, ""):
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else config_file().parent / path


def _site_from_config(code: str, entry: dict) -> Site:
    return Site(
        code=code,
        label=entry.get("label", code),
        day=config_path(entry.get("day")),
        night=config_path(entry.get("night")),
        ms=config_path(entry.get("ms")),
        visible=config_path(entry.get("visible")),
        gcp_csv=config_path(entry.get("gcp")),
        albedo=config_path(entry.get("albedo")),
        reflectance_scale=entry.get("reflectance_scale"),
    )


SITES = {code: _site_from_config(code, entry)
         for code, entry in (load_config().get("uav_sites") or {}).items()}


def grid_from_georef(g: georef.Georef) -> roi_mod.RoiGrid:
    """The raster's own pixel grid in its corrected (affine) map frame."""
    if not g.is_affine:
        raise ValueError(
            f"{g.path.name} has a higher-order georeferencing adjustment, so it "
            "cannot define the output grid. Use a day thermal mosaic whose "
            "adjustment is a translation, rotation, or other first-order fit."
        )
    left, bottom, right, top = g.bounds()
    return roi_mod.RoiGrid(crs=g.crs, transform=g.transform, width=g.width,
                           height=g.height, bbox_lonlat=(left, bottom, right, top))


def grid_from_raster(path: Path, bbox_lonlat: tuple | None = None) -> roi_mod.RoiGrid:
    """The day thermal pixel grid, optionally clipped (and snapped) to a lon/lat box."""
    g = georef.load_georef(path)
    if bbox_lonlat is not None:
        if g.chain:
            raise ValueError(f"{path.name} carries an adjustment; clip it after grid_from_georef.")
        return roi_mod.roi_grid_from_bbox(path, bbox_lonlat)
    return grid_from_georef(g)


# ---- which rasters a run uses ---------------------------------------------

# CLI flag -> Site field. ``albedo_or_ms`` is a requirement, not a field.
_FLAG_FIELD = {
    "day": "day",
    "night": "night",
    "ms": "ms",
    "visible": "visible",
    "albedo": "albedo",
    "gcp": "gcp_csv",
}
_FIELD_FLAG = {field: f"--{flag}" for flag, field in _FLAG_FIELD.items()}
_FIELD_FLAG["albedo_or_ms"] = "--albedo or --ms"


def add_raster_arguments(parser: argparse.ArgumentParser) -> None:
    """Flags that name the rasters. ``--preset`` fills in whatever you leave out."""
    parser.add_argument(
        "--preset", "--site",
        dest="preset",
        choices=sorted(SITES),
        action="append",
        help="Named rasters from the uav_sites section of config.yaml (paper: GC = Glove Cave, "
             "SB = SB Cave). Repeatable only when you do not also pass raster paths. "
             "Any raster flag you pass replaces that one layer.",
    )
    parser.add_argument("--name", default=None,
                        help="Output folder name. Defaults to the preset, or to the day raster's file name.")
    parser.add_argument("--day", type=Path, default=None,
                        help="Daytime thermal GeoTIFF. Band 1 is temperature in degrees C.")
    parser.add_argument("--night", type=Path, default=None,
                        help="Nighttime thermal GeoTIFF. Band 1 is temperature in degrees C.")
    parser.add_argument("--ms", type=Path, default=None,
                        help="Multispectral GeoTIFF. Combined into broadband albedo when --albedo is omitted. "
                             "Mavic 3M exports are band order G, R, RE, NIR.")
    parser.add_argument("--visible", type=Path, default=None,
                        help="Visible orthomosaic. Registration ties this to the GCPs, then the other layers to it.")
    parser.add_argument("--albedo", type=Path, default=None,
                        help="Broadband albedo GeoTIFF, values in [0, 1]. Used instead of combining --ms.")
    parser.add_argument("--gcp", type=Path, default=None,
                        help="Ground-control CSV with POINT_NAME, LONGITUDE, LATITUDE, "
                             "ELEVATION_MSL, H_RMS, DATE_TIME_UTC.")


def sites_from_args(args, required: tuple[str, ...] = ("day", "night"), *,
                    default_all: bool = True, check_exists: bool = True) -> list[Site]:
    """
    The runs implied by a parsed command line.

    Pass raster flags to define one run. ``--preset`` supplies the paths you
    omit, so ``--preset SB --albedo other.tif`` keeps SB's thermals and
    swaps the albedo. With only presets (or, when ``default_all``, with
    nothing at all) each named site is a run. ``required`` lists Site fields
    that must be set; ``albedo_or_ms`` means at least one of those two.
    """
    explicit = any(getattr(args, flag, None) is not None for flag in _FLAG_FIELD) \
        or bool(getattr(args, "name", None))
    presets = list(getattr(args, "preset", None) or [])
    if explicit:
        if len(presets) > 1:
            raise SystemExit("Pass one --preset when also naming rasters. One run uses one set of rasters.")
        base = SITES[presets[0]] if presets else None
        return [_assemble(base, args, required, check_exists)]
    chosen = presets or (sorted(SITES) if default_all else [])
    if not chosen:
        raise SystemExit(
            "Name the rasters (--day, --night, and --albedo or --ms) or pass --preset "
            + " or ".join(f"--preset {code}" for code in sorted(SITES)) + "."
        )
    return [_assemble(SITES[code], args, required, check_exists) for code in chosen]


def _pick(base: Site | None, args, field: str, flag: str):
    given = getattr(args, flag, None)
    if given is not None:
        return Path(given)
    if base is not None:
        return getattr(base, field)
    return None


def _assemble(base: Site | None, args, required: tuple[str, ...], check_exists: bool) -> Site:
    values = {field: _pick(base, args, field, flag) for flag, field in _FLAG_FIELD.items()}
    day = values["day"]
    if getattr(args, "name", None):
        code = args.name
    elif base is not None:
        code = base.code
    elif day is not None:
        code = day.stem
    else:
        code = "run"
    label = base.label if base is not None else code

    missing = []
    for field in required:
        if field == "albedo_or_ms":
            if values["albedo"] is None and values["ms"] is None:
                missing.append(_FIELD_FLAG["albedo_or_ms"])
        elif values.get(field) is None:
            missing.append(_FIELD_FLAG.get(field, field))
    if missing:
        raise SystemExit(f"{label}: name the rasters to use ({', '.join(missing)}).")
    if check_exists:
        for field, path in values.items():
            if path is not None and not Path(path).exists():
                raise SystemExit(f"Not found ({_FIELD_FLAG[field]}): {path}")
    scale = base.reflectance_scale if base is not None else None
    return Site(code=code, label=label, reflectance_scale=scale, **values)


def grid_pixel_m(grid: roi_mod.RoiGrid) -> float:
    lat = 0.5 * (grid.bbox_lonlat[1] + grid.bbox_lonlat[3])
    return float(georef.degrees_to_metres(grid.transform.a, 0.0, lat))


def scaled_grid(grid: roi_mod.RoiGrid, max_px: int) -> roi_mod.RoiGrid:
    """A coarser grid over the same extent, longest side at most `max_px`."""
    step = max(1, math.ceil(max(grid.width, grid.height) / max_px))
    return roi_mod.RoiGrid(
        crs=grid.crs,
        transform=grid.transform * Affine.scale(step, step),
        width=math.ceil(grid.width / step),
        height=math.ceil(grid.height / step),
        bbox_lonlat=grid.bbox_lonlat,
    )


def _source_window(g: georef.Georef, grid: roi_mod.RoiGrid, margin_px: int = 64) -> Window:
    """Native-pixel window of `g` that covers `grid`, padded for the adjustment."""
    left, bottom, right, top = grid.bounds
    pad_m = (g.max_shift_m() if g.chain else 0.0) + 0.5
    lat = 0.5 * (bottom + top)
    px_m = float(georef.degrees_to_metres(abs(g.native_transform.a), 0.0, lat))
    inv = ~g.native_transform
    cols, rows = zip(*(inv * (x, y) for x in (left, right) for y in (bottom, top)))
    pad = int(math.ceil(pad_m / px_m)) + margin_px
    c0 = max(0, int(math.floor(min(cols))) - pad)
    r0 = max(0, int(math.floor(min(rows))) - pad)
    c1 = min(g.width, int(math.ceil(max(cols))) + pad)
    r1 = min(g.height, int(math.ceil(max(rows))) + pad)
    return Window(c0, r0, max(0, c1 - c0), max(0, r1 - r0))


def _read_decimated(path: Path, bands: list[int], factor: int, use_overviews: bool,
                    window: Window):
    """
    Bands as float32 with invalid pixels NaN, box-averaged by `factor`.

    Science layers are averaged from full resolution (no overviews), since
    the stored overviews' resampling is not known. Display layers may use
    the overviews, which is far faster on the multi-gigabyte mosaics.
    """
    open_kwargs = {} if use_overviews else {"OVERVIEW_LEVEL": "NONE"}
    with rasterio.open(path, **open_kwargs) as src:
        out_h = max(1, int(window.height) // factor)
        out_w = max(1, int(window.width) // factor)
        sx, sy = window.width / out_w, window.height / out_h
        alpha = None
        if src.colorinterp[-1].name == "alpha" and src.count not in bands:
            alpha = src.read(src.count, out_shape=(out_h, out_w), window=window,
                             resampling=Resampling.nearest)
        data = src.read(bands, out_shape=(len(bands), out_h, out_w), window=window,
                        resampling=Resampling.average if factor > 1 else Resampling.nearest,
                        masked=True)
    arr = np.ma.getdata(data).astype("float32")
    arr[np.ma.getmaskarray(data)] = np.nan
    if alpha is not None:
        arr[:, alpha <= 0] = np.nan
    return arr, (sx, sy)


def read_on_grid(path: Path, bands: list[int], grid: roi_mod.RoiGrid,
                 resampling: str = "auto", use_overviews: bool = False,
                 g: georef.Georef | None = None) -> np.ndarray:
    """
    `bands` of `path` on `grid` as float32 (n_bands, height, width), NaN where
    the source has no data, using the raster's own georeferencing (or `g`).

    resampling='auto' averages when the source is finer than the grid and
    interpolates bilinearly otherwise.
    """
    g = g or georef.load_georef(path)
    lat = 0.5 * (grid.bbox_lonlat[1] + grid.bbox_lonlat[3])
    src_px = float(georef.degrees_to_metres(abs(g.native_transform.a), 0.0, lat))
    ratio = grid_pixel_m(grid) / src_px
    factor = max(1, int(math.floor(ratio / 1.5))) if ratio > 1.5 else 1
    out = np.full((len(bands), grid.height, grid.width), np.nan, dtype="float32")
    window = _source_window(g, grid)
    if window.width <= 0 or window.height <= 0:
        return out
    arr, (sx, sy) = _read_decimated(path, bands, factor, use_overviews, window)
    c0, r0 = window.col_off, window.row_off

    if resampling == "auto":
        resampling = "average" if ratio / factor > 1.2 else "bilinear"
    method = getattr(Resampling, resampling)

    for i in range(len(bands)):
        kwargs = dict(
            source=arr[i], destination=out[i], src_crs=g.crs, src_nodata=np.nan,
            dst_transform=grid.transform, dst_crs=grid.crs, dst_nodata=np.nan,
            resampling=method, num_threads=4,
        )
        if g.is_affine:
            reproject(src_transform=g.transform * Affine.translation(c0, r0) * Affine.scale(sx, sy),
                      **kwargs)
        else:
            reproject(gcps=window_gcps(g, window, sx, sy), SRC_METHOD="GCP_TPS", **kwargs)
    return out


def window_gcps(g: georef.Georef, window: Window, sx: float, sy: float,
                n: int = 25) -> list:
    """
    Control points sampling the corrected pixel-to-map function over `window`,
    in the pixel frame of the decimated window read. A thin-plate spline
    through a dense grid of them follows any smooth chain of adjustments
    (polynomials of polynomials included) to well under a pixel.
    """
    cols = np.linspace(window.col_off, window.col_off + window.width, n)
    rows = np.linspace(window.row_off, window.row_off + window.height, n)
    cc, rr = np.meshgrid(cols, rows)
    xs, ys = g.pixel_to_map(cc.ravel(), rr.ravel())
    return [georef.GroundControlPoint(row=float((r - window.row_off) / sy),
                                      col=float((c - window.col_off) / sx),
                                      x=float(x), y=float(y))
            for c, r, x, y in zip(cc.ravel(), rr.ravel(), xs, ys)]


def read_thermal(path: Path, grid: roi_mod.RoiGrid) -> np.ndarray:
    """Temperature (deg C) from a 2-band thermal mosaic, alpha-masked, on `grid`."""
    return read_on_grid(path, [1], grid, resampling="bilinear")[0]


def write_geotiff(path: Path, array: np.ndarray, grid: roi_mod.RoiGrid) -> Path:
    """
    Single-band float32 GeoTIFF on `grid` with -9999 as no-data, the sentinel
    the earlier drone scripts use because ArcGIS Pro mishandles NaN no-data
    once it builds pyramids.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    out = array.astype("float32")
    out[~np.isfinite(out)] = NODATA
    profile = grid.profile(dtype="float32", nodata=NODATA)
    profile.update(BIGTIFF="IF_SAFER")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(out, 1)
    return path
