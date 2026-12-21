"""
mtl_utils.py
------------
Parse Landsat Collection 2 Level-1 "MTL.txt" metadata files (ODL format)
and pull out everything the thermal / atmospheric-correction pipeline needs:

  * Band 10 radiometric rescaling coefficients (radiance mult/add)
  * Band 10 thermal calibration constants (K1, K2)
  * OLI reflectance rescaling coefficients (bands 2, 4, 5, 6, 7) for albedo
  * Scene acquisition date/time (UTC)
  * Scene corner coordinates (for ERA5 water-vapor lookup)
  * UTM zone / EPSG code

Also locates the GeoTIFFs inside an unpacked Collection 2 Level-1 scene
directory (`scene_files`).

No third-party dependencies -- pure Python.
"""

from __future__ import annotations

import re
import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict


def parse_mtl(path: str | Path) -> Dict[str, Any]:
    """
    Parse a Landsat ODL-style MTL.txt file into a nested dictionary that
    mirrors the GROUP / END_GROUP structure of the file.

    Values are coerced to int/float where possible; quoted strings have
    their quotes stripped; everything else is left as a string.
    """
    path = Path(path)
    text = path.read_text()

    root: Dict[str, Any] = {}
    stack = [root]

    line_re = re.compile(r"^\s*([A-Z0-9_]+)\s*=\s*(.+?)\s*$")

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line == "END":
            continue

        m = line_re.match(line)
        if not m:
            continue
        key, value = m.group(1), m.group(2)

        if key == "GROUP":
            new_group: Dict[str, Any] = {}
            stack[-1][value] = new_group
            stack.append(new_group)
        elif key == "END_GROUP":
            stack.pop()
        else:
            stack[-1][key] = _coerce(value)

    return root


def _coerce(value: str) -> Any:
    """Turn an ODL scalar string into int / float / plain string."""
    if value.startswith('"') and value.endswith('"'):
        return value[1:-1]
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


@dataclass
class Band10Calibration:
    """Everything needed to go from Band 10 DN -> radiance -> brightness temp."""

    radiance_mult: float
    radiance_add: float
    k1: float
    k2: float


# OLI bands used for the Liang (2001) broadband-albedo conversion.
ALBEDO_BANDS = (2, 4, 5, 6, 7)


@dataclass
class ReflectanceCalibration:
    """Per-band TOA reflectance rescaling: rho' = mult * DN + add."""

    mult: Dict[int, float]
    add: Dict[int, float]


@dataclass
class SceneInfo:
    """Summary of one Landsat scene, pulled from its MTL file."""

    product_id: str
    path: int
    row: int
    acquired_utc: dt.datetime
    sun_elevation: float
    cloud_cover: float
    utm_zone: int
    epsg: int
    corners_lonlat: Dict[str, tuple]  # UL, UR, LL, LR -> (lon, lat)
    band10: Band10Calibration
    reflectance: ReflectanceCalibration

    @property
    def bbox_lonlat(self) -> tuple:
        """(min_lon, min_lat, max_lon, max_lat) bounding box for ERA5 queries."""
        lons = [c[0] for c in self.corners_lonlat.values()]
        lats = [c[1] for c in self.corners_lonlat.values()]
        return (min(lons), min(lats), max(lons), max(lats))


def load_scene_info(mtl_path: str | Path) -> SceneInfo:
    """Parse an MTL file and return the fields the ATI pipeline needs."""
    mtl = parse_mtl(mtl_path)
    root = mtl["LANDSAT_METADATA_FILE"]

    img = root["IMAGE_ATTRIBUTES"]
    proj = root["PROJECTION_ATTRIBUTES"]
    rescale = root["LEVEL1_RADIOMETRIC_RESCALING"]
    thermal = root["LEVEL1_THERMAL_CONSTANTS"]
    contents = root["PRODUCT_CONTENTS"]

    date_str = str(img["DATE_ACQUIRED"])
    time_str = str(img["SCENE_CENTER_TIME"]).strip('"').rstrip("Z")
    # SCENE_CENTER_TIME can carry >6 fractional-second digits; trim to microseconds.
    if "." in time_str:
        whole, frac = time_str.split(".")
        time_str = f"{whole}.{frac[:6]}"
    acquired = dt.datetime.strptime(
        f"{date_str} {time_str}", "%Y-%m-%d %H:%M:%S.%f"
    ).replace(tzinfo=dt.timezone.utc)

    corners = {
        "UL": (proj["CORNER_UL_LON_PRODUCT"], proj["CORNER_UL_LAT_PRODUCT"]),
        "UR": (proj["CORNER_UR_LON_PRODUCT"], proj["CORNER_UR_LAT_PRODUCT"]),
        "LL": (proj["CORNER_LL_LON_PRODUCT"], proj["CORNER_LL_LAT_PRODUCT"]),
        "LR": (proj["CORNER_LR_LON_PRODUCT"], proj["CORNER_LR_LAT_PRODUCT"]),
    }

    utm_zone = int(proj["UTM_ZONE"])
    epsg = 32600 + utm_zone  # WGS84 / UTM north zones (all four supplied scenes are N)

    band10 = Band10Calibration(
        radiance_mult=float(rescale["RADIANCE_MULT_BAND_10"]),
        radiance_add=float(rescale["RADIANCE_ADD_BAND_10"]),
        k1=float(thermal["K1_CONSTANT_BAND_10"]),
        k2=float(thermal["K2_CONSTANT_BAND_10"]),
    )

    # Night (thermal-only) scenes still carry OLI rescaling values, but only
    # the day scene's reflectance is ever used, so missing keys are tolerated.
    reflectance = ReflectanceCalibration(
        mult={
            b: float(rescale[f"REFLECTANCE_MULT_BAND_{b}"])
            for b in ALBEDO_BANDS
            if f"REFLECTANCE_MULT_BAND_{b}" in rescale
        },
        add={
            b: float(rescale[f"REFLECTANCE_ADD_BAND_{b}"])
            for b in ALBEDO_BANDS
            if f"REFLECTANCE_ADD_BAND_{b}" in rescale
        },
    )

    return SceneInfo(
        product_id=str(contents["LANDSAT_PRODUCT_ID"]),
        path=int(img["WRS_PATH"]),
        row=int(img["WRS_ROW"]),
        acquired_utc=acquired,
        sun_elevation=float(img["SUN_ELEVATION"]),
        cloud_cover=float(img["CLOUD_COVER"]),
        utm_zone=utm_zone,
        epsg=epsg,
        corners_lonlat=corners,
        band10=band10,
        reflectance=reflectance,
    )


@dataclass
class SceneFiles:
    """Paths to the rasters and metadata inside one unpacked L1 scene folder."""

    directory: Path
    product_id: str
    mtl: Path
    band10: Path
    qa_pixel: Path
    solar_zenith: Path | None
    reflective: Dict[int, Path]  # OLI band number -> GeoTIFF

    @property
    def has_reflective(self) -> bool:
        """True when the folder carries the OLI bands + SZA needed for albedo."""
        return self.solar_zenith is not None and set(self.reflective) >= set(ALBEDO_BANDS)


def scene_files(directory: str | Path, require_reflective: bool = False) -> SceneFiles:
    """
    Locate the files the ATI pipeline reads inside an unpacked Collection 2
    Level-1 scene directory. Every file is named `<PRODUCT_ID>_<suffix>`, so
    the product ID is taken from the MTL file name and used as the prefix.

    Band 10 and QA_PIXEL are always required. The reflective bands and the
    solar-zenith raster are only required when `require_reflective` is set,
    because thermal-only products (Landsat 8/9 TIRS-only night acquisitions,
    delivered with just B10/B11/QA) legitimately ship without them.
    """
    directory = Path(directory)
    mtl_matches = sorted(directory.glob("*_MTL.txt"))
    if not mtl_matches:
        raise FileNotFoundError(f"No *_MTL.txt found in {directory}")
    mtl = mtl_matches[0]
    product_id = mtl.name[: -len("_MTL.txt")]

    def require(suffix: str) -> Path:
        candidate = directory / f"{product_id}_{suffix}"
        if not candidate.exists():
            raise FileNotFoundError(f"Expected {candidate} but it is missing")
        return candidate

    def optional(suffix: str) -> Path | None:
        candidate = directory / f"{product_id}_{suffix}"
        return candidate if candidate.exists() else None

    find = require if require_reflective else optional
    return SceneFiles(
        directory=directory,
        product_id=product_id,
        mtl=mtl,
        band10=require("B10.TIF"),
        qa_pixel=require("QA_PIXEL.TIF"),
        solar_zenith=find("SZA.TIF"),
        reflective={
            b: path for b in ALBEDO_BANDS if (path := find(f"B{b}.TIF")) is not None
        },
    )


if __name__ == "__main__":
    import sys

    for p in sys.argv[1:]:
        info = load_scene_info(p)
        print(f"\n{p}")
        print(f"  product_id      : {info.product_id}")
        print(f"  path/row        : {info.path}/{info.row}")
        print(f"  acquired (UTC)  : {info.acquired_utc.isoformat()}")
        print(f"  sun elevation   : {info.sun_elevation} deg")
        print(f"  cloud cover     : {info.cloud_cover}")
        print(f"  UTM zone / EPSG : {info.utm_zone} / {info.epsg}")
        print(f"  bbox (lon/lat)  : {info.bbox_lonlat}")
        print(f"  band10 ML/AL    : {info.band10.radiance_mult} / {info.band10.radiance_add}")
        print(f"  band10 K1/K2    : {info.band10.k1} / {info.band10.k2}")
