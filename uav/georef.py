"""
georef.py
---------
Georeferencing for the drone orthomosaics.

The pipeline uses each Metashape export's own GeoTIFF georeferencing, and
the corrections registration.py fits from the imagery and the GPS ground
control:

    pixel  --(internal GeoTIFF affine)-->  lon/lat
           --(registration polynomials)-->  GPS-tied lon/lat (EPSG:4326)

Several exports were also re-georeferenced in ArcGIS Pro, which stores the
adjustment as a ``GeodataXform`` in the ``.aux.xml`` sidecar. Those
adjustments are not used: load_georef ignores the sidecar unless asked with
``apply_xform=True``, which only the diagnostics comparing against the
ArcGIS view (coregistration.py, test_georef.py) do. When it is asked for:

    pixel  --(internal GeoTIFF affine)-->  source lon/lat
           --(GeodataXform polynomial)-->  ArcGIS lon/lat (EPSG:4326)

A first-order adjustment composes into a new affine transform. A
second-order one cannot, so it is handed to GDAL as a dense grid of ground
control points warped with an order-2 polynomial, which reproduces the
ArcGIS polynomial exactly (a quadratic stays quadratic under the affine
pixel-to-map change of variables).

Some exports also lost their CRS (tagged LOCAL_CS in metres while holding
degrees). A grid whose coordinates are plainly lon/lat is treated as
EPSG:4326.

Needs `rasterio`.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.control import GroundControlPoint
from rasterio.crs import CRS

WGS84 = CRS.from_epsg(4326)
XSI_TYPE = "{http://www.w3.org/2001/XMLSchema-instance}type"

# Spacing of the control-point grid that carries a higher-order polynomial
# into GDAL. 21 x 21 points over-determines an order-2 fit many times over.
GCP_GRID = 21


@dataclass
class Polynomial:
    """A map-to-map polynomial: a registration correction, or an ArcGIS PolynomialXform."""

    order: int
    coeff_x: np.ndarray | None = None
    coeff_y: np.ndarray | None = None
    source_gcps: np.ndarray | None = None  # (n, 2) lon/lat
    target_gcps: np.ndarray | None = None
    _fit: tuple | None = field(default=None, repr=False)

    def __post_init__(self):
        if self.source_gcps is not None and len(self.source_gcps) >= n_terms(self.order):
            self._fit = fit_polynomial(self.source_gcps, self.target_gcps, self.order)
        elif self.order == 1 and self.coeff_x is not None:
            self._fit = None
        else:
            raise ValueError(
                f"Order-{self.order} GeodataXform without enough control points to fit it."
            )

    def __call__(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype="float64")
        y = np.asarray(y, dtype="float64")
        if self._fit is not None:
            return eval_polynomial(self._fit, x, y)
        cx, cy = self.coeff_x, self.coeff_y
        return cx[0] + cx[1] * x + cx[2] * y, cy[0] + cy[1] * x + cy[2] * y

    def residuals_m(self) -> np.ndarray | None:
        """Per-GCP misfit of the fitted polynomial in metres (0 for exact fits)."""
        if self.source_gcps is None:
            return None
        fx, fy = self(self.source_gcps[:, 0], self.source_gcps[:, 1])
        return degrees_to_metres(fx - self.target_gcps[:, 0], fy - self.target_gcps[:, 1],
                                 float(np.mean(self.target_gcps[:, 1])))


def n_terms(order: int) -> int:
    return (order + 1) * (order + 2) // 2


def _design(xn: np.ndarray, yn: np.ndarray, order: int) -> np.ndarray:
    cols = [xn ** (i - j) * yn ** j for i in range(order + 1) for j in range(i + 1)]
    return np.stack(cols, axis=-1)


def fit_polynomial(src: np.ndarray, dst: np.ndarray, order: int) -> tuple:
    """Least-squares polynomial src -> dst on centred, scaled coordinates."""
    centre = src.mean(axis=0)
    scale = np.maximum(src.std(axis=0), 1e-12)
    a = _design((src[:, 0] - centre[0]) / scale[0], (src[:, 1] - centre[1]) / scale[1], order)
    cx, *_ = np.linalg.lstsq(a, dst[:, 0], rcond=None)
    cy, *_ = np.linalg.lstsq(a, dst[:, 1], rcond=None)
    return (order, centre, scale, cx, cy)


def eval_polynomial(fit: tuple, x: np.ndarray, y: np.ndarray):
    order, centre, scale, cx, cy = fit
    a = _design((x - centre[0]) / scale[0], (y - centre[1]) / scale[1], order)
    return a @ cx, a @ cy


def degrees_to_metres(dlon, dlat, lat: float):
    """Ground distance of a small lon/lat offset."""
    m_lat = 111_132.954 - 559.822 * math.cos(2 * math.radians(lat))
    m_lon = 111_412.84 * math.cos(math.radians(lat))
    return np.hypot(np.asarray(dlon) * m_lon, np.asarray(dlat) * m_lat)


def _doubles(node) -> np.ndarray | None:
    if node is None:
        return None
    return np.array([float(d.text) for d in node if d.tag.endswith("Double")], dtype="float64")


def _parse_polynomial(node) -> tuple[Polynomial, CRS | None]:
    order = int(node.findtext("PolynomialOrder"))
    src = _doubles(node.find("SourceGCPs"))
    dst = _doubles(node.find("TargetGCPs"))
    wkid = node.findtext("SpatialReference/LatestWKID") or node.findtext("SpatialReference/WKID")
    poly = Polynomial(
        order=order,
        coeff_x=_doubles(node.find("CoeffX")),
        coeff_y=_doubles(node.find("CoeffY")),
        source_gcps=None if src is None or src.size == 0 else src.reshape(-1, 2),
        target_gcps=None if dst is None or dst.size == 0 else dst.reshape(-1, 2),
    )
    return poly, (CRS.from_epsg(int(wkid)) if wkid else None)


def read_geodata_xform(raster: str | Path) -> tuple[list[Polynomial], CRS | None]:
    """The ArcGIS adjustment chain stored beside `raster`, outermost last."""
    aux = Path(f"{raster}.aux.xml")
    if not aux.exists():
        return [], None
    root = ET.parse(aux).getroot()
    xform = next((n for n in root.iter() if n.tag == "GeodataXform"), None)
    if xform is None:
        return [], None

    kind = xform.get(XSI_TYPE, "")
    if kind.endswith("CompositeXform"):
        parts = sorted((n for n in xform if n.tag.startswith("XF_")),
                       key=lambda n: int(n.tag.split("_")[1]))
    elif kind.endswith("PolynomialXform"):
        parts = [xform]
    else:
        raise NotImplementedError(f"{aux}: GeodataXform type {kind!r} is not supported.")

    chain, crs = [], None
    for part in parts:
        part_kind = part.get(XSI_TYPE, "")
        if not part_kind.endswith("PolynomialXform"):
            raise NotImplementedError(f"{aux}: {part_kind!r} inside a CompositeXform.")
        poly, part_crs = _parse_polynomial(part)
        chain.append(poly)
        crs = part_crs or crs
    return chain, crs


def _looks_geographic(transform: Affine, width: int, height: int) -> bool:
    left, top = transform.c, transform.f
    right = left + transform.a * width
    bottom = top + transform.e * height
    return all(-180 <= v <= 180 for v in (left, right)) and all(-90 <= v <= 90 for v in (top, bottom)) \
        and abs(transform.a) < 1e-2


@dataclass
class Georef:
    """Corrected georeferencing for one raster."""

    path: Path
    crs: CRS
    width: int
    height: int
    native_transform: Affine
    chain: list[Polynomial]
    notes: list[str]

    @property
    def is_affine(self) -> bool:
        return all(p.order == 1 for p in self.chain)

    def pixel_to_map(self, col, row):
        """Corrected map coordinates of fractional pixel positions (corner convention)."""
        x, y = self.native_transform * (np.asarray(col, dtype="float64"),
                                        np.asarray(row, dtype="float64"))
        for poly in self.chain:
            x, y = poly(x, y)
        return x, y

    @property
    def transform(self) -> Affine:
        """Corrected affine; exact when every adjustment is first order."""
        if not self.is_affine:
            raise ValueError(f"{self.path.name} has a higher-order adjustment; use gcps().")
        x0, y0 = self.pixel_to_map(0.0, 0.0)
        x1, y1 = self.pixel_to_map(1.0, 0.0)
        x2, y2 = self.pixel_to_map(0.0, 1.0)
        return Affine(float(x1 - x0), float(x2 - x0), float(x0),
                      float(y1 - y0), float(y2 - y0), float(y0))

    def gcps(self, n: int = GCP_GRID) -> list[GroundControlPoint]:
        """Dense control-point grid sampling the corrected pixel-to-map function."""
        cols = np.linspace(0, self.width, n)
        rows = np.linspace(0, self.height, n)
        cc, rr = np.meshgrid(cols, rows)
        xs, ys = self.pixel_to_map(cc.ravel(), rr.ravel())
        return [GroundControlPoint(row=float(r), col=float(c), x=float(x), y=float(y))
                for c, r, x, y in zip(cc.ravel(), rr.ravel(), xs, ys)]

    def bounds(self) -> tuple:
        """(left, bottom, right, top) of the corrected footprint."""
        cols = np.concatenate([np.linspace(0, self.width, 50), np.full(50, self.width),
                               np.linspace(0, self.width, 50), np.zeros(50)])
        rows = np.concatenate([np.zeros(50), np.linspace(0, self.height, 50),
                               np.full(50, self.height), np.linspace(0, self.height, 50)])
        xs, ys = self.pixel_to_map(cols, rows)
        return (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))

    def max_shift_m(self) -> float:
        """Largest ground displacement the adjustment chain applies over the raster."""
        cc, rr = np.meshgrid(np.linspace(0, self.width, 25), np.linspace(0, self.height, 25))
        x0, y0 = self.native_transform * (cc.ravel(), rr.ravel())
        x1, y1 = self.pixel_to_map(cc.ravel(), rr.ravel())
        return float(np.max(degrees_to_metres(x1 - x0, y1 - y0, float(np.mean(y0)))))

    def describe(self) -> dict:
        info = {
            "path": str(self.path),
            "crs": self.crs.to_string(),
            "size": [self.width, self.height],
            "adjustments": [
                {"order": p.order,
                 "n_gcps": None if p.source_gcps is None else int(len(p.source_gcps)),
                 "gcp_residual_m_max": (None if p.residuals_m() is None
                                        else float(np.max(p.residuals_m())))}
                for p in self.chain
            ],
            "max_adjustment_shift_m": self.max_shift_m() if self.chain else 0.0,
            "notes": self.notes,
        }
        if self.is_affine:
            info["transform"] = list(self.transform)[:6]
        return info


def load_georef(path: str | Path, base_world_file: str | Path | None = None,
                apply_xform: bool = False) -> Georef:
    """
    Georeferencing of `path` from the GeoTIFF itself. `apply_xform=True` adds
    the ArcGIS adjustment from the .aux.xml sidecar, for comparisons only;
    `base_world_file` replaces the internal GeoTIFF transform.
    """
    path = Path(path)
    chain, xform_crs = read_geodata_xform(path) if apply_xform else ([], None)
    notes = []
    with rasterio.open(path) as src:
        crs, transform, width, height = src.crs, src.transform, src.width, src.height
    if base_world_file is not None:
        transform = read_world_file(base_world_file)
        notes.append(f"Internal transform replaced by {Path(base_world_file).name}.")

    if xform_crs is not None:
        if crs is None or crs.to_epsg() is None:
            notes.append(f"Internal CRS {crs} replaced by {xform_crs.to_string()} "
                         f"from the ArcGIS GeodataXform.")
        crs = xform_crs
    elif crs is None or crs.to_epsg() is None:
        if _looks_geographic(transform, width, height):
            notes.append(f"Internal CRS {crs} holds lon/lat degrees; treated as EPSG:4326.")
            crs = WGS84
        else:
            raise ValueError(f"{path} has no usable CRS.")

    if chain:
        notes.append(f"Applied the ArcGIS GeodataXform from {path.name}.aux.xml "
                     f"(orders {[p.order for p in chain]}).")
    return Georef(path=path, crs=crs, width=width, height=height,
                  native_transform=transform, chain=chain, notes=notes)


def read_world_file(path: str | Path) -> Affine:
    """A .tfw/.tfwx world file as a corner-referenced affine."""
    a, d, b, e, c, f = [float(v) for v in Path(path).read_text().split()]
    return Affine(a, b, c - a / 2 - b / 2, d, e, f - d / 2 - e / 2)
