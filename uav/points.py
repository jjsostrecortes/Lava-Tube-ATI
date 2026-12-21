"""
points.py
---------
The surveyed GPS points: ground control points (Bad Elf CSV exports) and
the lava-tube entrances (EntrancesGPS.kmz, exported from ArcGIS with the
attribute table embedded in each placemark's HTML description).
"""

from __future__ import annotations

import csv
import html
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

KML_NS = {"kml": "http://www.opengis.net/kml/2.2"}
ATTRIBUTE_ROW = re.compile(r"<td>(.*?)</td>\s*<td>(.*?)</td>", re.S)


@dataclass
class Point:
    name: str
    lon: float
    lat: float
    elevation_m: float | None = None
    attributes: dict = field(default_factory=dict)


def load_gcps(path: Path) -> list[Point]:
    with open(path, newline="") as f:
        return [
            Point(name=row["POINT_NAME"], lon=float(row["LONGITUDE"]), lat=float(row["LATITUDE"]),
                  elevation_m=float(row["ELEVATION_MSL"]),
                  attributes={"h_rms_m": float(row["H_RMS"]), "utc": row["DATE_TIME_UTC"]})
            for row in csv.DictReader(f)
        ]


def _attributes(description: str) -> dict:
    out = {}
    for key, value in ATTRIBUTE_ROW.findall(description or ""):
        key, value = html.unescape(key).strip(), html.unescape(value).strip()
        out[key] = None if value == "<Null>" else value
    return out


def load_entrances(kmz: Path) -> list[Point]:
    with zipfile.ZipFile(kmz) as z:
        kml_name = next(n for n in z.namelist() if n.lower().endswith(".kml"))
        root = ET.fromstring(z.read(kml_name))
    entrances = []
    for placemark in root.iter("{http://www.opengis.net/kml/2.2}Placemark"):
        coords = placemark.findtext(".//kml:Point/kml:coordinates", namespaces=KML_NS)
        if not coords:
            continue
        lon, lat, *rest = (float(v) for v in coords.strip().split(","))
        entrances.append(Point(
            name=html.unescape(placemark.findtext("kml:name", namespaces=KML_NS) or "").strip(),
            lon=lon, lat=lat, elevation_m=rest[0] if rest else None,
            attributes=_attributes(placemark.findtext("kml:description", namespaces=KML_NS)),
        ))
    return entrances
