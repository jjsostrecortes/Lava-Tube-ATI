"""
water_vapor.py
--------------
ERA5 total column water vapor (TCWV) for each Landsat acquisition.

TCWV is the only atmospheric input the single-channel algorithm needs: the
three atmospheric functions psi1/psi2/psi3 in `sc_lst` are quadratics in it.
USGS's operational Level-2 product drives the same kind of correction with
NCEP/MERRA-2 reanalysis; this pipeline substitutes ERA5, which changes the
water-vapor *source* but not the algorithm.

The paper used ERA5 files holding variable `tcwv` (kg m^-2) on a 0.25 degree
grid with a `valid_time` coordinate, as **daily means** rather than
instantaneous hourly fields. Each scene is matched to the daily field whose
UTC date equals its acquisition date. Both scenes of the Pisgah pair were
acquired on 2024-08-24 (night 05:30 UTC, day 18:22 UTC), so they share one
field and one water-vapor value; the Tabernacle pair falls on 2024-08-26
(day) and 2024-08-27 (night) and uses one field each.
Hourly ERA5 (see `fetch_era5_tcwv_day`) would let the value be interpolated
to each overpass minute instead.

Needs `xarray` + `netCDF4`; `fetch_era5_tcwv_day` additionally needs `cdsapi`
and a configured ~/.cdsapirc.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

# Candidate names, in priority order, for the coordinates/variables that CDS
# has used across ERA5 download formats.
_TCWV_NAMES = ("tcwv", "total_column_water_vapour", "total_column_water_vapor")
_TIME_NAMES = ("valid_time", "time")
_LAT_NAMES = ("latitude", "lat")
_LON_NAMES = ("longitude", "lon")


def _first_present(candidates, available, what: str) -> str:
    for name in candidates:
        if name in available:
            return name
    raise KeyError(f"None of {candidates} found for {what}; have {sorted(available)}")


def open_tcwv(nc_path: str | Path):
    """
    Open an ERA5 TCWV NetCDF and normalize it to a DataArray with dimensions
    named exactly ("time", "latitude", "longitude"), latitude ascending and
    longitude in -180..180, in kg/m^2.
    """
    import xarray as xr

    ds = xr.open_dataset(nc_path)

    var = _first_present(_TCWV_NAMES, ds.variables, "total column water vapour")
    da = ds[var]

    time_name = _first_present(_TIME_NAMES, da.dims, "the time dimension")
    lat_name = _first_present(_LAT_NAMES, da.dims, "latitude")
    lon_name = _first_present(_LON_NAMES, da.dims, "longitude")

    # Drop singleton dims such as `expver` or `number` that CDS sometimes adds,
    # but never the time/lat/lon dims themselves -- a file with a single time
    # step (as the daily-mean Pisgah file has) would otherwise lose it here.
    keep = {time_name, lat_name, lon_name}
    extra = [d for d in da.dims if d not in keep and da.sizes[d] == 1]
    if extra:
        da = da.squeeze(extra, drop=True)
    da = da.drop_vars([c for c in da.coords if c not in da.dims])
    da = da.rename({time_name: "time", lat_name: "latitude", lon_name: "longitude"})

    lons = da["longitude"].values
    if float(np.max(lons)) > 180.0:
        da = da.assign_coords(longitude=(((lons + 180.0) % 360.0) - 180.0))

    # Interpolation requires ascending coordinates; ERA5 ships latitude descending.
    return da.sortby("latitude").sortby("longitude")


def select_field_for_time(da, timestamp_utc: dt.datetime):
    """
    Pick the TCWV field for one acquisition.

    Prefers the step whose UTC calendar date matches the acquisition date --
    the correct behaviour for the daily-mean files shipped with this project.
    When several steps share that date (hourly ERA5), the closest one in time
    wins; when none match, the nearest step overall is used.
    """
    import xarray as xr

    target = np.datetime64(timestamp_utc.replace(tzinfo=None), "ns")
    times = da["time"].values.astype("datetime64[ns]")

    same_date = np.flatnonzero(
        times.astype("datetime64[D]") == target.astype("datetime64[D]")
    )
    if same_date.size:
        pick = int(same_date[np.argmin(np.abs(times[same_date] - target))])
        return da.isel(time=pick), "same-UTC-date"

    nearest = int(np.argmin(np.abs(times - target)))
    return da.isel(time=nearest), "nearest-in-time"


def tcwv_on_grid(
    nc_path: str | Path,
    timestamp_utc: dt.datetime,
    lons: np.ndarray,
    lats: np.ndarray,
) -> tuple:
    """
    Bilinearly interpolate ERA5 TCWV onto arbitrary pixel longitudes and
    latitudes.

    Returns (tcwv_kgm2 array shaped like `lons`, metadata dict describing
    which ERA5 step was used).
    """
    import xarray as xr

    da = open_tcwv(nc_path)
    field, how = select_field_for_time(da, timestamp_utc)

    dims = tuple(f"dim_{i}" for i in range(lons.ndim))
    interpolated = field.interp(
        latitude=xr.DataArray(lats, dims=dims),
        longitude=xr.DataArray(lons, dims=dims),
        method="linear",
    )
    values = np.asarray(interpolated.values, dtype="float64")

    meta = {
        "era5_file": str(Path(nc_path).name),
        "era5_step_utc": str(np.datetime64(field["time"].values, "s")),
        "era5_step_selection": how,
        "acquisition_utc": timestamp_utc.isoformat(),
        "tcwv_kgm2_min": float(np.nanmin(values)),
        "tcwv_kgm2_mean": float(np.nanmean(values)),
        "tcwv_kgm2_max": float(np.nanmax(values)),
    }
    return values, meta


def fetch_era5_tcwv_day(
    date: dt.date,
    bbox_lonlat: tuple,
    out_path: str | Path,
    pad_deg: float = 0.5,
) -> Path:
    """
    Download ERA5 hourly 'total_column_water_vapour' for every hour of
    `date` (UTC) over `bbox_lonlat` = (min_lon, min_lat, max_lon, max_lat).

    Requires `cdsapi` + a configured ~/.cdsapirc. Returns the path to the
    downloaded NetCDF file (skips the request if out_path already exists).
    Use this to replace the daily-mean file with instantaneous hourly fields.
    """
    import cdsapi  # imported lazily so the rest of the package works without it

    out_path = Path(out_path)
    if out_path.exists():
        return out_path

    min_lon, min_lat, max_lon, max_lat = bbox_lonlat
    area = [max_lat + pad_deg, min_lon - pad_deg, min_lat - pad_deg, max_lon + pad_deg]  # N,W,S,E

    c = cdsapi.Client()
    c.retrieve(
        "reanalysis-era5-single-levels",
        {
            "product_type": "reanalysis",
            "variable": "total_column_water_vapour",
            "year": f"{date.year:04d}",
            "month": f"{date.month:02d}",
            "day": f"{date.day:02d}",
            "time": [f"{h:02d}:00" for h in range(24)],
            "area": area,
            "format": "netcdf",
        },
        str(out_path),
    )
    return out_path
