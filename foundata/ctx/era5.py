"""ERA5-Land weather at each home on the diary day, or its month or year.

**Requests.** Each source's home zones are grouped into regions of
touching 1 degree tiles, each with a bounding box. Then:

- **hourly** (``reanalysis-era5-land``): per region and month of dated
  diaries, only the dated days and the UTC day before (east of UTC) or
  after (west) that each home's local day overlaps, a padding day in the next or last month
  in a one-day request of its own;
- **monthly** (``reanalysis-era5-land-monthly-means``): per region and
  up to 10 consecutive years, all months, for diaries with a month but no date, diaries with
  only a year, and the 1991-2020 climatology behind the anomalies.

Each file is reduced at once to per-zone values in the cache
(``<cache>/era5/``), then deleted (extract and discard). Requests already
done are skipped, so a build can be stopped and resumed.

**Zones.** A zone averages the ERA5-Land cells (0.1 degree) whose centres
lie in its polygon, else the valid (land) cell nearest its point, within
``MAX_CELLS`` cells.

**Cache.** Per zone and day: mean, max and min 2 m temperature, mean
apparent temperature, precipitation total, mean wind speed, mean snow
depth, wet hours (> 0.1 mm) in the AM (06-09) and PM (16-20) peaks, and a
3-hourly profile, over the local calendar day. Per zone and month: the
monthly means (ERA5-Land's monthly product has no snow depth). The
1991-2020 months are kept for a future weather auto-fill.

**Values** (``dctx_`` columns, ``to_attributes``; time key in
``dctx_weather_time_res``):

- ``dctx_apparent_c``: mean apparent temperature (Steadman).
- ``dctx_precip_mm``: precipitation total of the day, or the mean daily
  total of the month or year.
- ``dctx_snow``: at least ``SNOW_M`` of snow on the ground (dated days
  only; null for a month or year).

A dated diary takes its day, else its month; an undated one its month,
else the mean of its year's months.
"""

import concurrent.futures as cf
import datetime as dt
import json
import shutil
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr
from loguru import logger

from foundata.ctx import DPREFIX, day
from foundata.gridjoin import zones as zones_mod

SUBDIR = "era5"
HOURLY = "reanalysis-era5-land"
MONTHLY = "reanalysis-era5-land-monthly-means"
VARIABLES = {
    "2m_temperature": "t2m",
    "2m_dewpoint_temperature": "d2m",
    "total_precipitation": "tp",
    "10m_u_component_of_wind": "u10",
    "10m_v_component_of_wind": "v10",
    "snow_depth": "sde",
}
CLIMATOLOGY = (1991, 2020)
PAD_DEG = 0.2
TILE_DEG = 1.0  # homes in touching tiles share a request
YEARS_PER_REQUEST = 10  # monthly means
# from this year, CDS's ERA5-Land monthly means of precipitation are wrong
# for some months (2023 about half: the mean of the field accumulated
# since 00 UTC, not of the daily totals; checked against the hourly
# product, December 2026): monthly precipitation is instead the mean of
# daily totals from the hourly product (its 00 UTC value, the day
# before's total)
HOURLY_PRECIP_SINCE = 2022
PRECIP_FIXED = "precip_from_hourly.json"  # monthly files patched so
MAX_CELLS = 5  # nearest valid cell within this many cells
WET_MM = 0.1
AM_PEAK = range(6, 9)
PM_PEAK = range(16, 20)
SLOTS = range(0, 24, 3)

DAY_COLUMNS = [
    "t2m_mean_c",
    "t2m_max_c",
    "t2m_min_c",
    "apparent_c",
    "precip_mm",
    "wind_ms",
    "snow_depth_m",
    "wet_am_h",
    "wet_pm_h",
    *[f"t2m_h{h:02d}_c" for h in SLOTS],
    *[f"precip_h{h:02d}_mm" for h in SLOTS],
]
# the dctx_ weather columns (the cache keeps every DAY_COLUMNS value)
OUTPUT_COLUMNS = ["apparent_c", "precip_mm", "snow", "weather_time_res"]
# snow on the ground (m) at or above which dctx_snow is true
SNOW_M = 0.01
MONTH_COLUMNS = [
    "t2m_mean_c",
    "apparent_c",
    "precip_mm",
    "wind_ms",
    "snow_depth_m",
]


def value_columns() -> list[str]:
    return [DPREFIX + c for c in OUTPUT_COLUMNS]


# ---------------------------------------------------------------------------
# weather
# ---------------------------------------------------------------------------


def apparent_temperature(t_c, td_c, wind_ms):
    """Steadman's apparent temperature (Australian BoM), °C, from air
    temperature, dew point and wind speed."""
    e = 6.105 * np.exp(17.27 * td_c / (237.7 + td_c))  # vapour pressure, hPa
    return t_c + 0.33 * e - 0.70 * wind_ms - 4.00


def deaccumulate(tp: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Hourly totals from ERA5-Land's precipitation, accumulated since
    00 UTC (the 00 UTC value holds the previous day's total): the value at
    01 UTC is its own hour's; others are the change from the hour before
    (NaN where that hour is missing). *tp*: (zones, times)."""
    hours = (times.astype("datetime64[h]").astype(np.int64)) % 24
    out = np.full_like(tp, np.nan)
    first = hours == 1
    out[:, first] = tp[:, first]
    prev_ok = np.zeros(times.size, bool)
    prev_ok[1:] = np.diff(times).astype("timedelta64[h]").astype(int) == 1
    rest = ~first & prev_ok
    idx = np.flatnonzero(rest)
    out[:, idx] = tp[:, idx] - tp[:, idx - 1]
    return np.clip(out, 0, None)


# ---------------------------------------------------------------------------
# planning
# ---------------------------------------------------------------------------


@dataclass
class Region:
    name: str
    keys: list[str]  # location_keys of its homes
    area: list[float]  # N, W, S, E
    dated: dict[str, set] = field(default_factory=dict)  # "YYYY-MM": dates
    years: set = field(default_factory=set)  # monthly-means years
    tzs: set = field(default_factory=set)  # its homes' time zones


def _components(tiles: set[tuple[int, int]]) -> dict[tuple, int]:
    """Label 8-connected groups of (lat, lon) tiles."""
    label: dict[tuple, int] = {}
    n = 0
    for start in sorted(tiles):
        if start in label:
            continue
        stack = [start]
        label[start] = n
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    t = (y + dy, x + dx)
                    if t in tiles and t not in label:
                        label[t] = n
                        stack.append(t)
        n += 1
    return label


def plan(attributes: pl.DataFrame, locations: pl.DataFrame) -> list[Region]:
    """Regions (groups of nearby homes of one source) and the requests
    each needs for *attributes*' homes.

    Each home zone's bounds, padded by ``PAD_DEG``, mark the
    ``TILE_DEG`` tiles it touches; touching tiles form one region, whose
    box is its zones' padded bounds (not wrapped at the antimeridian).
    Sources are kept apart: they rarely share dated months, and a box
    around two neighbouring countries is mostly wasted."""
    homes = (
        attributes.select("source", "hh_location", "year", "month", "date")
        .drop_nulls(["hh_location", "year"])
        .join(
            locations.select(
                pl.col("location_id").alias("hh_location"), "location_key"
            ),
            on="hh_location",
        )
    )
    regions = []
    for (source,), part in homes.group_by("source", maintain_order=True):
        regions += _source_regions(str(source), part, locations)
    return regions


def _source_regions(
    source: str, homes: pl.DataFrame, locations: pl.DataFrame
) -> list[Region]:
    keys = homes["location_key"].unique().sort()
    rows = locations.filter(pl.col("location_key").is_in(keys.implode()))
    rows = rows.unique("location_key", maintain_order=True)
    zones = zones_mod.from_table(rows.to_arrow())
    ok = zones.located
    key = np.asarray(rows["location_key"].to_list(), dtype=object)[ok]
    tz = np.asarray(day.time_zones(zones.lon[ok], zones.lat[ok]), dtype=object)
    xmin = np.clip(zones.xmin[ok] - PAD_DEG, -180, 180)
    xmax = np.clip(zones.xmax[ok] + PAD_DEG, -180, 180)
    ymin = np.clip(zones.ymin[ok] - PAD_DEG, -90, 90)
    ymax = np.clip(zones.ymax[ok] + PAD_DEG, -90, 90)
    first = []  # one tile per zone, to find its component
    tiles = set()
    for a, b, c, d in zip(ymin, ymax, xmin, xmax):
        ys = range(int(np.floor(a / TILE_DEG)), int(np.floor(b / TILE_DEG)) + 1)
        xs = range(int(np.floor(c / TILE_DEG)), int(np.floor(d / TILE_DEG)) + 1)
        tiles.update((y, x) for y in ys for x in xs)
        first.append((ys[0], xs[0]))
    if not first:
        return []
    label = _components(tiles)
    comp = np.array([label[t] for t in first])
    regions = []
    for n in np.unique(comp):
        m = comp == n
        r = lambda v, f: float(f(round(v * 10, 6)) / 10)  # noqa: E731
        area = [
            r(ymax[m].max(), np.ceil),
            r(xmin[m].min(), np.floor),
            r(ymin[m].min(), np.floor),
            r(xmax[m].max(), np.ceil),
        ]
        corner = f"{area[0]:+06.1f}{area[1]:+07.1f}".replace(".", "p")
        region = Region(f"{source}_{corner}", sorted(key[m].tolist()), area)
        region.tzs = {t for t in tz[m] if t}
        part = homes.filter(pl.col("location_key").is_in(region.keys))
        for d in part["date"].drop_nulls().unique().to_list():
            region.dated.setdefault(f"{d.year}-{d.month:02d}", set()).add(d)
        undated = part.filter(pl.col("date").is_null())
        region.years |= set(undated["year"].unique().to_list())
        region.years |= set(range(CLIMATOLOGY[0], CLIMATOLOGY[1] + 1))
        regions.append(region)
    return regions


def _chunks(years: set, size: int) -> list[list[int]]:
    """Sorted *years* in runs of consecutive years, at most *size* each."""
    out: list[list[int]] = []
    for y in sorted(years):
        if out and y == out[-1][-1] + 1 and len(out[-1]) < size:
            out[-1].append(y)
        else:
            out.append([y])
    return out


def _hourly(days: list[dt.date], area: list[float]) -> dict:
    """An hourly request for *days*, all in one month."""
    return {
        "variable": list(VARIABLES),
        "year": [f"{days[0].year}"],
        "month": [f"{days[0].month:02d}"],
        "day": sorted({f"{d.day:02d}" for d in days}),
        "time": [f"{h:02d}:00" for h in range(24)],
        "area": area,
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


def _padding(date: dt.date, region: Region) -> list[int]:
    """The UTC days (relative to *date*) that the local *date* of the
    region's homes overlaps: the day before east of UTC, after west."""
    offsets = {round(day.utc_offset_h(t, date)) for t in region.tzs} or {0}
    return [0] + [-1] * (max(offsets) > 0) + [1] * (min(offsets) < 0)


def _precip_parts(years: list[int], area: list[float]) -> list[dict]:
    """Hourly-product requests for the daily precipitation totals of
    *years* from ``HOURLY_PRECIP_SINCE`` (00 UTC values of every day, and
    1 January after the last year once it is past)."""
    recent = [y for y in years if y >= HOURLY_PRECIP_SINCE]
    base = {
        "dataset": HOURLY,
        "variable": ["total_precipitation"],
        "time": ["00:00"],
        "area": area,
        "data_format": "netcdf",
        "download_format": "unarchived",
    }
    parts = [
        base
        | {
            "year": [str(y)],
            "month": [f"{m:02d}" for m in range(1, 13)],
            "day": [f"{d:02d}" for d in range(1, 32)],
        }
        for y in recent
    ]
    if recent and dt.date(max(recent) + 1, 1, 1) < dt.date.today():
        parts.append(
            base
            | {"year": [str(max(recent) + 1)], "month": ["01"], "day": ["01"]}
        )
    return parts


def requests(region: Region) -> list[dict]:
    """The work items of *region*, each with ``id``, ``dataset`` and
    ``parts`` (CDS requests fetched together; ``month`` for hourly ones).

    An hourly item covers the diary dates of one month, each padded by
    the UTC day before or after that its local day overlaps: the days in the
    month in one request, a padding day in a neighbouring month in a
    one-day request of its own (CDS asks for every combination of the
    listed years, months and days, so one request would take two whole
    months)."""
    out = []
    for month, dates in sorted(region.dated.items()):
        padded = {
            d + dt.timedelta(days=k) for d in dates for k in _padding(d, region)
        }
        y, m = map(int, month.split("-"))
        inside = sorted(d for d in padded if (d.year, d.month) == (y, m))
        edges = sorted(d for d in padded if (d.year, d.month) != (y, m))
        out.append(
            {
                "id": f"{region.name}_day_{month}",
                "dataset": HOURLY,
                "parts": [_hourly(inside, region.area)]
                + [_hourly([d], region.area) for d in edges],
                "month": month,
            }
        )
    for years in _chunks(region.years, YEARS_PER_REQUEST):
        out.append(
            {
                "id": f"{region.name}_month_{years[0]}-{years[-1]}",
                "dataset": MONTHLY,
                "precip_parts": _precip_parts(years, region.area),
                "parts": [
                    {
                        "product_type": ["monthly_averaged_reanalysis"],
                        "variable": list(VARIABLES),
                        "year": [str(y) for y in years],
                        "month": [f"{m:02d}" for m in range(1, 13)],
                        "time": ["00:00"],
                        "area": region.area,
                        "data_format": "netcdf",
                        "download_format": "unarchived",
                    }
                ],
            }
        )
    return out


# ---------------------------------------------------------------------------
# zones on the ERA5-Land grid
# ---------------------------------------------------------------------------


def zone_cells(
    zones: zones_mod.Zones, lat: np.ndarray, lon: np.ndarray, valid: np.ndarray
) -> list[np.ndarray]:
    """Per zone, the flat indices of the (lat, lon) grid's valid cells it
    averages (empty: none within ``MAX_CELLS``)."""
    import shapely

    out = []
    for i in range(len(zones)):
        if not zones.located[i]:
            out.append(np.empty(0, np.int64))
            continue
        cells = np.empty(0, np.int64)
        if not zones.is_point[i]:
            rows = np.flatnonzero(
                (lat >= zones.ymin[i]) & (lat <= zones.ymax[i])
            )
            cols = np.flatnonzero(
                (lon >= zones.xmin[i]) & (lon <= zones.xmax[i])
            )
            if rows.size and cols.size:
                rr, cc = np.meshgrid(rows, cols, indexing="ij")
                inside = shapely.contains_xy(
                    zones.geometry[i], lon[cc].ravel(), lat[rr].ravel()
                )
                flat = (rr.ravel() * lon.size + cc.ravel())[inside]
                cells = flat[valid.ravel()[flat]]
        if not cells.size:
            r = int(np.argmin(np.abs(lat - zones.lat[i])))
            c = int(np.argmin(np.abs(lon - zones.lon[i])))
            r0, r1 = max(r - MAX_CELLS, 0), min(r + MAX_CELLS + 1, lat.size)
            c0, c1 = max(c - MAX_CELLS, 0), min(c + MAX_CELLS + 1, lon.size)
            sub = valid[r0:r1, c0:c1]
            if sub.any():
                rr, cc = np.nonzero(sub)
                d = (lat[r0 + rr] - zones.lat[i]) ** 2 + (
                    (lon[c0 + cc] - zones.lon[i])
                    * np.cos(np.radians(zones.lat[i]))
                ) ** 2
                k = int(np.argmin(d))
                cells = np.array([(r0 + rr[k]) * lon.size + (c0 + cc[k])])
        out.append(cells)
    return out


def zone_series(data: np.ndarray, cells: list[np.ndarray]) -> np.ndarray:
    """(zones, times): each zone's mean over its cells of *data* (times,
    lat, lon); NaN for a zone with none."""
    flat = data.reshape(data.shape[0], -1)
    out = np.full((len(cells), data.shape[0]), np.nan)
    for i, c in enumerate(cells):
        if c.size:
            out[i] = np.nanmean(flat[:, c], axis=1)
    return out


# ---------------------------------------------------------------------------
# extraction
# ---------------------------------------------------------------------------


def _open_file(path: Path) -> xr.Dataset:
    """A downloaded file. CDS sometimes sends a zip of several NetCDF
    files (snow depth apart from the other variables, which have an
    ensemble dimension), even when asked for one file: they are merged."""
    if not zipfile.is_zipfile(path):
        return xr.open_dataset(path)
    tmp = path.with_name(path.name + ".unzipped")
    tmp.mkdir(exist_ok=True)
    try:
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.endswith(".nc")]
            for n in names:
                z.extract(n, tmp)
        parts = []
        for n in names:
            with xr.open_dataset(tmp / n) as d:
                parts.append(
                    d.drop_vars(["number", "expver"], errors="ignore").load()
                )
        return xr.merge(parts, compat="override", join="outer")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _open(
    paths: Path | list[Path],
) -> tuple[xr.Dataset, np.ndarray, np.ndarray, np.ndarray]:
    """One or more files of one box, joined along time."""
    parts = []
    for path in [paths] if isinstance(paths, Path) else paths:
        ds = _open_file(path)
        time_name = "valid_time" if "valid_time" in ds.dims else "time"
        parts.append(ds.rename({time_name: "time"}))
    ds = (parts[0] if len(parts) == 1 else xr.concat(parts, "time")).sortby(
        "time"
    )
    return (
        ds,
        ds["latitude"].values,
        ds["longitude"].values,
        ds["time"].values.astype("datetime64[h]"),
    )


def _series(ds: xr.Dataset, var: str, cells: list[np.ndarray]) -> np.ndarray:
    """Zone series of *var*, all NaN if the file lacks it (CDS sometimes
    drops snow depth from a NetCDF conversion)."""
    if var not in ds:
        logger.debug(f"ctx era5: no {var} in the file; its values are null")
        return np.full((len(cells), ds.sizes["time"]), np.nan)
    return zone_series(ds[var].values, cells)


def _zones(locations: pl.DataFrame, keys: list[str]) -> tuple:
    rows = locations.filter(pl.col("location_key").is_in(keys))
    return rows, zones_mod.from_table(rows.to_arrow())


def _local_day(
    hours: np.ndarray, tz: str | None, date: dt.date
) -> np.ndarray | None:
    """Indices into *hours* (UTC, as integer hours) of the 24 hours of the
    local *date* in time zone *tz* (UTC if unknown); None if any is
    missing."""
    offset = round(day.utc_offset_h(tz, date)) if tz else 0
    start = np.datetime64(date, "h").astype(np.int64) - offset
    need = np.arange(start, start + 24)
    idx = np.searchsorted(hours, need)
    if idx[-1] >= hours.size or not np.array_equal(hours[idx], need):
        return None
    return idx


def extract_snow(
    path: Path | list[Path],
    locations: pl.DataFrame,
    wanted: pl.DataFrame,
) -> pl.DataFrame:
    """``snow_depth_m`` (mean over the local day) per (``location_key``,
    ``date``) in *wanted*, from hourly files holding snow depth only."""
    ds, lat, lon, times = _open(path)
    rows, zones = _zones(locations, wanted["location_key"].unique().to_list())
    if "sde" not in ds:
        ds.close()
        raise ValueError("no snow depth in the file")
    valid = ~np.isnan(ds["sde"].isel(time=0).values)
    cells = zone_cells(zones, lat, lon, valid)
    sde = zone_series(ds["sde"].values, cells)
    ds.close()
    zone_of = {k: i for i, k in enumerate(rows["location_key"].to_list())}
    tz = dict(
        zip(
            rows["location_key"].to_list(),
            day.time_zones(rows["lon"].to_numpy(), rows["lat"].to_numpy()),
        )
    )
    hours = times.astype(np.int64)
    keys, dates, depth = [], [], []
    for key, date in wanted.select("location_key", "date").iter_rows():
        idx = _local_day(hours, tz[key], date)
        if idx is None or key not in zone_of:
            continue
        v = sde[zone_of[key], idx]
        if np.isnan(v).all():
            continue
        keys.append(key)
        dates.append(date)
        depth.append(max(float(np.nanmean(v)), 0.0))
    return pl.DataFrame(
        {"location_key": keys, "date": dates, "snow_depth_m": depth},
        schema={
            "location_key": pl.String,
            "date": pl.Date,
            "snow_depth_m": pl.Float32,
        },
    )


def extract_precip_totals(
    path: Path | list[Path], locations: pl.DataFrame, keys: list[str]
) -> pl.DataFrame:
    """``precip_mm`` per (``location_key``, ``year``, ``month``): the mean
    daily total over the complete UTC months in hourly files of 00 UTC
    precipitation (each the total of the day before)."""
    ds, lat, lon, times = _open(path)
    rows, zones = _zones(locations, keys)
    valid = ~np.isnan(ds["tp"].isel(time=0).values)
    cells = zone_cells(zones, lat, lon, valid)
    tp = zone_series(ds["tp"].values, cells)
    ds.close()
    at00 = times.astype("datetime64[h]").astype(np.int64) % 24 == 0
    days = (
        times[at00].astype("datetime64[D]") - np.timedelta64(1, "D")
    ).astype("datetime64[D]")
    table = pl.DataFrame(
        {
            "location_key": np.repeat(
                rows["location_key"].to_numpy(), days.size
            ),
            "date": np.tile(days, len(rows)),
            "total": (tp[:, at00] * 1000).ravel(),
        }
    ).drop_nans("total")
    return (
        table.with_columns(
            year=pl.col("date").dt.year().cast(pl.Int32),
            month=pl.col("date").dt.month().cast(pl.Int32),
        )
        .group_by("location_key", "year", "month")
        .agg(
            pl.col("total").mean().cast(pl.Float32).alias("precip_mm"),
            pl.len().alias("days"),
            pl.col("date").first().dt.month_end().dt.day().alias("in_month"),
        )
        .filter(pl.col("days") == pl.col("in_month"))
        .drop("days", "in_month")
    )


def patch_precip(table: pl.DataFrame, totals: pl.DataFrame) -> pl.DataFrame:
    """*table* (a monthly cache file) with ``precip_mm`` from *totals*
    where it has them."""
    return (
        table.join(
            totals.rename({"precip_mm": "_p"}),
            on=["location_key", "year", "month"],
            how="left",
        )
        .with_columns(
            pl.coalesce("_p", "precip_mm").cast(pl.Float32).alias("precip_mm")
        )
        .drop("_p")
    )


def fill_snow(table: pl.DataFrame, snow: pl.DataFrame) -> pl.DataFrame:
    """*table* (a daily cache file) with its missing (NaN or null)
    ``snow_depth_m`` taken from *snow*."""
    return (
        table.join(
            snow.rename({"snow_depth_m": "_snow"}),
            on=["location_key", "date"],
            how="left",
        )
        .with_columns(
            pl.col("snow_depth_m")
            .fill_nan(None)
            .fill_null(pl.col("_snow"))
            .fill_null(float("nan"))
            .cast(pl.Float32)
        )
        .drop("_snow")
    )


def extract_hourly(
    path: Path | list[Path],
    locations: pl.DataFrame,
    wanted: pl.DataFrame,
) -> pl.DataFrame:
    """Daily values per (``location_key``, ``date``) in *wanted*, from
    hourly files covering them (a date missing an hour is skipped)."""
    ds, lat, lon, times = _open(path)
    rows, zones = _zones(locations, wanted["location_key"].unique().to_list())
    valid = ~np.isnan(ds["t2m"].isel(time=0).values)
    cells = zone_cells(zones, lat, lon, valid)
    series = {v: _series(ds, v, cells) for v in VARIABLES.values()}
    ds.close()
    series["tp"] = deaccumulate(series["tp"], times)
    zone_of = {k: i for i, k in enumerate(rows["location_key"].to_list())}
    tz = dict(
        zip(
            rows["location_key"].to_list(),
            day.time_zones(rows["lon"].to_numpy(), rows["lat"].to_numpy()),
        )
    )
    hours = times.astype(np.int64)
    records = []
    for key, date in wanted.select("location_key", "date").iter_rows():
        i = zone_of[key]
        idx = _local_day(hours, tz[key], date)
        if idx is None:
            continue  # an hour of the local day is not in the file
        t = series["t2m"][i, idx] - 273.15
        if np.isnan(t).all():
            continue
        td = series["d2m"][i, idx] - 273.15
        wind = np.hypot(series["u10"][i, idx], series["v10"][i, idx])
        rain = series["tp"][i, idx] * 1000
        rec = {
            "location_key": key,
            "date": date,
            "t2m_mean_c": np.nanmean(t),
            "t2m_max_c": np.nanmax(t),
            "t2m_min_c": np.nanmin(t),
            "apparent_c": np.nanmean(apparent_temperature(t, td, wind)),
            "precip_mm": np.nansum(rain) if not np.isnan(rain).all() else None,
            "wind_ms": np.nanmean(wind),
            "snow_depth_m": max(np.nanmean(series["sde"][i, idx]), 0.0),
            "wet_am_h": float((rain[list(AM_PEAK)] > WET_MM).sum()),
            "wet_pm_h": float((rain[list(PM_PEAK)] > WET_MM).sum()),
        }
        for h in SLOTS:
            rec[f"t2m_h{h:02d}_c"] = np.nanmean(t[h : h + 3])
            rec[f"precip_h{h:02d}_mm"] = np.nansum(rain[h : h + 3])
        records.append(rec)
    schema = {"location_key": pl.String, "date": pl.Date} | {
        c: pl.Float32 for c in DAY_COLUMNS
    }
    return pl.DataFrame(records, schema=schema, strict=False)


def extract_monthly(
    path: Path, locations: pl.DataFrame, keys: list[str]
) -> pl.DataFrame:
    """Monthly means per (``location_key``, ``year``, ``month``)."""
    ds, lat, lon, times = _open(path)
    rows, zones = _zones(locations, keys)
    valid = ~np.isnan(ds["t2m"].isel(time=0).values)
    cells = zone_cells(zones, lat, lon, valid)
    s = {v: _series(ds, v, cells) for v in VARIABLES.values()}
    ds.close()
    t = s["t2m"] - 273.15
    wind = np.hypot(s["u10"], s["v10"])
    months = times.astype("datetime64[M]").astype(int)
    out = {
        "location_key": np.repeat(rows["location_key"].to_numpy(), len(times)),
        "year": np.tile(months // 12 + 1970, len(rows)),
        "month": np.tile(months % 12 + 1, len(rows)),
        "t2m_mean_c": t.ravel(),
        "apparent_c": apparent_temperature(t, s["d2m"] - 273.15, wind).ravel(),
        "precip_mm": (s["tp"] * 1000).ravel(),
        "wind_ms": wind.ravel(),
        "snow_depth_m": np.clip(s["sde"], 0, None).ravel(),
    }
    return (
        pl.DataFrame(out)
        .with_columns(
            pl.col("year", "month").cast(pl.Int32),
            pl.col(MONTH_COLUMNS).cast(pl.Float32).fill_nan(None),
        )
        .drop_nulls("t2m_mean_c")
    )


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------


# netCDF/HDF5 reading is not thread-safe: downloads run in parallel,
# extraction one at a time
EXTRACT_LOCK = threading.Lock()


def _retrieve(dataset: str, request: dict, target: Path) -> Path:
    import cdsapi

    if target.exists():  # from an interrupted build
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    cdsapi.Client(quiet=True, progress=False).retrieve(
        dataset, request, str(tmp)
    )
    tmp.replace(target)
    return target


PRECIP_LOCK = threading.Lock()


def _precip_fixed(out: Path) -> set[str]:
    path = out / "month" / PRECIP_FIXED
    return set(json.loads(path.read_text())) if path.exists() else set()


def _mark_precip_fixed(out: Path, rid: str) -> None:
    with PRECIP_LOCK:
        done = _precip_fixed(out) | {rid}
        (out / "month" / PRECIP_FIXED).write_text(json.dumps(sorted(done)))


def _lacks_snow(path: Path) -> bool:
    """Whether a daily cache file has rows without snow depth."""
    s = pl.read_parquet(path, columns=["snow_depth_m"])["snow_depth_m"]
    return bool(s.is_nan().any() or s.is_null().any())


def build(
    attributes: pl.DataFrame,
    locations: pl.DataFrame,
    cache: Path,
    workers: int = 4,
    limit: int | None = None,
    snow_only: bool = False,
    precip_only: bool = False,
) -> None:
    """Fetch and extract every request the homes of *attributes* need
    that is not already in the cache (*limit*: at most that many).

    With *snow_only*, instead re-request snow depth alone for the daily
    files that lack it (CDS sometimes drops it from a file) and fill it
    in. With *precip_only*, instead patch the monthly files' precipitation
    from ``HOURLY_PRECIP_SINCE`` with daily totals (new monthly files get
    it as they are built)."""
    out = cache / SUBDIR
    (out / "day").mkdir(parents=True, exist_ok=True)
    (out / "month").mkdir(parents=True, exist_ok=True)
    regions = plan(attributes, locations)
    dated = (
        attributes.filter(pl.col("date").is_not_null())
        .select("hh_location", "date", "source")
        .unique()
        .join(
            locations.select(
                pl.col("location_id").alias("hh_location"), "location_key"
            ),
            on="hh_location",
        )
    )
    todo = []
    for region in regions:
        for req in requests(region):
            kind = "day" if req["dataset"] == HOURLY else "month"
            path = out / kind / f"{req['id']}.parquet"
            if precip_only:
                if (
                    kind == "month"
                    and path.exists()
                    and req["precip_parts"]
                    and req["id"] not in _precip_fixed(out)
                ):
                    todo.append(
                        (region, req | {"parts": req["precip_parts"]}, "precip")
                    )
            elif snow_only:
                if kind == "day" and path.exists() and _lacks_snow(path):
                    snow = [
                        p | {"variable": ["snow_depth"]} for p in req["parts"]
                    ]
                    todo.append((region, req | {"parts": snow}, "snow"))
            elif not path.exists():
                if kind == "month":
                    req = req | {"parts": req["parts"] + req["precip_parts"]}
                todo.append((region, req, kind))
    logger.info(f"ctx era5: {len(regions)} regions, {len(todo)} requests to do")
    # monthly means first: few requests, and every diary gets at least
    # its month's or year's weather and the climatology
    todo.sort(key=lambda item: item[2] != "month")
    if limit is not None:
        todo = todo[:limit]

    def run(item):
        region, req, kind = item
        t0 = time.perf_counter()
        prefix = {"snow": "snow_", "precip": "precip_"}.get(kind, "")
        with cf.ThreadPoolExecutor(len(req["parts"])) as parts:
            paths = list(
                parts.map(
                    lambda k: _retrieve(
                        req["parts"][k].get("dataset", req["dataset"]),
                        {
                            a: v
                            for a, v in req["parts"][k].items()
                            if a != "dataset"
                        },
                        out / "downloads" / f"{req['id']}_{prefix}{k}.nc",
                    ),
                    range(len(req["parts"])),
                )
            )
        if kind in ("day", "snow"):
            y, m = map(int, req["month"].split("-"))
            wanted = (
                dated.filter(
                    pl.col("location_key").is_in(region.keys)
                    & (pl.col("date").dt.year() == y)
                    & (pl.col("date").dt.month() == m)
                )
                .select("location_key", "date")
                .unique()
            )
            if kind == "snow":
                with EXTRACT_LOCK:
                    snow = extract_snow(paths, locations, wanted)
                target = out / "day" / f"{req['id']}.parquet"
                table = fill_snow(pl.read_parquet(target), snow)
                tmp = target.with_suffix(".part")
                table.write_parquet(tmp)
                tmp.replace(target)
                for path in paths:
                    path.unlink(missing_ok=True)
                return req["id"], snow.height, time.perf_counter() - t0
            with EXTRACT_LOCK:
                table = extract_hourly(paths, locations, wanted)
        elif kind == "precip":
            with EXTRACT_LOCK:
                totals = extract_precip_totals(paths, locations, region.keys)
            target = out / "month" / f"{req['id']}.parquet"
            table = patch_precip(pl.read_parquet(target), totals)
            tmp = target.with_suffix(".part")
            table.write_parquet(tmp)
            tmp.replace(target)
            _mark_precip_fixed(out, req["id"])
            for path in paths:
                path.unlink(missing_ok=True)
            return req["id"], totals.height, time.perf_counter() - t0
        else:
            with EXTRACT_LOCK:
                table = extract_monthly(paths[0], locations, region.keys)
                if len(paths) > 1:
                    totals = extract_precip_totals(
                        paths[1:], locations, region.keys
                    )
                    table = patch_precip(table, totals)
            if len(paths) > 1:
                _mark_precip_fixed(out, req["id"])
        table.write_parquet(out / kind / f"{req['id']}.parquet")
        for path in paths:
            path.unlink(missing_ok=True)
        return req["id"], table.height, time.perf_counter() - t0

    done = 0
    with cf.ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(run, item) for item in todo]
        for f in cf.as_completed(futures):
            try:
                rid, n, secs = f.result()
                done += 1
                logger.info(
                    f"ctx era5 [{done}/{len(todo)}] {rid}: {n} rows in "
                    f"{secs:.0f}s"
                )
            except Exception as e:  # keep going; a rerun retries it
                logger.warning(f"ctx era5: a request failed: {e}")


# ---------------------------------------------------------------------------
# join
# ---------------------------------------------------------------------------


def _dtype(col: str):
    if col.endswith("res"):
        return pl.String
    return pl.Boolean if col == DPREFIX + "snow" else pl.Float32


def _read_all(folder: Path) -> pl.DataFrame | None:
    files = sorted(folder.glob("*.parquet"))
    if not files:
        return None
    return pl.concat([pl.read_parquet(f) for f in files], how="vertical")


def to_attributes(
    attributes: pl.DataFrame, locations: pl.DataFrame, cache: Path
) -> pl.DataFrame:
    """*attributes* with the weather ``dctx_`` columns from the cache:
    by date where known, else by month, else by year (null where the
    cache has nothing)."""
    names = value_columns()
    attributes = attributes.drop([c for c in names if c in attributes.columns])
    daily = _read_all(cache / SUBDIR / "day")
    monthly = _read_all(cache / SUBDIR / "month")
    keys = attributes.select("hh_location", "year", "month", "date").join(
        locations.select(
            pl.col("location_id").alias("hh_location"), "location_key"
        ),
        on="hh_location",
        how="left",
    )
    # the calendar month of each diary: its date's, else its month
    pairs = keys.unique().with_columns(
        _m=pl.coalesce(pl.col("date").dt.month(), pl.col("month")).cast(
            pl.Int32
        )
    )
    if daily is None and monthly is None:
        logger.warning("ctx era5: nothing cached (foundata ctx build --era5)")
        return attributes.with_columns(
            [pl.lit(None, _dtype(c)).alias(c) for c in names]
        )
    day_part = month_part = year_part = None
    if daily is not None:
        daily = daily.unique(["location_key", "date"])
        day_part = (
            pairs.filter(pl.col("date").is_not_null())
            .join(daily, on=["location_key", "date"], how="inner")
            .with_columns(
                # NaN: the file had no snow depth (unknown, not snow;
                # polars orders NaN above every number)
                snow=pl.col("snow_depth_m").fill_nan(None) >= SNOW_M,
                weather_time_res=pl.lit("day"),
            )
        )
    if monthly is not None:
        monthly = monthly.unique(["location_key", "year", "month"]).rename(
            {"month": "_m"}
        )
        # undated diaries with a month, and dated ones with no daily values
        by_month = pairs.filter(pl.col("_m").is_not_null())
        if day_part is not None:
            by_month = by_month.join(
                day_part.select("location_key", "date"),
                on=["location_key", "date"],
                how="anti",
                nulls_equal=False,
            )
        month_part = by_month.join(
            monthly, on=["location_key", "year", "_m"], how="inner"
        ).with_columns(weather_time_res=pl.lit("month"))
        yearly = monthly.group_by("location_key", "year").agg(
            pl.col(MONTH_COLUMNS).mean()
        )
        year_part = (
            pairs.filter(pl.col("date").is_null() & pl.col("month").is_null())
            .join(yearly, on=["location_key", "year"], how="inner")
            .with_columns(weather_time_res=pl.lit("year"))
        )
    key_cols = ["hh_location", "year", "month", "date"]
    parts = []
    for part in (day_part, month_part, year_part):
        if part is None or not part.height:
            continue
        if "snow" not in part.columns:  # monthly means have no snow depth
            part = part.with_columns(snow=pl.lit(None, pl.Boolean))
        parts.append(
            part.select(
                *key_cols,
                *[
                    pl.col(c).cast(pl.Float32).alias(DPREFIX + c)
                    for c in ("apparent_c", "precip_mm")
                ],
                pl.col("snow").alias(DPREFIX + "snow"),
                pl.col("weather_time_res").alias(DPREFIX + "weather_time_res"),
            )
        )
    if not parts:
        values = pl.DataFrame(
            schema={
                "hh_location": attributes.schema["hh_location"],
                "year": attributes.schema["year"],
                "month": attributes.schema["month"],
                "date": pl.Date,
                **{c: _dtype(c) for c in names},
            }
        )
    else:
        values = pl.concat(parts, how="vertical_relaxed").unique(key_cols)
    values = values.with_columns(
        pl.col("year").cast(attributes.schema["year"]),
        pl.col("month").cast(attributes.schema["month"]),
    )
    out = attributes.join(
        values,
        on=key_cols,
        how="left",
        nulls_equal=True,
        maintain_order="left",
    )
    n = out.filter(
        pl.col("hh_location").is_not_null()
        & pl.col(DPREFIX + "weather_time_res").is_null()
    ).height
    if n:
        logger.warning(
            f"ctx era5: {n} rows with a home but no cached weather "
            "(foundata ctx build --era5)"
        )
    return out
