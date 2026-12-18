"""Conditional variables for generation: the ``lctx_`` and ``dctx_``
values for a person's day at a coordinate (see docs/ctx.md).

``at(lon, lat, day, ...)`` looks the coordinate up in the world grid
(``grid.lookup``: the nearest populated cell, and its country), computes
the calendar and solar ``dctx_`` columns for the day there (``day``), and
takes the weather as given; weather not given comes from the grid's
climate defaults (``climate``: the year's typical weather there). The
``wt_`` columns come from the WorldTensor layers in the same cache
(``worldtensor``). Nothing is downloaded. How inference gets each column
is in the context schema (``schema``, docs/context_schema.md).
"""

import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl

from foundata.ctx import DEFAULT_CACHE, DPREFIX, climate, country, day, grid
from foundata.gridjoin import worldtensor as wt

DAYS = [
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
]


def at(
    lon: float,
    lat: float,
    date: dt.date,
    apparent_c: float | None = None,
    precip_mm: float | None = None,
    snow: bool | None = None,
    cache: Path | None = None,
) -> dict:
    """``year``, ``month``, ``day`` (day of week), ``date``, ``country``
    (ISO 3166 alpha-3), the cell, and every ``lctx_`` and ``dctx_`` value
    for *date* at (*lon*, *lat*). Weather not given takes the climate
    defaults (``weather``)."""
    loc = grid.lookup([lon], [lat], date.year, cache=cache).row(0, named=True)
    pairs = pl.DataFrame(
        {
            "lon": [loc["cell_lon"]],
            "lat": [loc["cell_lat"]],
            "country": [loc["iso3"]],
            "year": [date.year],
            "month": [date.month],
            "date": [date],
        },
        schema_overrides={"country": pl.String},
    )
    daily = day.compute(pairs).select(day.value_columns()).row(0, named=True)
    return {
        "year": date.year,
        "month": date.month,
        "day": DAYS[date.weekday()],
        "date": date,
        "country": loc["iso3"],
        **{k: v for k, v in loc.items() if k != "iso3"},
        **countries(loc["iso3"], date.year, date.month, cache),
        **worldtensor(lon, lat, date.year, cache),
        **daily,
        **weather(lon, lat, apparent_c, precip_mm, snow, cache),
    }


def countries(
    iso3: str | None,
    year: int,
    month: int | None = None,
    cache: Path | None = None,
) -> dict:
    """The country ``lctx_`` columns for country *iso3* in *year* (and
    *month*, for fuel prices), from ``country/`` in the cache; null where
    there is no value, no country or no such folder."""
    cache = Path(cache or DEFAULT_CACHE).expanduser()
    names = country.value_columns()
    if iso3 is None or not (cache / country.SUBDIR / "annual.parquet").exists():
        return {c: None for c in names}
    keys = pl.DataFrame(
        {"iso3": [iso3], "year": [year], "month": [month]},
        schema={"iso3": pl.String, "year": pl.Int64, "month": pl.Int64},
    )
    row = country.values_for(keys, cache).row(0, named=True)
    return {c: row.get(c) for c in names}


def worldtensor(
    lon: float, lat: float, year: int, cache: Path | None = None
) -> dict:
    """The ``wt_`` columns at (*lon*, *lat*) in *year* (the nearest cached
    year), from ``worldtensor/`` in the cache; null where there is no
    value or no such folder."""
    cols = wt.point_values(
        [lon], [lat], [year], Path(cache or DEFAULT_CACHE).expanduser()
    )
    if cols is None:
        return {c: None for c in wt.value_columns()}
    return {c: None if np.isnan(v[0]) else float(v[0]) for c, v in cols.items()}


def weather(
    lon: float,
    lat: float,
    apparent_c: float | None = None,
    precip_mm: float | None = None,
    snow: bool | None = None,
    cache: Path | None = None,
) -> dict:
    """The ``dctx_`` weather columns at (*lon*, *lat*): the values given,
    the rest from the climate defaults. With none given, the defaults
    stand for the year (``weather_time_res`` "year", as the training rows
    with yearly weather; snow unknown); with any given, the day ("day").
    Without a climate layer, values not given are null."""
    given = any(v is not None for v in (apparent_c, precip_mm, snow))
    default = climate.normal([lon], [lat], cache=cache)
    if default is not None:
        if apparent_c is None:
            apparent_c = float(default["apparent_c"][0])
        if precip_mm is None:
            precip_mm = float(default["precip_mm"][0])
    res = "day" if given else ("year" if default is not None else None)
    return {
        DPREFIX + "apparent_c": apparent_c,
        DPREFIX + "precip_mm": precip_mm,
        DPREFIX + "snow": snow,
        DPREFIX + "weather_time_res": res,
    }
