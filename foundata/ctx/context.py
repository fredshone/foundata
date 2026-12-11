"""Conditional variables for generation: the ``lctx_`` and ``dctx_``
values for a person's day at a coordinate (see docs/ctx.md).

``at(lon, lat, day, ...)`` looks the coordinate up in the world grid
(``grid.lookup``: the nearest populated cell, and its country), computes
the calendar and solar ``dctx_`` columns for the day there (``day``), and
takes the weather as given: there is no weather lookup yet. Nothing is
downloaded.
"""

import datetime as dt
from pathlib import Path

import polars as pl

from foundata.ctx import DPREFIX, day, grid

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
    for *date* at (*lon*, *lat*). Weather columns are null unless given."""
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
    given = any(v is not None for v in (apparent_c, precip_mm, snow))
    weather = {
        DPREFIX + "apparent_c": apparent_c,
        DPREFIX + "precip_mm": precip_mm,
        DPREFIX + "snow": snow,
        DPREFIX + "weather_time_res": "day" if given else None,
    }
    return {
        "year": date.year,
        "month": date.month,
        "day": DAYS[date.weekday()],
        "date": date,
        "country": loc.pop("iso3"),
        **loc,
        **daily,
        **weather,
    }
