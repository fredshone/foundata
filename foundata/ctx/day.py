"""Calendar and solar conditions on the diary day at the home location.

Each value uses the most precise time key a row has, recorded in a
``*_time_res`` column:

- **date**: that day (``day``).
- **year and month**, no date: the average over the days of that month
  (daylight), or the UTC offset in force on most of its days (solar
  offset) (``month``).
- **year only**: no daylight; the solar offset at standard time
  (``year``).

Columns:

- ``dctx_day_length_h``: hours from sunrise to sunset.
- ``dctx_dark_am_h``, ``dctx_dark_pm_h``: hours of darkness, by local
  clock time, in the morning (06-09) and evening (16-20) peaks.
- ``dctx_daylight_time_res``: ``day`` or ``month`` (null: no daylight).
- ``dctx_solar_offset_h``: the UTC offset in force (DST included) minus
  longitude / 15: how far clocks run ahead of local mean solar time.
- ``dctx_solar_offset_time_res``: ``day``, ``month`` or ``year``.
- ``dctx_public_holiday``, ``dctx_bridge_day``: whether the diary date is a
  national public holiday (python-holidays), or a weekday between a
  holiday and a weekend; null without a date.

Sunrise and sunset use the NOAA approximations (refraction included, to
about a minute); the time zone of the home point comes from
timezonefinder and its offsets from the IANA database (zoneinfo).
"""

import calendar
import datetime as dt
import functools
from zoneinfo import ZoneInfo

import holidays
import numpy as np
import polars as pl
from loguru import logger

from foundata.ctx import DPREFIX

AM_PEAK = (6.0, 9.0)
PM_PEAK = (16.0, 20.0)

# foundata country codes -> ISO 3166-1 alpha-2, for python-holidays
COUNTRY_ISO2 = {
    "ar": "AR",
    "aus": "AU",
    "br": "BR",
    "cl": "CL",
    "fr": "FR",
    "ind": "IN",
    "kr": "KR",
    "mng": "MN",
    "mx": "MX",
    "nl": "NL",
    "uk": "GB",
    "usa": "US",
    "uy": "UY",
}

COLUMNS = {
    "day_length_h": pl.Float32,
    "dark_am_h": pl.Float32,
    "dark_pm_h": pl.Float32,
    "daylight_time_res": pl.String,
    "solar_offset_h": pl.Float32,
    "solar_offset_time_res": pl.String,
    "public_holiday": pl.Boolean,
    "bridge_day": pl.Boolean,
}


def value_columns() -> list[str]:
    return [DPREFIX + c for c in COLUMNS]


# ---------------------------------------------------------------------------
# sun
# ---------------------------------------------------------------------------


def sun_times(
    lon: np.ndarray, lat: np.ndarray, doy: np.ndarray, year_days=365
) -> tuple[np.ndarray, np.ndarray]:
    """Sunrise and sunset, in hours UTC (sunrise can be below 0 and
    sunset above 24), on day of year *doy* at each point. Polar night:
    both at solar noon; midnight sun: 24 hours apart."""
    g = 2 * np.pi / year_days * (np.asarray(doy, float) - 1)
    eot = 229.18 * (
        0.000075
        + 0.001868 * np.cos(g)
        - 0.032077 * np.sin(g)
        - 0.014615 * np.cos(2 * g)
        - 0.040849 * np.sin(2 * g)
    )  # minutes
    decl = (
        0.006918
        - 0.399912 * np.cos(g)
        + 0.070257 * np.sin(g)
        - 0.006758 * np.cos(2 * g)
        + 0.000907 * np.sin(2 * g)
        - 0.002697 * np.cos(3 * g)
        + 0.00148 * np.sin(3 * g)
    )
    phi = np.radians(np.asarray(lat, float))
    with np.errstate(invalid="ignore", divide="ignore"):
        cos_h = np.cos(np.radians(90.833)) / (
            np.cos(phi) * np.cos(decl)
        ) - np.tan(phi) * np.tan(decl)
    h = np.degrees(np.arccos(np.clip(cos_h, -1, 1)))  # half day, degrees
    noon = (720 - 4 * np.asarray(lon, float) - eot) / 60
    return noon - h / 15, noon + h / 15


def dark_hours(
    sunrise: np.ndarray, sunset: np.ndarray, window: tuple[float, float]
) -> np.ndarray:
    """Hours of *window* (clock hours) outside sunrise-sunset (clock)."""
    a, b = window
    light = np.clip(np.minimum(b, sunset) - np.maximum(a, sunrise), 0, b - a)
    return (b - a) - light


# ---------------------------------------------------------------------------
# time zones
# ---------------------------------------------------------------------------


@functools.cache
def _finder():
    from timezonefinder import TimezoneFinder

    return TimezoneFinder()


def time_zones(lon: np.ndarray, lat: np.ndarray) -> list[str | None]:
    tf = _finder()
    return [
        tf.timezone_at(lng=float(x), lat=float(y))
        if np.isfinite(x) and np.isfinite(y)
        else None
        for x, y in zip(lon, lat)
    ]


@functools.cache
def utc_offset_h(tz: str, day: dt.date) -> float:
    """The UTC offset in force at noon on *day* in *tz*, hours."""
    local = dt.datetime(day.year, day.month, day.day, 12, tzinfo=ZoneInfo(tz))
    return local.utcoffset().total_seconds() / 3600


@functools.cache
def standard_offset_h(tz: str, year: int) -> float:
    """*tz*'s standard-time (no DST) UTC offset in *year*, hours."""
    zone = ZoneInfo(tz)
    for month in (1, 7):
        local = dt.datetime(year, month, 1, 12, tzinfo=zone)
        if not local.dst():
            return local.utcoffset().total_seconds() / 3600
    return utc_offset_h(tz, dt.date(year, 1, 1))


@functools.cache
def month_offset_h(tz: str, year: int, month: int) -> float:
    """The UTC offset in force on most days of the month, hours."""
    n = calendar.monthrange(year, month)[1]
    offsets = [
        utc_offset_h(tz, dt.date(year, month, d)) for d in range(1, n + 1)
    ]
    values, counts = np.unique(offsets, return_counts=True)
    return float(values[np.argmax(counts)])


# ---------------------------------------------------------------------------
# holidays
# ---------------------------------------------------------------------------


@functools.cache
def _holidays(iso2: str, year: int) -> frozenset:
    try:
        return frozenset(holidays.country_holidays(iso2, years=year))
    except NotImplementedError:
        logger.warning(f"ctx: python-holidays has no calendar for {iso2}")
        return frozenset()


def holiday_code(country: str | None) -> str | None:
    """python-holidays' code for a survey ``country`` code, or an ISO 3166
    alpha-3 code (upper case, as the world grid gives) as it is."""
    if country is None:
        return None
    return COUNTRY_ISO2.get(country) or (country if country.isupper() else None)


def is_holiday(iso2: str, day: dt.date) -> bool:
    return day in _holidays(iso2, day.year)


def is_bridge_day(iso2: str, day: dt.date) -> bool:
    """A working weekday, not a holiday, between a holiday and a day off
    (a weekend day or another holiday) on its other side."""
    if day.weekday() >= 5 or is_holiday(iso2, day):
        return False

    def off(d: dt.date) -> bool:
        return d.weekday() >= 5 or is_holiday(iso2, d)

    before, after = day - dt.timedelta(1), day + dt.timedelta(1)
    return (is_holiday(iso2, before) and off(after)) or (
        is_holiday(iso2, after) and off(before)
    )


# ---------------------------------------------------------------------------
# join
# ---------------------------------------------------------------------------


def to_attributes(
    attributes: pl.DataFrame, locations: pl.DataFrame
) -> pl.DataFrame:
    """*attributes* with the calendar and solar ``dctx_`` columns at each
    household's home (``hh_location`` in *locations*) on its diary day,
    replacing any it has; null without a home location. Rows and their
    order are unchanged."""
    keys = ["hh_location", "country", "year", "month", "date"]
    pairs = (
        attributes.select(keys)
        .unique()
        .join(
            locations.select(
                pl.col("location_id").alias("hh_location"), "lon", "lat"
            ),
            on="hh_location",
            how="left",
        )
    )
    values = compute(pairs)
    names = value_columns()
    out = attributes.drop([c for c in names if c in attributes.columns]).join(
        values.select(*keys, *names),
        on=keys,
        how="left",
        nulls_equal=True,
        maintain_order="left",
    )
    logger.info(
        f"ctx: calendar and solar values for {pairs.height} homes and days"
    )
    return out


def compute(pairs: pl.DataFrame) -> pl.DataFrame:
    """The ``dctx_`` columns for each row of *pairs* (``lon``, ``lat``,
    ``country``, ``year``, ``month``, ``date``)."""
    n = pairs.height
    lon = pairs["lon"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    lat = pairs["lat"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    years = pairs["year"].to_list()
    months = pairs["month"].to_list()
    dates = pairs["date"].to_list()
    countries = pairs["country"].to_list()
    located = np.isfinite(lon) & np.isfinite(lat)
    zones = [None] * n
    idx = np.flatnonzero(located)
    for i, tz in zip(idx, time_zones(lon[idx], lat[idx])):
        zones[i] = tz

    day_length = np.full(n, np.nan)
    dark_am = np.full(n, np.nan)
    dark_pm = np.full(n, np.nan)
    daylight_res: list[str | None] = [None] * n
    offset = np.full(n, np.nan)
    offset_res: list[str | None] = [None] * n
    holiday: list[bool | None] = [None] * n
    bridge: list[bool | None] = [None] * n

    for i in range(n):
        tz, d, y, m = zones[i], dates[i], years[i], months[i]
        if d is not None:
            iso2 = holiday_code(countries[i])
            if iso2:
                holiday[i] = is_holiday(iso2, d)
                bridge[i] = is_bridge_day(iso2, d)
        if tz is None:
            continue
        if d is not None:
            days = [d]
            offs = [utc_offset_h(tz, d)]
            offset[i], offset_res[i] = offs[0], "day"
            daylight_res[i] = "day"
        elif y is not None and m is not None:
            n_days = calendar.monthrange(y, m)[1]
            days = [dt.date(y, m, k) for k in range(1, n_days + 1)]
            offs = [utc_offset_h(tz, k) for k in days]
            offset[i], offset_res[i] = month_offset_h(tz, y, m), "month"
            daylight_res[i] = "month"
        elif y is not None:
            offset[i], offset_res[i] = standard_offset_h(tz, y), "year"
            continue
        else:
            continue
        doy = np.array([k.timetuple().tm_yday for k in days])
        year_days = np.array(
            [366 if calendar.isleap(k.year) else 365 for k in days]
        )
        rise, sett = sun_times(lon[i], lat[i], doy, year_days)
        offs = np.asarray(offs)
        rise, sett = rise + offs, sett + offs  # to clock time
        day_length[i] = np.mean(sett - rise)
        dark_am[i] = np.mean(dark_hours(rise, sett, AM_PEAK))
        dark_pm[i] = np.mean(dark_hours(rise, sett, PM_PEAK))

    offset = offset - lon / 15
    return pairs.with_columns(
        pl.Series(DPREFIX + "day_length_h", day_length, pl.Float32),
        pl.Series(DPREFIX + "dark_am_h", dark_am, pl.Float32),
        pl.Series(DPREFIX + "dark_pm_h", dark_pm, pl.Float32),
        pl.Series(DPREFIX + "daylight_time_res", daylight_res, pl.String),
        pl.Series(DPREFIX + "solar_offset_h", offset, pl.Float32),
        pl.Series(DPREFIX + "solar_offset_time_res", offset_res, pl.String),
        pl.Series(DPREFIX + "public_holiday", holiday, pl.Boolean),
        pl.Series(DPREFIX + "bridge_day", bridge, pl.Boolean),
    ).with_columns(pl.col(pl.Float32).fill_nan(None))
