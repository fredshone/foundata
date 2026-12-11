import datetime as dt

import numpy as np
import polars as pl
import pytest

from foundata import utils
from foundata.ctx import day


def test_sun_times_london_midsummer_and_midwinter():
    # London (Greenwich): sunrise 03:43 / sunset 20:21 UTC on 21 June,
    # 08:04 / 15:53 UTC on 21 December (to within a few minutes)
    rise, sett = day.sun_times(
        np.array([0.0]), np.array([51.48]), np.array([172])
    )
    assert rise[0] == pytest.approx(3 + 43 / 60, abs=0.08)
    assert sett[0] == pytest.approx(20 + 21 / 60, abs=0.08)
    rise, sett = day.sun_times(
        np.array([0.0]), np.array([51.48]), np.array([355])
    )
    assert rise[0] == pytest.approx(8 + 4 / 60, abs=0.08)
    assert sett[0] == pytest.approx(15 + 53 / 60, abs=0.08)


def test_sun_times_polar():
    rise, sett = day.sun_times(
        np.array([0.0]), np.array([80.0]), np.array([172])
    )
    assert sett[0] - rise[0] == pytest.approx(24)
    rise, sett = day.sun_times(
        np.array([0.0]), np.array([80.0]), np.array([355])
    )
    assert sett[0] - rise[0] == pytest.approx(0)


def test_dark_hours():
    rise, sett = np.array([7.5, 5.0, 12.0]), np.array([17.0, 21.0, 12.0])
    assert day.dark_hours(rise, sett, (6, 9)).tolist() == [1.5, 0.0, 3.0]
    assert day.dark_hours(rise, sett, (16, 20)).tolist() == [3.0, 0.0, 4.0]


def test_offsets():
    assert day.utc_offset_h("Europe/London", dt.date(2023, 7, 1)) == 1
    assert day.utc_offset_h("Europe/London", dt.date(2023, 1, 1)) == 0
    assert day.standard_offset_h("Europe/London", 2023) == 0
    # March 2023: BST from the 26th, so most days are GMT
    assert day.month_offset_h("Europe/London", 2023, 3) == 0
    assert day.month_offset_h("Europe/London", 2023, 4) == 1


def test_holidays_and_bridge_days():
    assert day.is_holiday("GB", dt.date(2023, 12, 25))
    assert not day.is_holiday("GB", dt.date(2023, 12, 20))
    # Ascension day 2023 (NL) is Thursday 18 May: the Friday is a bridge day
    assert day.is_holiday("NL", dt.date(2023, 5, 18))
    assert day.is_bridge_day("NL", dt.date(2023, 5, 19))
    assert not day.is_bridge_day("NL", dt.date(2023, 5, 17))
    assert not day.is_bridge_day("NL", dt.date(2023, 5, 20))  # saturday


def test_to_attributes_time_keys():
    attributes = pl.DataFrame(
        {
            "pid": [1, 2, 3, 4, 5],
            "hh_location": pl.Series([0, 0, 0, 1, None], dtype=pl.Int32),
            "country": ["uk", "uk", "uk", "fr", "uk"],
            "year": pl.Series([2023, 2023, 2023, 2023, 2023], dtype=pl.Int32),
            "month": pl.Series([7, 7, None, 12, 7], dtype=pl.Int32),
            "date": [
                dt.date(2023, 7, 3),
                None,
                None,
                dt.date(2023, 12, 25),
                None,
            ],
        }
    )
    locations = pl.DataFrame(
        {
            "location_id": pl.Series([0, 1], dtype=pl.Int32),
            "lon": [-0.12, 2.35],  # London, Paris
            "lat": [51.5, 48.86],
        }
    )
    out = day.to_attributes(attributes, locations)
    assert out["pid"].to_list() == [1, 2, 3, 4, 5]
    assert out["dctx_daylight_time_res"].to_list() == [
        "day",
        "month",
        None,
        "day",
        None,
    ]
    assert out["dctx_solar_offset_time_res"].to_list() == [
        "day",
        "month",
        "year",
        "day",
        None,
    ]
    off = out["dctx_solar_offset_h"].to_list()
    assert off[0] == pytest.approx(1 + 0.12 / 15, abs=1e-4)  # BST
    assert off[2] == pytest.approx(0 + 0.12 / 15, abs=1e-4)  # standard time
    assert off[3] == pytest.approx(1 - 2.35 / 15, abs=1e-4)  # CET
    # July in London: no darkness in either peak; Paris in December: dark
    # until after 8:30
    assert out["dctx_dark_am_h"][0] == 0
    assert out["dctx_dark_am_h"][3] > 2.5
    assert out["dctx_day_length_h"][1] > 15
    assert out["dctx_public_holiday"].to_list() == [
        False,
        None,
        None,
        True,
        None,
    ]
    assert out["dctx_day_length_h"][4] is None


def test_weekday_name():
    df = pl.DataFrame({"d": [dt.date(2024, 5, 6), dt.date(2024, 5, 12)]})
    assert df.select(utils.weekday_name(pl.col("d")))["d"].to_list() == [
        "monday",
        "sunday",
    ]
