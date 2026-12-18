import datetime as dt
import zipfile

import numpy as np
import pandas as pd
import polars as pl
import pytest
import shapely
import xarray as xr

from foundata.ctx import era5


def locations():
    return pl.DataFrame(
        {
            "location_id": pl.Series([0, 1], dtype=pl.Int32),
            "location_key": ["nl/point/a", "nl/zone/b"],
            "lon": [4.72, 4.85],
            "lat": [52.31, 52.15],
            "scale_m": [50.0, 5000.0],
            "geometry": shapely.to_wkb(
                np.array(
                    [
                        shapely.Point(4.72, 52.31),
                        shapely.box(4.65, 52.05, 5.05, 52.25),
                    ]
                )
            ).tolist(),
        }
    )


def hourly_file(path, start, hours):
    """A 0.1 degree grid over lon 4.5-5.0, lat 52.0-52.5 (north first);
    t2m = 280 K + hour of day; tp accumulates 1 mm an hour from 00 UTC;
    the westmost column is sea (NaN)."""
    times = pd.date_range(start, periods=hours, freq="h")
    lat = np.round(np.arange(52.5, 51.95, -0.1), 1)
    lon = np.round(np.arange(4.5, 5.05, 0.1), 1)
    shape = (hours, lat.size, lon.size)
    hour = np.asarray(times.hour)
    acc = np.where(hour == 0, 24, hour) * 0.001  # 00 UTC: the day's total
    data = {
        "t2m": 280.0 + hour,
        "d2m": np.full(hours, 275.0),
        "tp": acc,
        "u10": np.full(hours, 3.0),
        "v10": np.full(hours, 4.0),
        "sde": np.zeros(hours),
    }
    ds = xr.Dataset(
        {
            k: (
                ("valid_time", "latitude", "longitude"),
                np.broadcast_to(v[:, None, None], shape).copy(),
            )
            for k, v in data.items()
        },
        coords={"valid_time": times, "latitude": lat, "longitude": lon},
    )
    for k in data:
        ds[k][:, :, 0] = np.nan
    ds.to_netcdf(path)
    return path


def test_deaccumulate():
    times = np.arange(
        np.datetime64("2019-05-13T22"), np.datetime64("2019-05-14T03"), 1
    ).astype("datetime64[h]")
    # 22, 23, 00 (day total 30), 01, 02
    tp = np.array([[20.0, 25.0, 30.0, 2.0, 5.0]])
    out = era5.deaccumulate(tp, times)
    assert np.isnan(out[0, 0])  # no hour before it
    assert out[0, 1:].tolist() == [5.0, 5.0, 2.0, 3.0]


def test_apparent_temperature():
    # 20 C, dew point 10 C (vapour pressure 12.26 hPa), calm:
    # 20 + 0.33 * 12.26 - 4
    assert era5.apparent_temperature(20.0, 10.0, 0.0) == pytest.approx(
        20.05, abs=0.01
    )
    # wind cools: 0.7 C per m/s
    assert era5.apparent_temperature(20.0, 10.0, 5.0) == pytest.approx(
        20.05 - 3.5, abs=0.01
    )


def test_plan_and_requests():
    attrs = pl.DataFrame(
        {
            "source": ["odin", "odin", "odin"],
            "hh_location": pl.Series([0, 1, 1], dtype=pl.Int32),
            "year": pl.Series([2019, 2019, 2023], dtype=pl.Int32),
            "month": pl.Series([5, 6, 3], dtype=pl.Int32),
            "date": [dt.date(2019, 5, 1), None, None],
        }
    )
    (region,) = era5.plan(attrs, locations())
    # the zone's bounds (not its centroid), padded 0.2 degree
    assert region.area == [52.6, 4.4, 51.8, 5.3]
    assert region.keys == ["nl/point/a", "nl/zone/b"]
    assert region.name.startswith("odin_")
    assert region.dated == {"2019-05": {dt.date(2019, 5, 1)}}
    assert region.tzs == {"Europe/Amsterdam"}
    reqs = era5.requests(region)
    day_req = reqs[0]
    assert day_req["id"] == f"{region.name}_day_2019-05"
    # UTC+2: the local day starts the UTC day before, in April, which
    # gets a one-day request of its own
    inside, edge = day_req["parts"]
    assert (inside["month"], inside["day"]) == (["05"], ["01"])
    assert (edge["month"], edge["day"]) == (["04"], ["30"])
    # climatology and 2023 in runs of at most 10 consecutive years
    assert [r["parts"][0]["year"][0] for r in reqs[1:]] == [
        "1991",
        "2001",
        "2011",
        "2023",
    ]


def test_plan_separates_distant_homes():
    locs = pl.concat(
        [
            locations(),
            pl.DataFrame(
                {
                    "location_id": pl.Series([2], dtype=pl.Int32),
                    "location_key": ["fr/point/c"],
                    "lon": [55.5],
                    "lat": [-21.1],
                    "scale_m": [50.0],
                    "geometry": shapely.to_wkb(
                        np.array([shapely.Point(55.5, -21.1)])
                    ).tolist(),
                }
            ),
        ]
    )
    attrs = pl.DataFrame(
        {
            "source": ["france", "france"],
            "hh_location": pl.Series([0, 2], dtype=pl.Int32),
            "year": pl.Series([2019, 2019], dtype=pl.Int32),
            "month": pl.Series([5, 5], dtype=pl.Int32),
            "date": [None, None],
        },
        schema_overrides={"date": pl.Date},
    )
    regions = era5.plan(attrs, locs)
    assert sorted(r.keys[0] for r in regions) == ["fr/point/c", "nl/point/a"]
    assert len({r.name for r in regions}) == 2


def test_extract_hourly(tmp_path):
    # UTC 2019-05-13 00:00 to 2019-05-15 23:00; NL is UTC+2 in May
    path = hourly_file(tmp_path / "h.nc", "2019-05-13", 72)
    wanted = pl.DataFrame(
        {
            "location_key": ["nl/point/a", "nl/zone/b"],
            "date": [dt.date(2019, 5, 14), dt.date(2019, 5, 14)],
        }
    )
    out = era5.extract_hourly(path, locations(), wanted)
    assert out.height == 2
    a = out.row(0, named=True)
    # local day 14 May = UTC 13 May 22:00 .. 14 May 21:00: hours of day
    # 22, 23, 0..21 -> t2m 280 + h - 273.15
    hours = [22, 23, *range(22)]
    assert a["t2m_mean_c"] == pytest.approx(np.mean(hours) + 6.85, abs=1e-3)
    assert a["t2m_max_c"] == pytest.approx(23 + 6.85, abs=1e-3)
    # 1 mm every hour
    assert a["precip_mm"] == pytest.approx(24, abs=1e-3)
    assert a["wind_ms"] == pytest.approx(5)
    assert a["wet_am_h"] == 3 and a["wet_pm_h"] == 4
    # local 00-03 is UTC 22, 23, 00
    assert a["t2m_h00_c"] == pytest.approx(np.mean([22, 23, 0]) + 6.85)
    # the zone averages several cells, all equal here
    assert out.row(1, named=True)["t2m_mean_c"] == pytest.approx(
        a["t2m_mean_c"]
    )


def test_extract_snow_and_fill(tmp_path):
    path = hourly_file(tmp_path / "h.nc", "2019-05-13", 72)
    ds = xr.open_dataset(path).load()
    ds.close()
    snow = ds[["sde"]].copy()
    snow["sde"] = snow["sde"] + 0.03  # 3 cm everywhere on land
    snow["sde"][:, :, 0] = np.nan
    snow.to_netcdf(tmp_path / "s.nc")
    wanted = pl.DataFrame(
        {
            "location_key": ["nl/point/a", "nl/zone/b"],
            "date": [dt.date(2019, 5, 14), dt.date(2019, 5, 14)],
        }
    )
    got = era5.extract_snow(tmp_path / "s.nc", locations(), wanted)
    assert got["snow_depth_m"].to_list() == [
        pytest.approx(0.03),
        pytest.approx(0.03),
    ]
    # a file without snow depth is an error, not silent NaN
    ds.drop_vars("sde").to_netcdf(tmp_path / "nosnow.nc")
    with pytest.raises(ValueError):
        era5.extract_snow(tmp_path / "nosnow.nc", locations(), wanted)
    # only missing values are filled; known ones and other columns kept
    table = pl.DataFrame(
        {
            "location_key": ["nl/point/a", "nl/zone/b", "nl/point/a"],
            "date": [dt.date(2019, 5, 14)] * 2 + [dt.date(2019, 5, 15)],
            "precip_mm": [1.0, 2.0, 3.0],
            "snow_depth_m": pl.Series([float("nan"), 0.5, float("nan")]),
        }
    ).with_columns(pl.col("snow_depth_m").cast(pl.Float32))
    out = era5.fill_snow(table, got)
    assert out.columns == table.columns
    assert out["precip_mm"].to_list() == [1.0, 2.0, 3.0]
    depth = out["snow_depth_m"].to_list()
    assert depth[0] == pytest.approx(0.03) and depth[1] == 0.5
    assert np.isnan(depth[2])  # nothing fetched for that day


def test_precip_totals_and_patch(tmp_path):
    # 00 UTC on 1 May .. 1 June: each the day before's total (24 mm)
    path = hourly_file(tmp_path / "h.nc", "2019-05-01", 24 * 31 + 1)
    got = era5.extract_precip_totals(path, locations(), ["nl/point/a"])
    # 30 April has one day only: incomplete, dropped
    assert got.select("year", "month").rows() == [(2019, 5)]
    assert got["precip_mm"][0] == pytest.approx(24.0, abs=1e-3)
    table = pl.DataFrame(
        {
            "location_key": ["nl/point/a", "nl/point/a"],
            "year": pl.Series([2019, 2019], dtype=pl.Int32),
            "month": pl.Series([4, 5], dtype=pl.Int32),
            "t2m_mean_c": [9.0, 12.0],
            "precip_mm": pl.Series([1.0, 12.0], dtype=pl.Float32),
        }
    )
    out = era5.patch_precip(table, got)
    assert out.columns == table.columns
    assert out["precip_mm"].to_list() == [1.0, pytest.approx(24.0, abs=1e-3)]
    assert out["t2m_mean_c"].to_list() == [9.0, 12.0]


def test_monthly_requests_add_hourly_precip():
    region = era5.Region("x", ["k"], [53.0, 4.0, 52.0, 5.0])
    region.years = {2019, 2022, 2023}
    reqs = {r["id"]: r for r in era5.requests(region)}
    assert reqs["x_month_2019-2019"]["precip_parts"] == []
    parts = reqs["x_month_2022-2023"]["precip_parts"]
    assert [p["year"] for p in parts] == [["2022"], ["2023"], ["2024"]]
    assert all(p["dataset"] == era5.HOURLY for p in parts)
    assert parts[0]["time"] == ["00:00"] and len(parts[0]["day"]) == 31
    assert parts[-1]["month"] == ["01"] and parts[-1]["day"] == ["01"]


def test_extract_hourly_joins_files(tmp_path):
    first = hourly_file(tmp_path / "a.nc", "2019-05-13", 24)
    second = hourly_file(tmp_path / "b.nc", "2019-05-14", 24)
    wanted = pl.DataFrame(
        {"location_key": ["nl/point/a"], "date": [dt.date(2019, 5, 14)]}
    )
    out = era5.extract_hourly([second, first], locations(), wanted)
    assert out["precip_mm"].to_list() == [pytest.approx(24, abs=1e-3)]
    # without the day before, the local day is incomplete: skipped
    assert era5.extract_hourly(second, locations(), wanted).height == 0


def test_extract_hourly_reads_zipped_files(tmp_path):
    # CDS can send snow depth in a second NetCDF file, zipped together
    whole = xr.open_dataset(hourly_file(tmp_path / "w.nc", "2019-05-13", 48))
    whole.drop_vars("sde").to_netcdf(tmp_path / "data_0.nc")
    whole[["sde"]].to_netcdf(tmp_path / "data_1.nc")
    zipped = tmp_path / "z.nc"
    with zipfile.ZipFile(zipped, "w") as z:
        z.write(tmp_path / "data_0.nc", "data_0.nc")
        z.write(tmp_path / "data_1.nc", "data_1.nc")
    wanted = pl.DataFrame(
        {"location_key": ["nl/point/a"], "date": [dt.date(2019, 5, 14)]}
    )
    out = era5.extract_hourly(zipped, locations(), wanted)
    assert out["precip_mm"].to_list() == [pytest.approx(24, abs=1e-3)]
    assert out["snow_depth_m"].to_list() == [0.0]
    assert not list(tmp_path.glob("*.unzipped"))


def test_zone_cells_sea_point_takes_nearest_land():
    lat = np.array([52.2, 52.1])
    lon = np.array([4.5, 4.6, 4.7])
    valid = np.array([[False, True, True], [False, True, True]])
    from foundata.gridjoin import zones as zones_mod

    table = pl.DataFrame(
        {
            "lon": [4.5],
            "lat": [52.2],
            "scale_m": [50.0],
            "geometry": shapely.to_wkb(
                np.array([shapely.Point(4.5, 52.2)])
            ).tolist(),
        }
    ).to_arrow()
    (cells,) = era5.zone_cells(zones_mod.from_table(table), lat, lon, valid)
    assert cells.tolist() == [1]  # row 0, column 1


def test_to_attributes_day_month_and_year(tmp_path):
    cache = tmp_path
    (cache / "era5" / "day").mkdir(parents=True)
    (cache / "era5" / "month").mkdir(parents=True)
    daily = pl.DataFrame(
        {"location_key": ["nl/point/a"], "date": [dt.date(2019, 5, 14)]}
        | {
            c: [
                15.0
                if c == "apparent_c"
                else 0.02
                if c == "snow_depth_m"
                else 1.0
            ]
            for c in era5.DAY_COLUMNS
        }
    ).with_columns(pl.col(era5.DAY_COLUMNS).cast(pl.Float32))
    daily.write_parquet(cache / "era5" / "day" / "x.parquet")
    rows = []
    for year in (1991, 2020, 2022):
        for month in range(1, 13):
            rows.append(
                {
                    "location_key": "nl/point/a",
                    "year": year,
                    "month": month,
                    "t2m_mean_c": 10.0 if year != 2022 else 12.0,
                    "apparent_c": 9.0 if year != 2022 else 11.0,
                    "precip_mm": 2.0,
                    "wind_ms": 4.0,
                    "snow_depth_m": 0.0,
                }
            )
    pl.DataFrame(rows).with_columns(
        pl.col("year", "month").cast(pl.Int32),
        pl.col(era5.MONTH_COLUMNS).cast(pl.Float32),
    ).write_parquet(cache / "era5" / "month" / "y.parquet")
    attrs = pl.DataFrame(
        {
            "pid": [1, 2, 3, 4, 5],
            "hh_location": pl.Series([0, 0, 0, None, 0], dtype=pl.Int32),
            "year": pl.Series([2019, 2022, 2022, 2022, 2022], dtype=pl.Int32),
            "month": pl.Series([5, 3, None, 3, 6], dtype=pl.Int8),
            "date": [
                dt.date(2019, 5, 14),
                None,
                None,
                None,
                dt.date(2022, 6, 2),
            ],
        }
    )
    out = era5.to_attributes(attrs, locations(), cache)
    assert out["pid"].to_list() == [1, 2, 3, 4, 5]
    # a dated diary with no daily values falls back to its month
    assert out["dctx_weather_time_res"].to_list() == [
        "day",
        "month",
        "year",
        None,
        "month",
    ]
    assert out["dctx_apparent_c"].to_list() == [15.0, 11.0, 11.0, None, 11.0]
    assert out["dctx_precip_mm"].to_list()[:3] == [1.0, 2.0, 2.0]
    # snow only on dated days (2 cm >= 1 cm)
    assert out["dctx_snow"].to_list() == [True, None, None, None, None]
    assert out.columns[-4:] == era5.value_columns()
    # a file without snow depth (NaN) leaves snow unknown, not true
    daily.with_columns(
        snow_depth_m=pl.lit(float("nan"), pl.Float32)
    ).write_parquet(cache / "era5" / "day" / "x.parquet")
    out = era5.to_attributes(attrs, locations(), cache)
    assert out["dctx_snow"].to_list() == [None] * 5
    assert out["dctx_apparent_c"][0] == 15.0
