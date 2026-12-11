import datetime as dt
import json

import openpyxl
import polars as pl
import pytest

from foundata.ctx import country


def write_fuel(path):
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    months = [dt.datetime(2019, m, 1) for m in (1, 2)]
    head = ["label", "Country", "Country Code", "o", "c", "Default MAP"]
    reg = wb.create_sheet("Reg Gasoline (below RON 95) USD")
    reg.append([*head, *months])
    reg.append(["Narnia (regular)", "Narnia", "NRN", "", "", 1, 1.0, 1.2])
    prem = wb.create_sheet("Premium Gasoline RON95or ab USD")
    prem.append([*head, *months])
    prem.append(["Narnia (premium)", "Narnia", "NRN", "", "", 1, 9.0, 9.0])
    prem.append(["Oz", "Oz", "OZZ", "", "", 1, 2.0, None])
    prem.append(["Oz - excluding VAT", "Oz", "OZZ", "", "", 0, 0.1, 0.1])
    diesel = wb.create_sheet("Diesel USD")
    diesel.append([*head, *months])
    diesel.append(
        ["Narnia (gas oil) - retail", "Narnia", "NRN", "", "", 1, 0.5, 0.5]
    )
    diesel.append(
        ["Narnia (Diesel ULSD) - retail", "Narnia", "NRN", "", "", 0, 1.5, 1.5]
    )
    wb.save(path)
    return path


def test_read_fuel_prefers_regular_and_skips_excluding(tmp_path, monkeypatch):
    monkeypatch.setitem(
        country.FUEL_ROWS, ("diesel", "NRN"), "Diesel ULSD) - retail"
    )
    fuel = country.read_fuel(write_fuel(tmp_path / "f.xlsx")).sort(
        "iso3", "month"
    )
    nrn = fuel.filter(pl.col("iso3") == "NRN")
    assert nrn["petrol_usd"].to_list() == [1.0, 1.2]  # regular, not premium
    assert nrn["diesel_usd"].to_list() == [1.5, 1.5]  # the override row
    ozz = fuel.filter(pl.col("iso3") == "OZZ")
    assert ozz["petrol_usd"].to_list() == [2.0]


def build_cache(tmp_path):
    out = tmp_path / "country"
    out.mkdir()
    pl.DataFrame(
        {
            "iso3": ["NRN", "NRN"],
            "year": [2019, 2019],
            "month": [1, 2],
            "petrol_usd": [1.0, 2.0],
            "diesel_usd": [1.0, 1.0],
        }
    ).write_parquet(out / "fuel.parquet")
    pl.DataFrame(
        {
            "iso3": ["NRN"] * 3,
            "year": [2016, 2019, 2020],
            "gdp_pc_usd": [1200.0, 1200.0, 1200.0],
            "ppp": [2.0, 2.0, 2.0],
            "fx": [4.0, 4.0, 4.0],
            "population": [1e6, 1e6, 2e6],
            "female_lfp": [50.0, 55.0, None],
            "weekly_hours": [40.0, 40.0, 40.0],
            "informality": [30.0, None, None],
        }
    ).write_parquet(out / "annual.parquet")
    pl.DataFrame(
        {"iso3": ["NRN"], "year": [2016], "vehicles": [5e5]}
    ).write_parquet(out / "vehicles.parquet")
    pl.DataFrame({"iso3": ["NRN"]}).write_parquet(out / "countries.parquet")
    return tmp_path


def test_to_attributes(tmp_path, monkeypatch):
    cache = build_cache(tmp_path)
    monkeypatch.setitem(country.ISO3, "nr", "NRN")
    attrs = pl.DataFrame(
        {
            "pid": [1, 2, 3, 4, 5],
            "country": ["nr", "nr", "nr", "nr", None],
            "year": pl.Series([2019, 2019, 2020, 2010, 2019], dtype=pl.Int32),
            "month": pl.Series([2, None, None, 1, 1], dtype=pl.Int8),
        }
    )
    out = country.to_attributes(attrs, cache)
    assert out["pid"].to_list() == [1, 2, 3, 4, 5]
    # Feb 2019: 40 l x 2 USD over 100 USD a month
    assert out["lctx_fuel_affordability"].to_list()[:4] == [
        pytest.approx(0.8),
        pytest.approx(0.6),  # the year's mean price, 1.5
        pytest.approx(0.6),  # 2020: 2019's, imputed
        None,  # 2010: over MAX_GAP from the fuel series
    ]
    assert out["lctx_fuel_time_res"].to_list()[:4] == [
        "month",
        "year",
        "year",
        None,
    ]
    assert out["lctx_fuel_imputed"].to_list()[:3] == [False, False, True]
    # 2 USD x 4 / 2 = 4 international $
    assert out["lctx_petrol_price_ppp"][0] == pytest.approx(4.0)
    # vehicles in the report year (2016): 5e5 per 1e6 people
    assert out["lctx_vehicles_per_1000"][0] == pytest.approx(500)
    # 2020 has no female_lfp: 2019's, imputed
    assert out["lctx_female_lfp"][2] == pytest.approx(55)
    assert out["lctx_labour_imputed"].to_list()[:3] == [False, False, True]
    # informality from 2016, within 5 years
    assert out["lctx_informality"][0] == pytest.approx(30)
    assert out["lctx_informality_imputed"][0] is True
    assert out.row(4, named=True)["lctx_female_lfp"] is None


def test_not_built_gives_nulls(tmp_path):
    attrs = pl.DataFrame({"country": ["nl"], "year": [2019], "month": [1]})
    out = country.to_attributes(attrs, tmp_path)
    assert set(country.value_columns()) <= set(out.columns)
    assert out["lctx_female_lfp"].to_list() == [None]


def test_world_samples(tmp_path):
    cache = build_cache(tmp_path)
    world = country.world_samples(cache, [2019, 2020])
    values, weights, meta = world["lctx_female_lfp"]
    assert sorted(values.tolist()) == [55.0, 55.0]
    assert sorted(weights.tolist()) == [1e6, 2e6]
    assert meta["weight"] == "population"


def test_read_countries_drops_aggregates(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(
        json.dumps(
            [
                {},
                [
                    {"id": "NLD", "region": {"id": "ECS"}},
                    {"id": "WLD", "region": {"id": "NA"}},
                ],
            ]
        )
    )
    assert country.read_countries(path)["iso3"].to_list() == ["NLD"]
