"""Country indicators for each diary's country and survey year (month).

**Sources** (``build``, ``foundata ctx build``; small, kept in
``<cache>/country/raw``):

- World Bank Global Fuel Prices Database (ODbL): monthly retail petrol
  (regular grade where the database has it, else RON 95, the usual grade
  in Europe and Australia) and diesel prices in USD per litre, December
  2015 to 2025.
- World Bank indicators API (CC BY 4.0): GDP per capita (current USD),
  PPP conversion factor, official exchange rate, population, and female
  labour-force participation (ILO modelled estimate).
- ILOSTAT (CC BY 4.0): mean weekly hours actually worked per employed
  person (ILO modelled estimate, ``HOW_2EMP_SEX_NB_A``) and the informal
  employment rate (harmonised survey series, ``EMP_NIFL_SEX_RT_A``).
- WHO Global Health Observatory (CC BY-NC-SA 3.0 IGO): registered
  vehicles (``RS_194``), a single report year per country (about 2016).
  It has no split by vehicle type.

The IMF retail fuel prices of Kpodar & Abdallah (2000-2014) are not
public, so fuel values before 2014 are null.

**Values** (``to_attributes``), matched on country and survey year (and
month for fuel prices, where known):

- ``fuel_affordability``: 40 litres of petrol as a share of monthly GDP
  per capita (both in USD, so the exchange rate cancels).
- ``petrol_price_ppp``, ``diesel_price_ppp``: international $ per litre
  (USD price times the exchange rate over the PPP conversion factor).
- ``fuel_time_res``: ``month`` (the diary month's price), ``year`` (the
  mean of the survey year's months).
- ``vehicles_per_1000``: registered vehicles per 1,000 people (WHO
  report year).
- ``female_lfp``: female labour-force participation (% of women 15+).
- ``weekly_hours``: mean weekly hours worked per employed person.
- ``informality``: informal employment (% of employment).
- ``<group>_imputed``: the value comes from the nearest year with data,
  not the survey year (within ``MAX_GAP`` years; else null).
"""

import json
from pathlib import Path

import numpy as np
import polars as pl
import requests
from loguru import logger

from foundata.ctx import LPREFIX

SUBDIR = "country"
FUEL_URL = (
    "https://datacatalogfiles.worldbank.org/ddh-published/0066829/"
    "DR0095290/Global_Fuel_Prices_Database.xlsx"
)
FUEL_SHEETS = {
    "petrol": [
        "Reg Gasoline (below RON 95) USD",
        "Premium Gasoline RON95or ab USD",
    ],
    "diesel": ["Diesel USD"],
}
# rows to use where the database's default row is not the retail price of
# the country itself (label substrings)
FUEL_ROWS = {
    ("diesel", "GBR"): "Diesel ULSD) - retail",
    ("diesel", "FRA"): "France",
    ("petrol", "USA"): "Regular Gasoline Octane 87",
}
WB_URL = (
    "https://api.worldbank.org/v2/country/all/indicator/{ind}"
    "?format=json&per_page=20000&date=1990:2030"
)
WB_INDICATORS = {
    "gdp_pc_usd": "NY.GDP.PCAP.CD",
    "ppp": "PA.NUS.PPP",
    "fx": "PA.NUS.FCRF",
    "population": "SP.POP.TOTL",
    "female_lfp": "SL.TLF.CACT.FE.ZS",
}
ILO_URL = "https://rplumber.ilo.org/data/indicator/?id={ind}&format=.csv"
ILO_INDICATORS = {
    "weekly_hours": "HOW_2EMP_SEX_NB_A",
    "informality": "EMP_NIFL_SEX_RT_A",
}
WHO_URL = "https://ghoapi.azureedge.net/api/RS_194"
COUNTRIES_URL = "https://api.worldbank.org/v2/country?format=json&per_page=400"
LITRES = 40
MAX_GAP = 2  # years
ISO3 = {
    "ar": "ARG",
    "aus": "AUS",
    "br": "BRA",
    "cl": "CHL",
    "fr": "FRA",
    "ind": "IND",
    "kr": "KOR",
    "mng": "MNG",
    "mx": "MEX",
    "nl": "NLD",
    "uk": "GBR",
    "usa": "USA",
    "uy": "URY",
}
NUMERIC = [
    "fuel_affordability",
    "petrol_price_ppp",
    "diesel_price_ppp",
    "vehicles_per_1000",
    "female_lfp",
    "weekly_hours",
    "informality",
]
FLAGS = ["fuel_imputed", "labour_imputed", "informality_imputed"]


def value_columns() -> list[str]:
    return [LPREFIX + c for c in [*NUMERIC, "fuel_time_res", *FLAGS]]


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------


def _get(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(r.content)
    tmp.replace(dest)
    logger.info(f"ctx country: downloaded {dest.name}")
    return dest


def _fuel_sheet(wb, sheet: str) -> pl.DataFrame:
    """A USD sheet's rows: iso3, label, default, year, month, usd."""
    rows = wb[sheet].iter_rows(values_only=True)
    header = next(rows)
    dates = {
        k: (v.year, v.month) for k, v in enumerate(header) if hasattr(v, "year")
    }
    records = []
    for r in rows:
        if not r or not r[2] or not isinstance(r[2], str):
            continue
        label = str(r[0] or "")
        for k, (y, m) in dates.items():
            v = r[k] if k < len(r) else None
            if isinstance(v, (int, float)) and v > 0:
                records.append((r[2].strip(), label, r[5] == 1, y, m, float(v)))
    return pl.DataFrame(
        records,
        schema=["iso3", "label", "default", "year", "month", "usd"],
        orient="row",
    ).filter(~pl.col("label").str.contains("(?i)excluding"))


def read_fuel(path: Path) -> pl.DataFrame:
    """Monthly USD per litre: iso3, year, month, petrol_usd, diesel_usd.

    Per fuel, a country's rows come from the first of its sheets that has
    any (for petrol: regular grade where the database has it, else RON 95
    or above, the usual grade in Europe and Australia); then the row named
    in ``FUEL_ROWS``, else the database's default rows, else all rows
    (averaged)."""
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    out = []
    for fuel, sheets in FUEL_SHEETS.items():
        seen: set[str] = set()
        chosen = []
        for sheet in sheets:
            df = _fuel_sheet(wb, sheet)
            for (iso3,), d in df.group_by("iso3"):
                if iso3 in seen:
                    continue
                seen.add(iso3)
                want = FUEL_ROWS.get((fuel, iso3))
                if want is not None:
                    d = d.filter(
                        pl.col("label").str.contains(want, literal=True)
                    )
                elif d["default"].any():
                    d = d.filter(pl.col("default"))
                chosen.append(d)
        out.append(
            pl.concat(chosen)
            .group_by("iso3", "year", "month")
            .agg(pl.col("usd").mean().alias(f"{fuel}_usd"))
        )
    wb.close()
    return out[0].join(
        out[1], on=["iso3", "year", "month"], how="full", coalesce=True
    )


def read_wb(paths: dict[str, Path]) -> pl.DataFrame:
    """Annual: iso3, year and the ``WB_INDICATORS`` columns."""
    table = None
    for name, path in paths.items():
        data = json.loads(path.read_text())
        rows = [
            (r["countryiso3code"], int(r["date"]), float(r["value"]))
            for r in (data[1] if len(data) > 1 and data[1] else [])
            if r["value"] is not None and r["countryiso3code"]
        ]
        df = pl.DataFrame(rows, schema=["iso3", "year", name], orient="row")
        table = (
            df
            if table is None
            else table.join(df, on=["iso3", "year"], how="full", coalesce=True)
        )
    return table


def read_ilo(paths: dict[str, Path]) -> pl.DataFrame:
    table = None
    for name, path in paths.items():
        df = pl.read_csv(path, infer_schema_length=None)
        df = df.rename({c: c.lstrip("﻿") for c in df.columns})
        if "classif1" in df.columns:
            df = df.filter(pl.col("classif1").str.ends_with("TOTAL"))
        df = (
            df.filter(pl.col("sex") == "SEX_T")
            .group_by(
                pl.col("ref_area").alias("iso3"),
                pl.col("time").cast(pl.Int64).alias("year"),
            )
            .agg(pl.col("obs_value").cast(pl.Float64).mean().alias(name))
        )
        table = (
            df
            if table is None
            else table.join(df, on=["iso3", "year"], how="full", coalesce=True)
        )
    return table


def read_countries(path: Path) -> pl.DataFrame:
    """The World Bank's countries (not its regional or income
    aggregates)."""
    data = json.loads(path.read_text())[1]
    return pl.DataFrame(
        {"iso3": [r["id"] for r in data if r["region"]["id"] not in ("NA", "")]}
    )


def read_who(path: Path) -> pl.DataFrame:
    rows = [
        (r["SpatialDim"], int(r["TimeDim"]), float(r["NumericValue"]))
        for r in json.loads(path.read_text())["value"]
        if r.get("NumericValue") is not None
        and r.get("SpatialDimType") == "COUNTRY"
    ]
    return (
        pl.DataFrame(rows, schema=["iso3", "year", "vehicles"], orient="row")
        .sort("year")
        .group_by("iso3")
        .last()
    )


def build(cache: Path) -> None:
    """Download the sources (if not already) and write the tables."""
    out = cache / SUBDIR
    raw = out / "raw"
    fuel = read_fuel(_get(FUEL_URL, raw / "Global_Fuel_Prices_Database.xlsx"))
    wb = read_wb(
        {
            k: _get(WB_URL.format(ind=v), raw / f"wb_{v}.json")
            for k, v in WB_INDICATORS.items()
        }
    )
    ilo = read_ilo(
        {
            k: _get(ILO_URL.format(ind=v), raw / f"ilo_{v}.csv")
            for k, v in ILO_INDICATORS.items()
        }
    )
    who = read_who(_get(WHO_URL, raw / "who_RS_194.json"))
    countries = read_countries(_get(COUNTRIES_URL, raw / "wb_countries.json"))
    countries.write_parquet(out / "countries.parquet")
    fuel.write_parquet(out / "fuel.parquet")
    wb.join(ilo, on=["iso3", "year"], how="full", coalesce=True).write_parquet(
        out / "annual.parquet"
    )
    who.write_parquet(out / "vehicles.parquet")
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "fuel": {"url": FUEL_URL, "licence": "ODbL"},
                "world_bank": {
                    "indicators": WB_INDICATORS,
                    "licence": "CC BY 4.0",
                },
                "ilo": {"indicators": ILO_INDICATORS, "licence": "CC BY 4.0"},
                "who": {"url": WHO_URL, "licence": "CC BY-NC-SA 3.0 IGO"},
            },
            indent=2,
        )
    )
    logger.info(
        f"ctx country: fuel {fuel.height} country-months, annual "
        f"{wb.height} country-years, vehicles {who.height} countries"
    )


# ---------------------------------------------------------------------------
# join
# ---------------------------------------------------------------------------


def _nearest(
    keys: pl.DataFrame, table: pl.DataFrame, col: str, max_gap: int | None
) -> pl.DataFrame:
    """For each (iso3, year) in *keys*: *col* in that year, else the
    nearest year with a value (within *max_gap*), and whether it was
    imputed."""
    have = table.select("iso3", pl.col("year").alias("_y"), col).drop_nulls(col)
    j = keys.join(have, on="iso3", how="left").with_columns(
        _gap=(pl.col("_y") - pl.col("year")).abs()
    )
    if max_gap is not None:
        j = j.filter(pl.col("_gap").is_null() | (pl.col("_gap") <= max_gap))
    best = (
        j.sort("_gap", "_y", nulls_last=True)
        .group_by("iso3", "year", maintain_order=True)
        .first()
    )
    return keys.join(
        best.select(
            "iso3",
            "year",
            col,
            (pl.col("_gap") > 0).alias(f"{col}_imputed"),
        ),
        on=["iso3", "year"],
        how="left",
    )


def values_for(keys: pl.DataFrame, cache: Path) -> pl.DataFrame:
    """The ``lctx_`` country columns for (iso3, year, month) *keys*."""
    out_dir = cache / SUBDIR
    fuel = pl.read_parquet(out_dir / "fuel.parquet")
    annual = pl.read_parquet(out_dir / "annual.parquet")
    vehicles = pl.read_parquet(out_dir / "vehicles.parquet")
    years = keys.select("iso3", "year").unique()

    # fuel: the diary month, else the survey year's mean; outside the
    # series, the nearest year's mean within MAX_GAP
    fuel_year = fuel.group_by("iso3", "year").agg(
        pl.col("petrol_usd", "diesel_usd").mean()
    )
    petrol_y = _nearest(years, fuel_year, "petrol_usd", MAX_GAP)
    diesel_y = _nearest(years, fuel_year, "diesel_usd", MAX_GAP)
    monthly = keys.join(fuel, on=["iso3", "year", "month"], how="left")
    f = (
        monthly.join(petrol_y, on=["iso3", "year"], how="left", suffix="_y")
        .join(diesel_y, on=["iso3", "year"], how="left", suffix="_y")
        .with_columns(
            fuel_time_res=pl.when(pl.col("petrol_usd").is_not_null())
            .then(pl.lit("month"))
            .when(pl.col("petrol_usd_y").is_not_null())
            .then(pl.lit("year")),
            petrol_usd=pl.coalesce("petrol_usd", "petrol_usd_y"),
            diesel_usd=pl.coalesce("diesel_usd", "diesel_usd_y"),
            fuel_imputed=pl.when(pl.col("petrol_usd").is_not_null())
            .then(False)
            .otherwise(pl.col("petrol_usd_imputed")),
        )
    )
    econ = years
    for col in ("gdp_pc_usd", "ppp", "fx", "population"):
        econ = econ.join(
            _nearest(years, annual, col, MAX_GAP).drop(f"{col}_imputed"),
            on=["iso3", "year"],
        )
    lab = years
    for col in ("female_lfp", "weekly_hours"):
        lab = lab.join(
            _nearest(years, annual, col, MAX_GAP), on=["iso3", "year"]
        )
    inf = _nearest(years, annual, "informality", 5)
    # vehicles per person in the WHO report year
    who_pop = _nearest(
        vehicles.select("iso3", "year"), annual, "population", MAX_GAP
    )
    v = years.join(
        vehicles.join(who_pop, on=["iso3", "year"]).select(
            "iso3", "vehicles", pl.col("population").alias("who_pop")
        ),
        on="iso3",
        how="left",
    )
    out = (
        f.join(econ, on=["iso3", "year"], how="left")
        .join(lab, on=["iso3", "year"], how="left")
        .join(inf, on=["iso3", "year"], how="left")
        .join(v, on=["iso3", "year"], how="left")
    )
    return out.select(
        "iso3",
        "year",
        "month",
        (LITRES * pl.col("petrol_usd") / (pl.col("gdp_pc_usd") / 12))
        .cast(pl.Float32)
        .alias(LPREFIX + "fuel_affordability"),
        (pl.col("petrol_usd") * pl.col("fx") / pl.col("ppp"))
        .cast(pl.Float32)
        .alias(LPREFIX + "petrol_price_ppp"),
        (pl.col("diesel_usd") * pl.col("fx") / pl.col("ppp"))
        .cast(pl.Float32)
        .alias(LPREFIX + "diesel_price_ppp"),
        (1000 * pl.col("vehicles") / pl.col("who_pop"))
        .cast(pl.Float32)
        .alias(LPREFIX + "vehicles_per_1000"),
        pl.col("female_lfp").cast(pl.Float32).alias(LPREFIX + "female_lfp"),
        pl.col("weekly_hours").cast(pl.Float32).alias(LPREFIX + "weekly_hours"),
        pl.col("informality").cast(pl.Float32).alias(LPREFIX + "informality"),
        pl.col("fuel_time_res").alias(LPREFIX + "fuel_time_res"),
        pl.col("fuel_imputed").alias(LPREFIX + "fuel_imputed"),
        (pl.col("female_lfp_imputed") | pl.col("weekly_hours_imputed")).alias(
            LPREFIX + "labour_imputed"
        ),
        pl.col("informality_imputed").alias(LPREFIX + "informality_imputed"),
    )


def to_attributes(attributes: pl.DataFrame, cache: Path) -> pl.DataFrame:
    """*attributes* with the country ``lctx_`` columns (null where the
    country is unknown or not built)."""
    names = value_columns()
    attributes = attributes.drop([c for c in names if c in attributes.columns])
    if not (cache / SUBDIR / "annual.parquet").exists():
        logger.warning("ctx country: not built (foundata ctx build)")
        return attributes.with_columns(
            *[pl.lit(None, pl.Float32).alias(LPREFIX + c) for c in NUMERIC],
            pl.lit(None, pl.String).alias(LPREFIX + "fuel_time_res"),
            *[pl.lit(None, pl.Boolean).alias(LPREFIX + c) for c in FLAGS],
        )
    a = attributes.with_columns(
        _iso3=pl.col("country").replace_strict(ISO3, default=None),
        _year=pl.col("year").cast(pl.Int64),
        _month=pl.col("month").cast(pl.Int64),
    )
    keys = (
        a.select(
            pl.col("_iso3").alias("iso3"),
            pl.col("_year").alias("year"),
            pl.col("_month").alias("month"),
        )
        .unique()
        .drop_nulls(["iso3", "year"])
    )
    values = values_for(keys, cache).rename(
        {"iso3": "_iso3", "year": "_year", "month": "_month"}
    )
    out = a.join(
        values,
        on=["_iso3", "_year", "_month"],
        how="left",
        nulls_equal=True,
        maintain_order="left",
    ).drop("_iso3", "_year", "_month")
    for col in ("fuel_affordability", "female_lfp"):
        n = out.filter(
            pl.col("country").is_not_null() & pl.col(LPREFIX + col).is_null()
        ).height
        if n:
            logger.warning(f"ctx country: {n} rows without {LPREFIX}{col}")
    return out


def world_samples(cache: Path, years: list[int]) -> dict:
    """Per annual ``lctx_`` country column, its values over the world's
    countries pooled over *years*, weighted by population, as a
    ``bins.World``."""
    path = cache / SUBDIR / "annual.parquet"
    if not path.exists() or not years:
        return {}
    annual = pl.read_parquet(path)
    countries = pl.read_parquet(cache / SUBDIR / "countries.parquet")
    keys = (
        countries.select("iso3")
        .join(
            pl.DataFrame({"year": years}, schema={"year": pl.Int64}),
            how="cross",
        )
        .with_columns(month=pl.lit(None, pl.Int64))
    )
    vals = values_for(keys, cache).join(
        _nearest(keys.select("iso3", "year"), annual, "population", MAX_GAP),
        on=["iso3", "year"],
        how="left",
    )
    meta = {"weight": "population", "years": [min(years), max(years)]}
    out = {}
    for c in NUMERIC:
        d = vals.select(LPREFIX + c, "population").drop_nulls()
        d = d.filter(pl.col(LPREFIX + c).is_finite())
        if d.height:
            out[LPREFIX + c] = (
                d[LPREFIX + c].to_numpy().astype(np.float64),
                d["population"].to_numpy().astype(np.float64),
                meta | {"source": "country indicators"},
            )
    return out
