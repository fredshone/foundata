from pathlib import Path
from typing import Optional

import polars as pl
from loguru import logger

from . import location
from .fix import day_wrap
from .utils import config_for_year, sample_to_euro, table_joiner

AUD_TO_EURO = 0.6

SOURCE = "qhts"
CONTINENT = "oceania"


def load_years(
    data_root: str | Path,
    years: list[str],
    hh_config: dict,
    person_config: dict,
    trips_config: dict,
    zones_mapping: Optional[pl.DataFrame] = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    all_attributes = []
    all_trips = []

    logger.info("Loading QHTS...")
    for year in years:
        logger.info(f"Loading {year}...")

        yr = year[3:5] + year[5:7]

        hh_config_year = config_for_year(hh_config, year)
        person_config_year = config_for_year(person_config, year)
        trips_config_year = config_for_year(trips_config, year)

        hh_columns = list(hh_config_year["column_mappings"].keys())
        person_columns = list(person_config_year["column_mappings"].keys())
        trips_columns = list(trips_config_year["column_mappings"].keys())

        hhs = pl.read_csv(
            data_root / year / "1_QTS_HOUSEHOLDS.csv",
            columns=hh_columns,
            null_values="Missing/Refused",
        )
        hhs = preprocess_households(hhs, hh_config_year, year=year)

        persons = pl.read_csv(
            data_root / year / "2_QTS_PERSONS.csv", columns=person_columns
        )
        persons = preprocess_persons(persons, person_config_year, year=year)

        attributes = table_joiner(hhs, persons, on="hid")

        trips = pl.read_csv(
            data_root / year / "5_QTS_TRIPS.csv",
            columns=trips_columns,
            null_values="Missing",
        )
        trips = preprocess_trips(trips, trips_config_year, year=year)
        trips = day_wrap(trips)
        trips = trips.with_columns(
            origin_sa1=location.clean("ozone", valid=r"\d{11}"),
            destination_sa1=location.clean("dzone", valid=r"\d{11}"),
        )
        trips = location.add_trip_ends(trips, source="qhts")

        if zones_mapping is not None:
            trips = (
                trips.join(
                    zones_mapping,
                    left_on="ozone",
                    right_on="SA1_MAINCODE_2021",
                    how="left",
                )
                .drop("ozone")
                .rename({"hh_zone": "ozone"})
            )
            trips = (
                trips.join(
                    zones_mapping,
                    left_on="dzone",
                    right_on="SA1_MAINCODE_2021",
                    how="left",
                )
                .drop("dzone")
                .rename({"hh_zone": "dzone"})
            )
            trips = trips.with_columns(
                ozone=pl.col("ozone").fill_null("unknown"),
                dzone=pl.col("dzone").fill_null("unknown"),
            )

        attributes = attributes.with_columns(
            pid=pl.lit(yr) + pl.col("pid").cast(pl.String),
            hid=pl.lit(yr) + pl.col("hid").cast(pl.String),
            access_egress_distance=pl.lit(None, dtype=pl.Float32),
        )
        trips = trips.with_columns(
            pid=pl.lit(yr) + pl.col("pid").cast(pl.String)
        )

        all_attributes.append(attributes)
        all_trips.append(trips)

    attributes = pl.concat(all_attributes)
    trips = pl.concat(all_trips)

    return attributes, trips


def preprocess_households(
    hhs: pl.DataFrame, config: dict, year: str
) -> pl.DataFrame:
    column_mapping = config["column_mappings"]

    day_mapping = config["day"]
    dwell_mapping = config["dwelling"]
    rurality_mapping = config["hh_zone"]

    hhs = hhs.select(column_mapping.keys()).rename(column_mapping)

    hhs = hhs.with_columns(
        date=pl.concat_str(
            "year", "month", "day_of_month", separator="-"
        ).str.to_date("%Y-%-m-%-d", strict=False),
        day=pl.col("day").replace_strict(day_mapping).fill_null("unknown"),
        month=pl.col("month").cast(pl.Int8),
        year=pl.col("year").cast(pl.Int32),
        dwelling=pl.col("dwelling")
        .replace_strict(dwell_mapping)
        .fill_null("unknown"),
        hh_zone=pl.col("hh_zone")
        .replace_strict(rurality_mapping, default=pl.col("hh_zone"))
        .fill_null("unknown"),
    )
    hhs = hhs.with_columns(home_sa1=location.clean("home_sa1", valid=r"\d{11}"))
    hhs = location.add(hhs, source="qhts")

    hhs = hhs.filter(pl.col("hid").is_not_null())

    return hhs


def preprocess_persons(
    persons: pl.DataFrame, config: dict, year: str
) -> pl.DataFrame:
    column_mapping = config["column_mappings"]
    persons = persons.select(column_mapping.keys()).rename(column_mapping)

    age_mapping = config["age"]
    sex_mapping = config["sex"]
    relationship_mapping = config["relationship"]
    has_licence_mapping = config["has_licence"]
    employment_mapping = config["employment"]
    occupation_mapping = config["occupation"]
    income_mapping = config["income"]
    disability_mapping = config["disability"]

    persons = persons.with_columns(
        age=pl.col("age")
        .replace_strict(age_mapping)
        .map_elements(sample_to_euro, return_dtype=pl.Int32)
    )

    persons = persons.with_columns(
        pl.col("sex").replace_strict(sex_mapping).alias("sex")
    )

    persons = persons.with_columns(
        pl.col("relationship")
        .replace_strict(relationship_mapping, default=pl.col("relationship"))
        .fill_null("self")
    )

    persons = persons.with_columns(
        pl.col("has_licence").replace_strict(has_licence_mapping)
    )

    persons = persons.with_columns(
        pl.col("employment")
        .replace_strict(employment_mapping, default=pl.col("employment"))
        .fill_null("unknown")
    )

    persons = persons.with_columns(
        pl.col("occupation")
        .replace_strict(occupation_mapping)
        .fill_null("unknown")
    )

    persons = persons.with_columns(
        pl.col("disability").replace_strict(
            disability_mapping, default=pl.lit("no")
        )
    )

    persons = persons.with_columns(
        country=pl.lit("aus"),
        continent=pl.lit(CONTINENT),
        survey=pl.lit(SOURCE) + pl.lit(year),
        source=pl.lit(SOURCE),
        race=pl.lit("unknown"),
        can_wfh=pl.lit("unknown"),
        ownership=pl.lit("unknown"),
        education=pl.lit("unknown"),
    )

    if "income" in persons.columns:
        persons = persons.with_columns(
            income=pl.col("income")
            .replace_strict(
                income_mapping,
                default=pl.lit([0]),
                return_dtype=pl.List(pl.Int32),
            )
            .map_elements(
                lambda bounds: sample_to_euro(bounds, AUD_TO_EURO),
                return_dtype=pl.Int32,
            )
        )
        persons = persons.with_columns(
            hh_income=pl.when(pl.col("income").is_not_null().any().over("hid"))
            .then(pl.col("income").sum().over("hid"))
            .otherwise(None)
        ).drop("income")
    else:
        persons = persons.with_columns(hh_income=pl.lit(None, dtype=pl.Int32))

    persons = persons.filter(pl.col("pid").is_not_null())

    return persons


def load_zone_mapping(path: str | Path) -> pl.DataFrame:
    mapping = {
        "Rural Balance": "rural",
        "Bounded Locality": "rural",
        "Other Urban": "suburban",
        "Major Urban": "urban",
    }
    zones = (
        pl.read_csv(path, columns=["SA1_MAINCODE_2021", "SOS_NAME_2021"])
        .with_columns(
            hh_zone=pl.col("SOS_NAME_2021")
            .replace_strict(mapping, default="unknown")
            .fill_null("unknown")
        )
        .drop("SOS_NAME_2021")
    )

    return zones


def preprocess_trips(
    trips: pl.DataFrame, config: dict, year: str
) -> pl.DataFrame:
    column_mapping = config["column_mappings"]
    trips = trips.select(column_mapping.keys()).rename(column_mapping)

    # QHTS's raw STARTIME/ARRTIME are TIME-codes anchored at 4:00am (per the
    # survey's R_TIME.csv lookup table: TIME=0 -> 04:00:00), not literal
    # minutes-since-midnight. Shift by 4 hours to align with the template's
    # midnight-relative tst/tet convention.
    trips = trips.with_columns(tst=pl.col("tst") + 240, tet=pl.col("tet") + 240)

    mode_map = config["mode_mappings"]
    act_map = config["act_mappings"]
    trips = trips.with_columns(
        pl.col("mode").replace_strict(mode_map),
        pl.col("oact").replace_strict(act_map),
        pl.col("dact").replace_strict(act_map),
    )

    return trips
