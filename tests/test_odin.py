import polars as pl

from foundata import odin
from foundata.utils import get_config_path, load_yaml_config

CONFIGS_ROOT = get_config_path()

STED_MAPPING = {
    "1": "urban",
    "2": "urban",
    "3": "suburban",
    "4": "rural",
    "5": "rural",
}


def test_load_gemeente_zone():
    gemeente_zone = odin.load_gemeente_zone(CONFIGS_ROOT)

    assert set(gemeente_zone.columns) == {
        "year",
        "gemeentecode",
        "stedelijkheidsklasse",
    }
    assert len(gemeente_zone) > 0
    assert gemeente_zone["gemeentecode"].str.len_chars().eq(4).all()
    assert set(gemeente_zone["stedelijkheidsklasse"].unique()) <= {
        "1",
        "2",
        "3",
        "4",
        "5",
    }


def test_gemeente_zone_join_maps_known_and_unknown_codes():
    gemeente_zone = pl.DataFrame(
        {
            "year": [2023, 2023],
            "gemeentecode": ["0363", "1680"],
            "stedelijkheidsklasse": ["1", "5"],
        }
    )
    trips = pl.DataFrame(
        {
            "o_gemeente": ["0363", "9999"],
            "d_gemeente": ["1680", "0363"],
        }
    )

    zone_lookup = gemeente_zone.filter(pl.col("year") == 2023).select(
        "gemeentecode", "stedelijkheidsklasse"
    )
    result = (
        trips.join(
            zone_lookup.rename(
                {
                    "gemeentecode": "o_gemeente",
                    "stedelijkheidsklasse": "ozone",
                }
            ),
            on="o_gemeente",
            how="left",
            maintain_order="left_right",
        )
        .join(
            zone_lookup.rename(
                {
                    "gemeentecode": "d_gemeente",
                    "stedelijkheidsklasse": "dzone",
                }
            ),
            on="d_gemeente",
            how="left",
            maintain_order="left_right",
        )
        .with_columns(
            ozone=pl.col("ozone").replace_strict(
                STED_MAPPING, default="unknown"
            ),
            dzone=pl.col("dzone").replace_strict(
                STED_MAPPING, default="unknown"
            ),
        )
    )

    assert result["ozone"].to_list() == ["urban", "unknown"]
    assert result["dzone"].to_list() == ["rural", "urban"]


def test_resolve_activity_chain_middle_round_trip():
    # seq 2 is a round trip (dact null, e.g. Doel code 10) between two real
    # activities — it should resolve to "work" (the last known activity),
    # and the following trip's oact should pick that up.
    data = pl.DataFrame(
        {
            "pid": ["1", "1", "1"],
            "seq": [1, 2, 3],
            "oact": ["home", "unset", "unset"],
            "dact": ["work", None, "shop"],
        }
    )

    result = odin.resolve_activity_chain(data).sort("seq")

    assert result["dact"].to_list() == ["work", "work", "shop"]
    assert result["oact"].to_list() == ["home", "work", "work"]


def test_resolve_activity_chain_leading_round_trip():
    # The person's very first trip is itself a round trip — there is no
    # previous dact to inherit, so it should fall back to its own
    # VertLoc-derived oact.
    data = pl.DataFrame(
        {
            "pid": ["1", "1"],
            "seq": [1, 2],
            "oact": ["home", "unset"],
            "dact": [None, "shop"],
        }
    )

    result = odin.resolve_activity_chain(data).sort("seq")

    assert result["dact"].to_list() == ["home", "shop"]
    assert result["oact"].to_list() == ["home", "home"]


def test_resolve_activity_chain_consecutive_round_trips():
    # Two round trips in a row should both cascade to the last real
    # activity, without needing multiple passes.
    data = pl.DataFrame(
        {
            "pid": ["1", "1", "1", "1"],
            "seq": [1, 2, 3, 4],
            "oact": ["home", "unset", "unset", "unset"],
            "dact": ["work", None, None, "shop"],
        }
    )

    result = odin.resolve_activity_chain(data).sort("seq")

    assert result["dact"].to_list() == ["work", "work", "work", "shop"]
    assert result["oact"].to_list() == ["home", "work", "work", "work"]


def test_resolve_activity_chain_no_round_trips_unaffected():
    data = pl.DataFrame(
        {
            "pid": ["1", "1", "2"],
            "seq": [1, 2, 1],
            "oact": ["home", "unset", "home"],
            "dact": ["work", "home", "shop"],
        }
    )

    result = odin.resolve_activity_chain(data).sort(["pid", "seq"])

    assert result["dact"].to_list() == ["work", "home", "shop"]
    assert result["oact"].to_list() == ["home", "work", "home"]


def test_load_prevents_cross_year_pid_collisions(monkeypatch):
    # Same raw OPID ("1") appears in two different years' files — OPID is
    # only unique within a single year's release, so odin.load() must embed
    # the year into pid/hid before concatenating, or the two distinct people
    # collide into one fabricated pid.
    def fake_load_households(root, config, year):
        return pl.DataFrame(
            {
                "hid": ["1"],
                "survey_date": [f"{year}-01-01"],
                "weather_gemeente": ["0001"],
            }
        )

    def fake_load_persons(root, config, year):
        return pl.DataFrame(
            {"pid": ["1"], "hid": ["1"], "age": [30 if year == 2018 else 50]}
        )

    def fake_load_trips(root, config, year, gemeente_zone=None):
        return pl.DataFrame(
            {
                "pid": ["1"],
                "hid": ["1"],
                "tst": [480],
                "tet": [500],
                "distance": [5.0],
            }
        )

    monkeypatch.setattr(
        odin, "load_gemeente_zone", lambda configs_root: pl.DataFrame()
    )
    monkeypatch.setattr(
        odin,
        "load_weather",
        lambda configs_root: pl.DataFrame(
            {
                "date": ["2018-01-01", "2019-01-01"],
                "region_code": ["0001", "0001"],
                "max_temp_c": [5.0, 6.0],
                "rain": [False, True],
            }
        ),
    )
    monkeypatch.setattr(odin, "load_households", fake_load_households)
    monkeypatch.setattr(odin, "load_persons", fake_load_persons)
    monkeypatch.setattr(odin, "load_trips", fake_load_trips)

    attributes, trips = odin.load(
        data_root="unused",
        configs_root="unused",
        years=[2018, 2019],
        hh_config={},
        person_config={},
        trips_config={},
    )

    assert attributes["pid"].n_unique() == 2
    assert set(attributes["pid"]) == {"20181", "20191"}
    assert set(attributes["hid"]) == {"20181", "20191"}
    assert set(trips["pid"]) == {"20181", "20191"}

    ages = dict(zip(attributes["pid"], attributes["age"]))
    assert ages["20181"] == 30
    assert ages["20191"] == 50


def _write_households_tab(path, header: list[str], rows: list[list[str]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("\t".join(header) + "\n")
        for row in rows:
            f.write("\t".join(row) + "\n")


def test_load_households_dates_from_day_of_month(tmp_path):
    # The diary date is Jaar/Maand/Dag (day of the month). 2018-12-31 is a
    # Monday in ISO week 1 of 2019, which ISO-week arithmetic on Jaar/Week
    # would put in January 2018.
    hh_config = load_yaml_config(CONFIGS_ROOT / "odin" / "hh_dictionary.yaml")

    header = [
        "OP",
        "OPID",
        "HHPers",
        "HHBestInkG",
        "HHAuto",
        "HHLft1",
        "HHLft2",
        "HHLft3",
        "HHLft4",
        "Sted",
        "Weekdag",
        "Jaar",
        "Maand",
        "Dag",
        "Week",
        "WoGem",
        "WoPC",
    ]
    # Weekdag 2 == Monday.
    rows = [
        ["1", "1", "2", "11", "1", "0", "0", "0", "2"]
        + ["1", "2", "2018", "12", "31", "1", "3", "9901"]
    ]
    _write_households_tab(
        tmp_path / "2018" / odin.DATA_FILES[2018], header, rows
    )

    result = odin.load_households(tmp_path, hh_config, 2018)

    assert result["survey_date"].to_list() == ["2018-12-31"]
    assert str(result["date"][0]) == "2018-12-31"
    assert result["weather_gemeente"].to_list() == ["0003"]
    # the postcode is the finer home location
    assert result["hh_location"].to_list() == ["odin/pc4/9901"]
    assert result["hh_adults"].to_list() == [2]
    assert result["hh_children"].to_list() == [0]


def test_load_households_nulls_dans_privacy_codes(tmp_path):
    # 2024's Wogem_DANS24 uses codes 9000-9008 as statistical-disclosure
    # placeholders for small municipalities grouped for privacy — these
    # aren't real gemeenten and can't be geocoded, so should become null
    # rather than being treated as a normal (zero-padded) gemeente code.
    hh_config = load_yaml_config(CONFIGS_ROOT / "odin" / "hh_dictionary.yaml")

    header = [
        "OP",
        "OPID",
        "HHPers_DANS24",
        "HHGestInkG",
        "HHAuto_DANS24",
        "HHLft1_DANS24",
        "HHLft2_DANS24",
        "HHLft3_DANS24",
        "HHLft4_DANS24",
        "Sted",
        "Weekdag",
        "Jaar",
        "Maand",
        "Dag",
        "Week",
        "Wogem_DANS24",
    ]
    # 2024-12-29 is a Sunday; Weekdag 1 == Sunday.
    rows = [
        ["1", "1", "2", "11", "1", "0", "0", "0", "2"]
        + ["1", "1", "2024", "12", "29", "52", "9000"]
    ]
    _write_households_tab(
        tmp_path / "2024" / odin.DATA_FILES[2024], header, rows
    )

    result = odin.load_households(tmp_path, hh_config, 2024)

    assert result["survey_date"].to_list() == ["2024-12-29"]
    assert result["weather_gemeente"].to_list() == [None]
    assert result["hh_location"].to_list() == [None]


def test_household_members_counts_age_groups():
    df = pl.DataFrame(
        {
            "hh_size": ["4"],
            "hh_lft1": ["1"],
            "hh_lft2": ["0"],
            "hh_lft3": ["1"],
            "hh_lft4": ["2"],
        }
    )
    result = df.select(**odin.household_members(None))
    assert result.row(0, named=True) == {"hh_adults": 2, "hh_children": 2}


def test_household_members_dans_2024_top_codes():
    top_codes = {"hh_size": 6, "adults": 4}
    # HHLft1-3 are yes/no flags; HHLft4 and hh_size are top-coded
    df = pl.DataFrame(
        {
            "hh_size": ["4", "6", "5", "6", "4"],
            "hh_lft1": ["1", "1", "0", "0", "0"],
            "hh_lft2": ["1", "0", "0", "0", "0"],
            "hh_lft3": ["0", "0", "0", "0", "0"],
            "hh_lft4": ["2", "2", "4", "4", "4"],
        }
    )
    result = df.select(**odin.household_members(top_codes))
    assert result["hh_adults"].to_list() == [2, 2, 5, None, 4]
    assert result["hh_children"].to_list() == [2, None, 0, 0, 0]


def test_household_members_more_adults_than_members():
    # 3 adults in a household of 2 that also has children: both unknown
    df = pl.DataFrame(
        {
            "hh_size": ["2", "3"],
            "hh_lft1": ["1", "1"],
            "hh_lft2": ["0", "0"],
            "hh_lft3": ["0", "0"],
            "hh_lft4": ["3", "2"],
        }
    )
    result = df.select(**odin.household_members({"hh_size": 6, "adults": 4}))
    assert result["hh_adults"].to_list() == [None, 2]
    assert result["hh_children"].to_list() == [None, 1]
