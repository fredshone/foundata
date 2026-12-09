import polars as pl
from typer.testing import CliRunner

from foundata import filter
from foundata.cli import app


def make_attrs(pids: list[str]) -> pl.DataFrame:
    return pl.DataFrame({"pid": pids})


def make_trips(
    pids: list[str],
    tsts: list[int],
    tets: list[int],
    seqs: list[int] | None = None,
) -> pl.DataFrame:
    n = len(pids)
    seqs = seqs or list(range(n))
    return pl.DataFrame({"pid": pids, "seq": seqs, "tst": tsts, "tet": tets})


# --- trips_on_endings ---


def make_trips_with_tet(pids: list[str], tets: list[int]) -> pl.DataFrame:
    n = len(pids)
    return pl.DataFrame(
        {"pid": pids, "seq": list(range(n)), "tst": [0] * n, "tet": tets}
    )


def test_trips_on_endings_removes_trips_over_limit():
    trips = make_trips_with_tet(["p1", "p1", "p2"], [500, 1500, 800])
    result = filter.trips_on_endings(trips, time_limit=1440)
    assert len(result) == 2
    assert set(result["pid"]) == {"p1", "p2"}
    assert list(result["tet"]) == [500, 800]


def test_trips_on_endings_keeps_trip_at_limit():
    """tet == time_limit is kept (inclusive boundary)."""
    trips = make_trips_with_tet(["p1", "p1"], [1440, 1441])
    result = filter.trips_on_endings(trips, time_limit=1440)
    assert len(result) == 1
    assert result["tet"][0] == 1440


def test_trips_on_endings_default_limit_is_1440():
    trips = make_trips_with_tet(["p1", "p1"], [1440, 1441])
    result = filter.trips_on_endings(trips)
    assert len(result) == 1


def test_trips_on_endings_custom_limit():
    trips = make_trips_with_tet(["p1", "p1", "p1"], [200, 500, 900])
    result = filter.trips_on_endings(trips, time_limit=500)
    assert len(result) == 2
    assert all(t <= 500 for t in result["tet"])


def test_trips_on_endings_partial_plan_keeps_pid():
    """Plan with some trips over limit loses those trips but stays in result."""
    trips = make_trips_with_tet(["p1", "p1", "p1"], [400, 1500, 1600])
    result = filter.trips_on_endings(trips, time_limit=1440)
    assert len(result) == 1
    assert result["pid"][0] == "p1"


def test_trips_on_endings_all_trips_over_limit_removes_pid():
    trips = make_trips_with_tet(["p1", "p1", "p2"], [1500, 1600, 800])
    result = filter.trips_on_endings(trips, time_limit=1440)
    assert set(result["pid"]) == {"p2"}


def test_trips_on_endings_keeps_all_when_none_exceed_limit():
    trips = make_trips_with_tet(["p1", "p2", "p3"], [100, 500, 1440])
    result = filter.trips_on_endings(trips, time_limit=1440)
    assert len(result) == 3


# --- negative_trips ---


def test_negative_trips_removes_plans():
    attrs = make_attrs(["p1", "p2"])
    trips = make_trips(
        ["p1", "p1", "p2"],
        [100, 500, 200],
        [200, 400, 300],  # p1 second trip: tst=500 > tet=400 → bad
    )
    clean_attrs, clean_trips = filter.negative_trips(attrs, trips)
    assert set(clean_attrs["pid"]) == {"p2"}
    assert set(clean_trips["pid"]) == {"p2"}


def test_negative_trips_keeps_good_plans():
    attrs = make_attrs(["p1"])
    trips = make_trips(["p1", "p1"], [100, 200], [150, 250])
    clean_attrs, clean_trips = filter.negative_trips(attrs, trips)
    assert len(clean_attrs) == 1
    assert len(clean_trips) == 2


# --- negative_activities ---


def test_negative_activities_removes_plans():
    attrs = make_attrs(["p1", "p2"])
    # p1: second trip starts before first ends (tst < previous tet)
    trips = pl.DataFrame(
        {
            "pid": ["p1", "p1", "p2"],
            "seq": [0, 1, 0],
            "tst": [100, 150, 200],  # p1: tst[1]=150 < tet[0]=200 → overlap
            "tet": [200, 300, 300],
        }
    )
    clean_attrs, clean_trips = filter.negative_activities(attrs, trips)
    assert set(clean_attrs["pid"]) == {"p2"}


# --- null_times ---


def test_null_times_removes_plans():
    attrs = make_attrs(["p1", "p2"])
    trips = pl.DataFrame(
        {
            "pid": ["p1", "p2"],
            "seq": [0, 0],
            "tst": [None, 100],
            "tet": [200, 300],
        }
    )
    clean_attrs, clean_trips = filter.null_times(attrs, trips)
    assert set(clean_attrs["pid"]) == {"p2"}
    assert set(clean_trips["pid"]) == {"p2"}


# --- time_consistent (all three combined) ---


def test_time_consistent_chains_all_three():
    attrs = make_attrs(["p1", "p2", "p3"])
    trips = pl.DataFrame(
        {
            "pid": ["p1", "p2", "p2", "p3"],
            "seq": [0, 0, 1, 0],
            "tst": [None, 100, 90, 200],  # p1: null tst; p2: overlap; p3: ok
            "tet": [200, 200, 300, 300],
        }
    )
    clean_attrs, clean_trips = filter.time_consistent(attrs, trips)
    assert set(clean_attrs["pid"]) == {"p3"}


# --- home_based ---


def make_trips_with_acts(
    pids: list[str], seqs: list[int], oacts: list[str], dacts: list[str]
) -> pl.DataFrame:
    # times clear of midnight, so only home_based's zero-length home checks
    # look at them
    return pl.DataFrame(
        {"pid": pids, "seq": seqs, "oact": oacts, "dact": dacts}
    ).with_columns(
        tst=(pl.col("seq") + 1) * 60, tet=(pl.col("seq") + 1) * 60 + 10
    )


def test_home_based_keeps_home_based_plans():
    attrs = make_attrs(["p1"])
    trips = make_trips_with_acts(
        ["p1", "p1"], [0, 1], ["home", "work"], ["work", "home"]
    )
    clean_attrs, clean_trips = filter.home_based(attrs, trips)
    assert set(clean_attrs["pid"]) == {"p1"}
    assert len(clean_trips) == 2


def test_home_based_keeps_home_to_home_plans():
    attrs = make_attrs(["p1"])
    trips = make_trips_with_acts(["p1"], [0], ["home"], ["home"])
    clean_attrs, clean_trips = filter.home_based(attrs, trips)
    assert set(clean_attrs["pid"]) == {"p1"}
    assert len(clean_trips) == 1


def test_home_based_removes_non_home_start():
    attrs = make_attrs(["p1", "p2"])
    trips = make_trips_with_acts(
        ["p1", "p1", "p2", "p2"],
        [0, 1, 0, 1],
        ["work", "home", "home", "work"],  # p1 starts at work → removed
        ["home", "home", "work", "home"],
    )
    clean_attrs, clean_trips = filter.home_based(attrs, trips)
    assert set(clean_attrs["pid"]) == {"p2"}
    assert set(clean_trips["pid"]) == {"p2"}


def test_home_based_removes_non_home_end():
    attrs = make_attrs(["p1", "p2"])
    trips = make_trips_with_acts(
        ["p1", "p1", "p2", "p2"],
        [0, 1, 0, 1],
        ["home", "work", "home", "work"],
        ["work", "work", "work", "home"],  # p1 ends at work → removed
    )
    clean_attrs, clean_trips = filter.home_based(attrs, trips)
    assert set(clean_attrs["pid"]) == {"p2"}
    assert set(clean_trips["pid"]) == {"p2"}


def test_home_based_uses_seq_order():
    """Trips provided out of seq order should still be evaluated correctly."""
    attrs = make_attrs(["p1"])
    trips = pl.DataFrame(
        {
            "pid": ["p1", "p1"],
            "seq": [1, 0],  # reversed
            "oact": ["work", "home"],
            "dact": ["home", "work"],
            "tst": [600, 480],
            "tet": [620, 500],
        }
    )
    clean_attrs, clean_trips = filter.home_based(attrs, trips)
    assert set(clean_attrs["pid"]) == {"p1"}


def test_home_based_removes_zero_length_first_home():
    # p1's first trip leaves at minute 0, so its first home lasts no time
    attrs = make_attrs(["p1", "p2"])
    trips = make_trips_with_acts(
        ["p1", "p1", "p2", "p2"],
        [0, 1, 0, 1],
        ["home", "shop", "home", "shop"],
        ["shop", "home", "shop", "home"],
    ).with_columns(tst=pl.Series([0, 10, 1, 10]))
    clean_attrs, clean_trips = filter.home_based(attrs, trips)
    assert set(clean_attrs["pid"]) == {"p2"}
    assert set(clean_trips["pid"]) == {"p2"}


def test_home_based_removes_zero_length_last_home():
    # p1's last trip leaves at minute 1440, so its last home lasts no time
    attrs = make_attrs(["p1", "p2"])
    trips = make_trips_with_acts(
        ["p1", "p1", "p2", "p2"],
        [0, 1, 0, 1],
        ["home", "shop", "home", "shop"],
        ["shop", "home", "shop", "home"],
    ).with_columns(
        tst=pl.Series([600, 1440, 600, 1430]),
        tet=pl.Series([610, 1440, 610, 1440]),
    )
    clean_attrs, clean_trips = filter.home_based(attrs, trips)
    assert set(clean_attrs["pid"]) == {"p2"}
    assert set(clean_trips["pid"]) == {"p2"}


def test_home_based_keeps_pids_with_no_trips():
    # p2 stayed home all day (no trip rows) — trivially home-based, not
    # penalised for having nothing to check.
    attrs = make_attrs(["p1", "p2"])
    trips = make_trips_with_acts(["p1"], [0], ["home"], ["home"])
    clean_attrs, clean_trips = filter.home_based(attrs, trips)
    assert set(clean_attrs["pid"]) == {"p1", "p2"}
    assert set(clean_trips["pid"]) == {"p1"}


def test_home_based_none_attributes():
    trips = make_trips_with_acts(
        ["p1", "p1", "p2"],
        [0, 1, 0],
        ["home", "work", "work"],
        ["work", "home", "home"],
    )
    clean_attrs, clean_trips = filter.home_based(None, trips)
    assert clean_attrs is None
    assert set(clean_trips["pid"]) == {"p1"}


# --- filter_consecutive_activities ---
# Combines consecutive same-type activities by removing the redundant trip
# between them, rather than filtering out whole plans. See
# foundata.utils.combine_consecutive_acts for the underlying logic/tests.


def test_consecutive_activities_combines_consecutive_home_only():
    attrs = make_attrs(["p1", "p2"])
    trips = make_trips_with_acts(
        ["p1", "p2", "p2"],
        [0, 0, 1],
        ["home", "home", "work"],  # p1: home->home self-loop trip → removed
        ["home", "work", "home"],
    )
    clean_attrs, clean_trips = filter.filter_consecutive_activities(
        attrs, trips
    )
    assert set(clean_attrs["pid"]) == {"p1", "p2"}
    assert "p1" not in set(clean_trips["pid"])
    assert set(clean_trips["pid"]) == {"p2"}


def test_consecutive_activities_combines_consecutive_home_within_day():
    attrs = make_attrs(["p1", "p2"])
    trips = make_trips_with_acts(
        ["p1", "p1", "p1", "p1", "p1", "p2", "p2"],
        [0, 1, 2, 3, 4, 0, 1],
        [
            "home",
            "shop",
            "home",
            "home",
            "other",
            "home",
            "work",
        ],  # p1: home->home trip (seq 2) merges the two home acts
        ["shop", "home", "home", "other", "home", "work", "home"],
    )
    clean_attrs, clean_trips = filter.filter_consecutive_activities(
        attrs, trips
    )
    assert set(clean_attrs["pid"]) == {"p1", "p2"}
    p1_trips = clean_trips.filter(pl.col("pid") == "p1")
    assert p1_trips["seq"].to_list() == [0, 1, 3, 4]


def test_consecutive_activities_combines_consecutive_work():
    attrs = make_attrs(["p1", "p2"])
    trips = make_trips_with_acts(
        ["p1", "p1", "p2", "p2"],
        [0, 1, 0, 1],
        [
            "work",
            "work",
            "home",
            "work",
        ],  # p1: dact[0]==dact[1]==home → seq 1 merges into seq 0's activity
        ["home", "home", "work", "home"],
    )
    clean_attrs, clean_trips = filter.filter_consecutive_activities(
        attrs, trips
    )
    assert set(clean_attrs["pid"]) == {"p1", "p2"}
    p1_trips = clean_trips.filter(pl.col("pid") == "p1")
    assert p1_trips["seq"].to_list() == [0]


def test_consecutive_activities_combines_consecutive_education():
    attrs = make_attrs(["p1", "p2"])
    trips = make_trips_with_acts(
        ["p1", "p1", "p2"],
        [0, 1, 0],
        [
            "education",
            "education",
            "work",
        ],  # p1: consecutive education dacts (home,home) → seq 1 removed
        ["home", "home", "home"],
    )
    clean_attrs, clean_trips = filter.filter_consecutive_activities(
        attrs, trips
    )
    assert set(clean_attrs["pid"]) == {"p1", "p2"}
    p1_trips = clean_trips.filter(pl.col("pid") == "p1")
    assert p1_trips["seq"].to_list() == [0]


def test_consecutive_activities_keeps_plans_without_consecutive_nonconsecutive():
    attrs = make_attrs(["p1"])
    trips = make_trips_with_acts(
        ["p1", "p1"],
        [0, 1],
        ["home", "work"],  # different oacts → keep
        ["work", "home"],
    )
    clean_attrs, clean_trips = filter.filter_consecutive_activities(
        attrs, trips
    )
    assert len(clean_attrs) == 1
    assert len(clean_trips) == 2


def test_consecutive_activities_keeps_consecutive_acts_not_in_list():
    attrs = make_attrs(["p1"])
    trips = make_trips_with_acts(
        ["p1", "p1"],
        [0, 1],
        [
            "shop",
            "shop",
        ],  # consecutive, but "other" not in default non_consecutive_types
        ["other", "other"],
    )
    clean_attrs, clean_trips = filter.filter_consecutive_activities(
        attrs, trips
    )
    assert len(clean_attrs) == 1
    assert len(clean_trips) == 2


def test_consecutive_activities_custom_non_consecutive_types():
    attrs = make_attrs(["p1", "p2"])
    trips = make_trips_with_acts(
        ["p1", "p1", "p2", "p2"],
        [0, 1, 0, 1],
        [
            "home",
            "home",
            "work",
            "home",
        ],  # p1: consecutive shop destinations, custom list → merged
        ["shop", "shop", "home", "home"],
    )
    clean_attrs, clean_trips = filter.filter_consecutive_activities(
        attrs, trips, non_consecutive_types=["shop"]
    )
    assert set(clean_attrs["pid"]) == {"p1", "p2"}
    p1_trips = clean_trips.filter(pl.col("pid") == "p1")
    assert p1_trips["seq"].to_list() == [0]


def test_consecutive_activities_none_attributes():
    trips = make_trips_with_acts(
        ["p1", "p1", "p2"],
        [0, 1, 0],
        ["work", "work", "home"],
        ["home", "home", "work"],  # p1: dact[0]==dact[1]==home → seq 1 removed
    )
    clean_attrs, clean_trips = filter.filter_consecutive_activities(None, trips)
    assert clean_attrs is None
    p1_trips = clean_trips.filter(pl.col("pid") == "p1")
    assert p1_trips["seq"].to_list() == [0]
    assert set(clean_trips["pid"]) == {"p1", "p2"}


def test_consecutive_activities_inconsistent_oact_dact_chain():
    """Regression: consecutive dacts are detected even when oact[i] != dact[i-1]."""
    attrs = make_attrs(["p1", "p2"])
    trips = make_trips_with_acts(
        ["p1", "p1", "p1", "p2"],
        [0, 1, 2, 0],
        [
            "home",
            "shop",
            "work",
            "home",
        ],  # p1: oact[2]=work but dact[1]==dact[2]==home
        ["shop", "home", "home", "work"],
    )
    clean_attrs, clean_trips = filter.filter_consecutive_activities(
        attrs, trips, non_consecutive_types=["home"]
    )
    assert set(clean_attrs["pid"]) == {"p1", "p2"}
    p1_trips = clean_trips.filter(pl.col("pid") == "p1")
    assert p1_trips["seq"].to_list() == [0, 1]


# --- activity_consistency ---


def test_activity_consistency_removes_inconsistent():
    attrs = make_attrs(["p1", "p2"])
    trips = pl.DataFrame(
        {
            "pid": ["p1", "p1", "p2", "p2"],
            "seq": [0, 1, 0, 1],
            "oact": ["home", "work", "home", "work"],
            "dact": [
                "shop",
                "home",
                "work",
                "home",
            ],  # p1: dact[0]=shop, oact[1]=work → mismatch
        }
    )
    clean_attrs, clean_trips = filter.activity_consistency(attrs, trips)
    assert set(clean_attrs["pid"]) == {"p2"}
    assert set(clean_trips["pid"]) == {"p2"}


def test_activity_consistency_keeps_consistent():
    attrs = make_attrs(["p1"])
    trips = make_trips_with_acts(
        ["p1", "p1"], [0, 1], ["home", "work"], ["work", "home"]
    )
    clean_attrs, clean_trips = filter.activity_consistency(attrs, trips)
    assert len(clean_attrs) == 1
    assert len(clean_trips) == 2


def test_activity_consistency_skips_unknown():
    attrs = make_attrs(["p1"])
    trips = pl.DataFrame(
        {
            "pid": ["p1", "p1"],
            "seq": [0, 1],
            "oact": ["home", "unknown"],
            "dact": ["unknown", "home"],  # dact[0]=unknown → skip check
        }
    )
    clean_attrs, clean_trips = filter.activity_consistency(attrs, trips)
    assert len(clean_attrs) == 1


def test_activity_consistency_none_attributes():
    trips = pl.DataFrame(
        {
            "pid": ["p1", "p1", "p2"],
            "seq": [0, 1, 0],
            "oact": ["home", "work", "home"],
            "dact": [
                "shop",
                "home",
                "work",
            ],  # p1: dact[0]=shop, oact[1]=work → mismatch
        }
    )
    clean_attrs, clean_trips = filter.activity_consistency(None, trips)
    assert clean_attrs is None
    assert set(clean_trips["pid"]) == {"p2"}


# --- filter.columns ---


def test_columns_trims_to_template(sample_attributes_df, sample_trips_df):
    attrs_extra = sample_attributes_df.with_columns(
        pl.lit("junk").alias("raw_col_x")
    )
    trips_extra = sample_trips_df.with_columns(pl.lit(99).alias("raw_seq_x"))
    clean_attrs, clean_trips = filter.columns(attrs_extra, trips_extra)
    assert "raw_col_x" not in clean_attrs.columns
    assert "raw_seq_x" not in clean_trips.columns
    # All template columns are present
    from foundata import utils

    assert set(utils.get_template_attributes().keys()).issubset(
        set(clean_attrs.columns)
    )
    assert set(utils.get_template_trips().keys()).issubset(
        set(clean_trips.columns)
    )


def test_filter_attributes_numeric_key(tmp_path):
    attrs = pl.DataFrame({"pid": ["a", "b", "c"], "year": [2022, 2023, 2023]})
    trips = pl.DataFrame({"pid": ["a", "b", "c"], "seq": [1, 1, 2]})
    attrs_path = tmp_path / "attrs.csv"
    trips_path = tmp_path / "trips.csv"
    attrs.write_csv(attrs_path)
    trips.write_csv(trips_path)

    out_dir = tmp_path / "out"

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "filter",
            "attributes",
            "-a",
            str(attrs_path),
            "-t",
            str(trips_path),
            "-k",
            "year",
            "-v",
            "2023",
            "-o",
            str(out_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    out_attrs = pl.read_csv(out_dir / "attrs.csv")
    assert len(out_attrs) == 2
    assert set(out_attrs["pid"].to_list()) == {"b", "c"}


# --- missing_acts ---


def test_missing_acts_drops_unknown_or_null_activities_only():
    # unknown mode is fine (e.g. TUS has no mode at all); unknown/null acts
    # drop the whole plan
    trips = pl.DataFrame(
        {
            "pid": ["a", "a", "b", "c"],
            "oact": ["home", "work", "home", None],
            "dact": ["work", "home", "unknown", "home"],
            "mode": ["unknown", None, "car", "car"],
        }
    )
    attrs = make_attrs(["a", "b", "c", "d"])

    attrs_out, trips_out = filter.missing_acts(attrs, trips)

    assert trips_out["pid"].to_list() == ["a", "a"]
    assert attrs_out["pid"].to_list() == ["a", "d"]


def make_mode_trip(mode: str, distance: float, duration: int) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "pid": ["a"],
            "seq": [0],
            "mode": [mode],
            "tst": [600],
            "tet": [600 + duration],
            "distance": [distance],
        }
    )


def feasible(df: pl.DataFrame) -> bool:
    _, result = filter.feasible_trips(None, df)
    return len(result) == 1


def test_feasible_trips_rail_allows_high_speed():
    # 500 km in 2 hours is 250 km/h: fine for rail, too fast by car
    assert feasible(make_mode_trip("rail", 500, 120))
    assert not feasible(make_mode_trip("car", 500, 120))


def test_feasible_trips_rail_speed_limit():
    # 700 km in 2 hours is 350 km/h, over the rail limit
    assert not feasible(make_mode_trip("rail", 700, 120))


def test_feasible_trips_max_distance():
    assert feasible(make_mode_trip("rail", 900, 240))
    assert not feasible(make_mode_trip("rail", 1100, 300))


def _filter_attributes(*args):
    return CliRunner().invoke(
        app, ["filter", "attributes", *[str(a) for a in args]]
    )


def test_filter_attributes_without_targets(tmp_path):
    attrs_path = tmp_path / "attrs.csv"
    pl.DataFrame({"pid": ["a", "b"], "sex": ["f", "m"]}).write_csv(attrs_path)
    out_dir = tmp_path / "out"

    result = _filter_attributes(
        "-a", attrs_path, "-k", "sex", "-v", "f", "-o", out_dir
    )

    assert result.exit_code == 0, result.output
    assert pl.read_csv(out_dir / "attrs.csv")["pid"].to_list() == ["a"]
    assert [p.name for p in out_dir.iterdir()] == ["attrs.csv"]


def test_filter_attributes_multiple_targets(tmp_path):
    attrs_path = tmp_path / "attrs.csv"
    trips_path = tmp_path / "trips.parquet"
    acts_path = tmp_path / "acts.csv"
    pl.DataFrame({"pid": [1, 2, 3], "sex": ["f", "m", "f"]}).write_csv(
        attrs_path
    )
    pl.DataFrame({"pid": [1, 1, 2, 3], "seq": [0, 1, 0, 0]}).write_parquet(
        trips_path
    )
    pl.DataFrame({"pid": [3, 2, 1], "act": ["home"] * 3}).write_csv(acts_path)
    out_dir = tmp_path / "out"

    result = _filter_attributes(
        "-a", attrs_path, "-k", "sex", "-v", "f",
        "-t", trips_path, "-t", acts_path, "-o", out_dir,
    )  # fmt: skip

    assert result.exit_code == 0, result.output
    assert pl.read_parquet(out_dir / "trips.parquet")["pid"].to_list() == [
        1,
        1,
        3,
    ]
    assert pl.read_csv(out_dir / "acts.csv")["pid"].to_list() == [3, 1]


def test_filter_attributes_explicit_target_outputs(tmp_path):
    attrs_path = tmp_path / "attrs.csv"
    a_path, b_path = tmp_path / "a.csv", tmp_path / "b.csv"
    pl.DataFrame({"pid": ["x", "y"], "sex": ["f", "m"]}).write_csv(attrs_path)
    pl.DataFrame({"pid": ["x", "y"]}).write_csv(a_path)
    pl.DataFrame({"pid": ["y", "x"]}).write_csv(b_path)

    result = _filter_attributes(
        "-a", attrs_path, "-k", "sex", "-v", "m",
        "-t", a_path, "-t", b_path,
        "-ot", tmp_path / "a_out.csv", "-ot", tmp_path / "b_out.csv",
    )  # fmt: skip

    assert result.exit_code == 0, result.output
    assert pl.read_csv(tmp_path / "a_out.csv")["pid"].to_list() == ["y"]
    assert pl.read_csv(tmp_path / "b_out.csv")["pid"].to_list() == ["y"]


def test_filter_attributes_rejects_target_without_pid(tmp_path):
    attrs_path = tmp_path / "attrs.csv"
    bad_path = tmp_path / "bad.csv"
    pl.DataFrame({"pid": ["a"], "sex": ["f"]}).write_csv(attrs_path)
    pl.DataFrame({"person": ["a"]}).write_csv(bad_path)

    result = _filter_attributes(
        "-a", attrs_path, "-k", "sex", "-v", "f", "-t", bad_path
    )

    assert result.exit_code != 0
    assert not (tmp_path / "attrs_filtered.csv").exists()


def test_filter_attributes_rejects_mismatched_output_targets(tmp_path):
    attrs_path = tmp_path / "attrs.csv"
    t_path = tmp_path / "t.csv"
    pl.DataFrame({"pid": ["a"], "sex": ["f"]}).write_csv(attrs_path)
    pl.DataFrame({"pid": ["a"]}).write_csv(t_path)

    result = _filter_attributes(
        "-a", attrs_path, "-k", "sex", "-v", "f",
        "-t", t_path, "-ot", tmp_path / "x.csv", "-ot", tmp_path / "y.csv",
    )  # fmt: skip

    assert result.exit_code != 0


def test_filter_attributes_rejects_colliding_outputs(tmp_path):
    attrs_path = tmp_path / "attrs.csv"
    (tmp_path / "one").mkdir()
    (tmp_path / "two").mkdir()
    pl.DataFrame({"pid": ["a"], "sex": ["f"]}).write_csv(attrs_path)
    for d in ("one", "two"):
        pl.DataFrame({"pid": ["a"]}).write_csv(tmp_path / d / "trips.csv")

    result = _filter_attributes(
        "-a", attrs_path, "-k", "sex", "-v", "f",
        "-t", tmp_path / "one" / "trips.csv",
        "-t", tmp_path / "two" / "trips.csv",
        "-o", tmp_path / "out",
    )  # fmt: skip

    assert result.exit_code != 0
