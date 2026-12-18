import json

import numpy as np
import polars as pl
import pytest

from foundata import bins


def _frame(n_per_source=300, seed=0):
    """Two countries, three sources; x varies within sources, g between."""
    rng = np.random.default_rng(seed)
    parts = []
    for i, (source, country) in enumerate(
        [("a", "gbr"), ("b", "gbr"), ("c", "usa")]
    ):
        parts.append(
            pl.DataFrame(
                {
                    "source": source,
                    "country": country,
                    "hid": np.arange(n_per_source, dtype=np.int32),
                    "x": rng.normal(0, 1, n_per_source),
                    "g": np.full(n_per_source, float(i))
                    + rng.normal(0, 0.01, n_per_source),
                }
            )
        )
    return pl.concat(parts)


def test_within_source_share():
    df = _frame()
    assert bins.within_source_share(df, "x") > 0.9
    # fully separated sources: within-source rank spread is 1/k of the
    # total, so W = 1/k**2 (1/9 here), below the 3-bin threshold
    assert bins.within_source_share(df, "g") == pytest.approx(1 / 9, abs=0.01)


@pytest.mark.parametrize(
    "w, n", [(None, 3), (0.1, 3), (0.2, 5), (0.5, 5), (0.51, 10)]
)
def test_start_count(w, n):
    assert bins.start_count(w) == n


def test_edges_equal_frequency_every_bin_filled():
    values = np.arange(100, dtype=float)
    e, zero = bins.edges(values, 5)
    assert not zero
    assert len(e) == 4
    idx = np.searchsorted(e, values, side="left")
    assert np.bincount(idx).min() > 0


def test_edges_zero_bin():
    values = np.array([0.0] * 50 + list(range(1, 51)))
    e, zero = bins.edges(values, 5)
    assert zero
    assert e[0] == 0.0
    assert len(e) == 4  # a 0 bin and 4 bins of positive values


def test_edges_drop_edge_at_maximum():
    values = np.array([1.0, 2.0] + [3.0] * 98)
    e, _ = bins.edges(values, 5)
    assert all(x < 3.0 for x in e)


def test_labels_reach_world_range():
    assert bins.labels([10.0, 20.0], -5.0, 99.5, False) == [
        "-5-10",
        "10-20",
        "20-99.5",
    ]
    assert bins.labels([0.0, 3.0], 0.0, 9.0, True) == ["0", "0-3", "3-9"]


def test_labels_unique_when_rounding_would_clash():
    out = bins.labels([1234567.1, 1234567.2], 0.0, 2e6, False)
    assert len(set(out)) == 3


def test_fit_counts_from_w_and_override():
    df = _frame()
    specs = bins.fit(df, ["x", "g"], overrides={"x": 4})
    assert len(specs["x"]["labels"]) == 4
    assert specs["x"]["override"] == 4
    # g varies between sources only: 3 bins
    assert specs["g"]["n_bins"] == 3
    assert specs["g"]["w"] < 0.2


def test_fit_steps_down_for_single_country_bins():
    # x is ordered by country, so high-count bins hold one country each
    df = _frame().with_columns(
        x=pl.when(pl.col("country") == "usa")
        .then(pl.col("x").abs() + 10)
        .otherwise(pl.col("x").abs())
    )
    spec = bins.fit(df, ["x"])["x"]
    assert spec["steps"]
    assert spec["n_bins"] < 10


def test_fit_skips_constant_and_missing():
    df = pl.DataFrame({"source": ["a", "b"], "c": [1.0, 1.0]})
    assert bins.fit(df, ["c", "nope"]) == {}


def test_apply_open_ends_and_nulls():
    df = pl.DataFrame({"x": [-100.0, 1.0, 5.0, 100.0, None]})
    spec = {"edges": [2.0, 6.0], "labels": ["lo", "mid", "hi"]}
    out = bins.apply(df, {"x": spec})
    assert out["x"].to_list() == ["lo", "lo", "mid", "hi", None]


def test_world_range_and_wide_end():
    df = _frame()
    # half the world's weight is far above the diaries
    world_values = np.concatenate([np.linspace(-3, 3, 100), np.full(150, 50)])
    world = {"x": (world_values, np.ones(250), {"weight": "population_count"})}
    specs = bins.fit(df, ["x"], world=world)
    spec = specs["x"]
    assert spec["world"]["range"] == [-3.0, 50.0]
    assert spec["labels"][-1].endswith("-50")
    table, specs = bins.coverage(df, specs, world)
    top = table.filter(pl.col("bin") == pl.col("bin").max())
    assert top["world_share"][0] > 0.5
    assert "wide_end" in top["flags"][0]
    assert specs["x"]["bins"][-1]["upper"] == "inf"
    assert specs["x"]["bins"][0]["lower"] == "-inf"


def test_coverage_counts_and_thin():
    df = _frame(n_per_source=50)
    specs = bins.fit(df, ["x"], overrides={"x": 3})
    table, _ = bins.coverage(df, specs)
    assert table["rows"].sum() == df.height
    assert table["world_share"].null_count() == table.height
    # 50 rows a bin is below 100 households
    assert table["flags"].str.contains("thin").all()


def test_reuse_saved_bins_warns_when_they_change(tmp_path):
    from loguru import logger

    messages = []
    sink = logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        df = _frame()
        _, specs, _ = bins.bin_attributes(df, ["x"], overrides={"x": 5})
        path = tmp_path / "bins.json"
        bins.save(path, specs)

        # same data: reused, no warning
        _, again, _ = bins.bin_attributes(
            df, ["x"], overrides={"x": 5}, saved=path
        )
        assert again["x"]["edges"] == specs["x"]["edges"]
        assert not [m for m in messages if "differently" in m]

        # a new source shifts the quantiles: saved bins kept, with a warning
        new = pl.concat(
            [
                df,
                df.filter(pl.col("source") == "c").with_columns(
                    source=pl.lit("d"), x=pl.col("x") + 5
                ),
            ]
        )
        out, used, _ = bins.bin_attributes(
            new, ["x"], overrides={"x": 5}, saved=path
        )
        assert used["x"]["edges"] == specs["x"]["edges"]
        assert set(out["x"].drop_nulls()) <= set(specs["x"]["labels"])
        assert [m for m in messages if "differently" in m]

        # rebin replaces them
        _, rebinned, _ = bins.bin_attributes(
            new, ["x"], overrides={"x": 5}, saved=path, rebin=True
        )
        assert rebinned["x"]["edges"] != specs["x"]["edges"]
    finally:
        logger.remove(sink)


def test_save_load_round_trip(tmp_path):
    df = _frame()
    _, specs, _ = bins.bin_attributes(df, ["x"])
    path = tmp_path / "bins.json"
    bins.save(path, specs)
    raw = json.loads(path.read_text())
    assert raw["version"] == bins.VERSION
    assert raw["settings"]["wide_end_share"] == 0.5
    assert bins.load(path)["x"]["edges"] == specs["x"]["edges"]


def test_load_rejects_other_version(tmp_path):
    path = tmp_path / "bins.json"
    path.write_text(json.dumps({"version": 99, "variables": {}}))
    with pytest.raises(ValueError, match="version"):
        bins.load(path)


def test_outside_range():
    spec = {"data_range": [0.0, 10.0]}
    df = pl.DataFrame({"x": [-1.0, 5.0, 11.0, 12.0]})
    assert bins.outside_range(df, {"x": spec}) == {"x": (0.25, 0.5)}


def test_feasible_range_extends_the_end_bins():
    # weather has no world sample: its end bins reach the schema's range
    rng = np.random.default_rng(0)
    df = pl.DataFrame(
        {
            "dctx_apparent_c": rng.uniform(0, 25, 600),
            "source": ["a", "b", "c"] * 200,
            "hid": range(600),
        }
    )
    _, specs, _ = bins.bin_attributes(df, ["dctx_apparent_c"])
    s = specs["dctx_apparent_c"]
    assert s["units"] == "C"
    assert s["range"] == [-70.0, 60.0]
    assert s["labels"][0].startswith("-70-")
    assert s["labels"][-1].endswith("-60")
    first, last = s["bins"][0], s["bins"][-1]
    assert first["lower"] == "-inf" and first["range"][0] == -70.0
    assert last["upper"] == "inf" and last["range"][1] == 60.0
    # inner bins: their own edges
    assert s["bins"][1]["range"] == [s["edges"][0], s["edges"][1]]


def test_version_1_bins_still_load_and_get_ranges(tmp_path):
    df = _frame()
    _, specs, _ = bins.bin_attributes(df, ["x"])
    old = {
        "x": {
            k: v for k, v in specs["x"].items() if k not in ("units", "range")
        }
    }
    path = tmp_path / "bins.json"
    path.write_text(json.dumps({"version": 1, "variables": old}))
    _, used, _ = bins.bin_attributes(df, ["x"], saved=path)
    assert used["x"]["range"] == specs["x"]["range"]
    assert used["x"]["bins"][0]["range"][0] == specs["x"]["range"][0]


def test_categories_and_unbinned():
    df = pl.DataFrame(
        {
            "sex": ["male", "other_value", None],
            "dctx_snow": [True, False, None],
            "year": [2019, 2021, 2020],
            "hid": [1, 2, 3],
        }
    )
    cats = bins.categories(df, skip=("hid",))
    assert cats["sex"]["values"][:4] == ["male", "female", "other", "unknown"]
    assert cats["sex"]["values"][-1] == "other_value"
    assert cats["dctx_snow"]["values"] == [False, True]
    assert "year" not in cats
    un = bins.unbinned_columns(df, ["year", "sex"])
    assert un == {
        "year": {
            "units": None,
            "data_range": [2019, 2021],
            "feasible": [None, None],
        }
    }


def test_cache_path_by_configuration(tmp_path):
    a = bins.cache_key(["nts", "ltds"], ["age"], {"age": 10})
    b = bins.cache_key(["ltds", "nts"], ["age"], {"age": 10})
    c = bins.cache_key(["ltds", "nts"], ["age"], {"age": 5})
    assert bins.cache_path(tmp_path, a) == bins.cache_path(tmp_path, b)
    assert bins.cache_path(tmp_path, a) != bins.cache_path(tmp_path, c)
    assert bins.cache_path(tmp_path, a).parent.name.startswith("ltds+nts_")
    many = bins.cache_key(list("abcde"), ["age"], {})
    assert bins.cache_path(tmp_path, many).parent.name.startswith("5_sources_")
