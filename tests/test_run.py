"""Missing source data fails early, with an error naming what is missing."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from foundata import cli, france, run


def test_load_source_missing_dir(tmp_path):
    with pytest.raises(run.SourceDataError, match="nhts: data directory"):
        run.load_source("nhts", tmp_path / "NHTS")


def test_load_source_empty_dir(tmp_path):
    with pytest.raises(run.SourceDataError, match="is empty"):
        run.load_source("nhts", tmp_path)


def test_load_source_missing_file_names_it(tmp_path):
    (tmp_path / "2022").mkdir()
    with pytest.raises(run.SourceDataError, match=r"nhts: .*hhv2pub\.csv"):
        run.load_source("nhts", tmp_path)


def test_runner_checks_every_source_before_loading(tmp_path, monkeypatch):
    loaded = []
    monkeypatch.setattr(run, "load_source", lambda *a: loaded.append(a))
    (tmp_path / "CHILE").mkdir()
    (tmp_path / "CHILE" / "data.csv").write_text("")
    source_dirs = {
        s: run.batch_source_dir(tmp_path, s)
        for s in ("nhts", "chile", "mexico")
    }
    with pytest.raises(run.SourceDataError) as e:
        run.runner(source_dirs, tmp_path / "out")
    assert "nhts" in str(e.value) and "mexico" in str(e.value)
    assert "chile" not in str(e.value)
    assert not loaded


def test_cli_reports_missing_data_without_traceback(tmp_path):
    result = CliRunner().invoke(
        cli.app, ["run", "nhts", str(tmp_path), "-o", str(tmp_path / "out")]
    )
    assert result.exit_code == 1
    assert not isinstance(result.exception, run.SourceDataError)


def _survey(root: Path, name: str, tables=True) -> Path:
    survey = root / name
    survey.mkdir()
    (survey / france.METADATA_PATH).write_text(json.dumps({}))
    if tables:
        for table in (
            france.HOUSEHOLDS_PATH,
            france.PERSONS_PATH,
            france.TRIPS_PATH,
            france.LEGS_PATH,
        ):
            (survey / table).write_text("")
    return survey


def test_france_no_surveys(tmp_path):
    (tmp_path / "not_a_survey").mkdir()
    with pytest.raises(FileNotFoundError, match="no survey folders"):
        france.survey_dirs(tmp_path, [])


def test_france_only_excluded_surveys(tmp_path):
    _survey(tmp_path, "EMP2019")
    with pytest.raises(FileNotFoundError, match="no survey folders"):
        france.survey_dirs(tmp_path, ["EMP2019"])


def test_france_survey_missing_table_fails_up_front(tmp_path):
    _survey(tmp_path, "a_2015")
    _survey(tmp_path, "b_2016", tables=False)
    with pytest.raises(FileNotFoundError, match=r"b_2016/households\.parquet"):
        france.survey_dirs(tmp_path, [])


def test_france_survey_dirs(tmp_path):
    a = _survey(tmp_path, "a_2015")
    _survey(tmp_path, "EMP2019", tables=False)
    assert france.survey_dirs(tmp_path, ["EMP2019"]) == [a]


def test_runner_writes_metadata(tmp_path, monkeypatch):
    repo = Path(__file__).parent.parent
    monkeypatch.chdir(repo)
    template = repo / "data_dir_template"
    source_dirs = {"chile": run.batch_source_dir(template, "chile")}
    run.runner(source_dirs, tmp_path, home_based=True, world=None)
    meta = json.loads((tmp_path / "metadata.json").read_text())
    assert meta["started"] <= meta["created"]
    assert meta["options"]["home_based"] is True
    assert meta["options"]["world"] is None
    chile = meta["sources"]["chile"]
    assert chile["data_dir"] == "data_dir_template/CHILE"
    assert chile["persons"] > 0 and chile["trips"] > 0
    assert chile["years"] and all(isinstance(y, int) for y in chile["years"])
    assert meta["command"]["argv"]
    assert str(Path.home()) not in json.dumps(meta)
    assert meta["code"]["commit"]


def test_join_home_scale():
    import polars as pl

    from foundata.run import join_home_scale

    attributes = pl.DataFrame(
        {
            "pid": [1, 2, 3],
            "hh_location": pl.Series([7, None, 5], dtype=pl.Int32),
            "hh_scale_m": pl.Series([None, None, None], dtype=pl.Float32),
        }
    )
    locations = pl.DataFrame(
        {
            "location_id": pl.Series([5, 7], dtype=pl.Int32),
            "scale_m": [50.0, 3700.0],
        }
    )
    out = join_home_scale(attributes, locations)
    assert out["pid"].to_list() == [1, 2, 3]
    assert out["hh_scale_m"].to_list() == [3700.0, None, 50.0]
    assert out["hh_scale_m"].dtype == pl.Float32


def test_write_binned_keeps_bins_in_the_bin_cache(tmp_path):
    import json

    import numpy as np
    import polars as pl

    from foundata import bins

    rng = np.random.default_rng(1)
    n = 900
    attributes = pl.DataFrame(
        {
            "hid": np.arange(n, dtype=np.int32),
            "pid": np.arange(n, dtype=np.int32),
            "source": ["nts", "ltds", "vista"] * (n // 3),
            "year": np.full(n, 2020, dtype=np.int32),
            "age": rng.integers(0, 90, n).astype(np.int32),
            "sex": ["male", "female", "unknown"] * (n // 3),
        }
    )
    cache = tmp_path / "bin_cache"

    def write(out, frame):
        out.mkdir()
        run.write_binned(
            frame,
            out,
            csv=False,
            world=None,
            grid_cache=tmp_path,
            grid_config=tmp_path,
            saved_bins=out / "bins.json",
            bin_cache=cache,
        )
        return json.loads((out / "bins.json").read_text())

    first = write(tmp_path / "a", attributes)
    (saved,) = cache.glob("*/bins.json")
    assert json.loads(saved.read_text()) == first
    assert json.loads((saved.parent / "key.json").read_text())["sources"] == [
        "ltds",
        "nts",
        "vista",
    ]
    assert first["categories"]["sex"]["values"][:2] == ["male", "female"]
    assert first["unbinned"]["year"]["data_range"] == [2020, 2020]
    # another output, same configuration, older ages: the cached bins
    older = attributes.with_columns(pl.col("age") + 20)
    second = write(tmp_path / "b", older)
    assert (
        second["variables"]["age"]["edges"]
        == first["variables"]["age"]["edges"]
    )
    assert second["version"] == bins.VERSION
