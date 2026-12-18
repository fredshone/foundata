import json

import pytest

from foundata import utils
from foundata.ctx import country, day, era5, grid, overture, schema
from foundata.gridjoin import worldtensor


def context_columns():
    return [
        *day.value_columns(),
        *era5.value_columns(),
        *country.value_columns(),
        *grid.value_columns(),
        *[grid.LPREFIX + c for c in overture.GRID_SPECS],
        *worldtensor.value_columns(),
    ]


def test_template_has_a_valid_schema_for_every_column():
    assert schema.problems() == []
    cols = schema.columns()
    assert set(cols) == set(utils.get_template_attributes())


def test_every_context_column_is_in_the_schema_and_not_survey():
    cols = schema.columns()
    for c in context_columns():
        assert c in cols, c
        assert not cols[c]["context"]["survey"], c
        assert cols[c]["inference"] in ("lookup", "compute", "input_or_default")


@pytest.mark.parametrize(
    "col, kinds, inference",
    [
        ("age", {"survey"}, "input"),
        ("hh_income", {"survey"}, "input"),
        ("dctx_apparent_c", {"location", "date"}, "input_or_default"),
        ("lctx_pop_density", {"location", "year"}, "lookup"),
        ("wt_t2m_mean", {"location", "year"}, "lookup"),
        ("lctx_koppen", {"location"}, "lookup"),
        ("dctx_public_holiday", {"location", "date"}, "compute"),
        ("month", {"month"}, "query"),
    ],
)
def test_context_types(col, kinds, inference):
    e = schema.columns()[col]
    assert {k for k, on in e["context"].items() if on} == kinds
    assert e["inference"] == inference


def test_units_match_the_grid():
    cols = schema.columns()
    for var, u in grid.UNITS.items():
        assert cols[grid.LPREFIX + var]["units"] == u, var
    for var, (_, u) in overture.GRID_SPECS.items():
        assert cols[grid.LPREFIX + var]["units"] == u, var


def test_problems_found():
    bad = {
        "a": {"dtype": "int", "context": ["weather"], "inference": "lookup"},
        "b": {"dtype": "int", "context": ["location"], "inference": "guess"},
        "c": {"dtype": "int", "context": ["location"], "inference": "input"},
    }
    assert len(schema.problems(bad)) == 3
    with pytest.raises(ValueError):
        schema.columns(bad)


def test_write(tmp_path):
    files = schema.write(tmp_path)
    data = json.loads((tmp_path / "schema.json").read_text())
    assert data["context_types"] == list(schema.CONTEXT_TYPES)
    assert data["columns"]["dctx_precip_mm"]["min"] == 0
    md = (tmp_path / "SCHEMA.md").read_text()
    assert "| `dctx_apparent_c` |  | yes |  |  | yes | C | -70 to 60 |" in md
    assert files == ["schema.json", "SCHEMA.md"]


def test_docs_are_up_to_date():
    assert schema.DOC.read_text() == schema.markdown(), (
        "run foundata ctx schema"
    )
