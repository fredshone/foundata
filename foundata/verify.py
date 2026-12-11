import polars as pl
from loguru import logger

from foundata import table_logger, utils


def null_pids(
    attributes: pl.DataFrame, trips: pl.DataFrame, on: str = "pid"
) -> bool:
    n_attr = attributes[on].null_count()
    n_trips = trips[on].null_count()
    if n_attr:
        table_logger.note(f"{n_attr} null PIDs in attributes", level="ERROR")
    if n_trips:
        table_logger.note(f"{n_trips} null PIDs in trips", level="ERROR")
    return n_attr == 0 and n_trips == 0


def columns(
    attributes: pl.DataFrame,
    trips: pl.DataFrame,
    template_attributes: dict | None = None,
    template_trips: dict | None = None,
) -> bool:
    """Verify that attributes and trips have the expected columns, types, and values."""
    if template_attributes is None:
        template_attributes = utils.get_template_attributes()
    if template_trips is None:
        template_trips = utils.get_template_trips()

    expected_attributes = template_attributes.keys()
    expected_trips = template_trips.keys()

    # check for missing columns
    actual_attributes = set(attributes.columns)
    actual_trips = set(trips.columns)

    missing_attributes = expected_attributes - actual_attributes
    missing_trips = expected_trips - actual_trips

    if missing_attributes:
        table_logger.note(
            f"Missing columns in attributes: {missing_attributes}",
            level="ERROR",
        )
    if missing_trips:
        table_logger.note(
            f"Missing columns in trips: {missing_trips}", level="ERROR"
        )

    # check for columns types
    attributes_good = check_col_cnfg(attributes, template_attributes)
    trips_good = check_col_cnfg(trips, template_trips)

    # check for extra columns
    extra_attributes = actual_attributes - expected_attributes
    extra_trips = actual_trips - expected_trips

    # extra columns are dropped by filter.columns, so are only of interest
    if extra_attributes:
        table_logger.note(
            f"Extra columns in attributes: {extra_attributes}", level="DEBUG"
        )
    if extra_trips:
        table_logger.note(
            f"Extra columns in trips: {extra_trips}", level="DEBUG"
        )

    return (
        not missing_attributes
        and not missing_trips
        and attributes_good
        and trips_good
    )


def check_dtype(expected_dtype: str, actual_dtype: pl.DataType) -> bool:
    if expected_dtype == "any":
        return True
    if expected_dtype == "numeric":
        return actual_dtype.is_numeric()
    if expected_dtype in ["integer", "int"]:
        return actual_dtype.is_integer()
    if expected_dtype == "float":
        return actual_dtype.is_float()
    polars_type = utils.DTYPE_MAP.get(expected_dtype)
    if polars_type is not None:
        return actual_dtype == polars_type
    raise ValueError(f"Unknown expected dtype: {expected_dtype}")


def castable(series: pl.Series, expected_dtype: str) -> bool:
    """Whether fix.fix_types can cast *series* to *expected_dtype* losslessly.

    fix_types casts with strict=False, so values that can't be converted
    silently become null; a strict cast fails on exactly those values.
    """
    polars_type = utils.DTYPE_MAP.get(expected_dtype)
    if polars_type is None:
        return False
    try:
        series.cast(polars_type, strict=True)
    except pl.exceptions.PolarsError:
        return False
    return True


def check_no_default(actual: pl.Series) -> bool:
    if actual.dtype.is_numeric():
        return actual.null_count() == 0
    elif actual.dtype == pl.String:
        return "unknown" not in set(actual.unique())
    else:
        raise ValueError(
            f"Unsupported dtype for col: {actual.name}, default value check: {actual.dtype}"
        )


def check_min(expected_min: float, actual_series: pl.Series) -> bool:
    if actual_series.dtype.is_numeric():
        return actual_series.fill_null(expected_min).min() >= expected_min
    else:
        raise ValueError(
            f"Expected numeric series '{actual_series.name}', got {actual_series.dtype}"
        )


def check_max(expected_max: float, actual_series: pl.Series) -> bool:
    if actual_series.dtype.is_numeric():
        return actual_series.fill_null(expected_max).max() <= expected_max
    else:
        raise ValueError(
            f"Expected numeric series '{actual_series.name}', got {actual_series.dtype}"
        )


def check_set(expected_set: set, actual_series: pl.Series) -> bool:
    actual_set = set(actual_series.unique())
    missing = expected_set - actual_set
    extra = actual_set - expected_set
    if missing:
        table_logger.note(
            f"Missing values in '{actual_series.name}': {missing}",
            level="DEBUG",
        )
    if extra:
        table_logger.note(
            f"Unexpected values in '{actual_series.name}': {extra}",
            level="INFO",
        )
        return False
    return True


def activity_consistency(trips: pl.DataFrame) -> bool:
    inconsistent = (
        trips.sort("pid", "seq")
        .with_columns(next_oact=pl.col("oact").shift(-1).over("pid"))
        .filter(pl.col("next_oact").is_not_null())
        .filter(pl.col("dact") != "unknown")
        .filter(pl.col("next_oact") != "unknown")
        .filter(pl.col("dact") != pl.col("next_oact"))
        .select("pid")
        .unique()
    )
    n = len(inconsistent)
    total = trips.select("pid").n_unique()
    if n:
        logger.warning(
            f"{n}/{total} persons have activity chain inconsistencies ({100 * n / total:.1f}%)"
        )
        return False
    return True


def location_consistency(trips: pl.DataFrame) -> bool:
    inconsistent = (
        trips.sort("pid", "seq")
        .with_columns(next_ozone=pl.col("ozone").shift(-1).over("pid"))
        .filter(pl.col("next_ozone").is_not_null())
        .filter(pl.col("dzone") != "unknown")
        .filter(pl.col("next_ozone") != "unknown")
        .filter(pl.col("dzone") != pl.col("next_ozone"))
        .select("pid")
        .unique()
    )
    n = len(inconsistent)
    total = trips.select("pid").n_unique()
    if n:
        logger.warning(
            f"{n}/{total} persons have location chain inconsistencies ({100 * n / total:.1f}%)"
        )
        return False
    return True


def trips_pids_subset_of_attributes(
    attributes: pl.DataFrame, trips: pl.DataFrame
) -> bool:
    """Check that every pid in trips exists in attributes.

    It is valid for attributes to contain pids not in trips (persons without
    trips), but the reverse is not valid.
    """
    attr_pids = set(attributes["pid"].to_list())
    trip_pids = set(trips["pid"].to_list())
    orphans = trip_pids - attr_pids
    if orphans:
        logger.error(
            f"{len(orphans)} pid(s) found in trips but not in attributes "
            f"({100 * len(orphans) / len(trip_pids):.1f}% of trip pids)"
        )
        return False
    return True


def activities_pids_match_attributes(
    attributes: pl.DataFrame, activities: pl.DataFrame
) -> bool:
    """Check that activities pids exactly match attributes pids (perfect consistency)."""
    attr_pids = set(attributes["pid"].to_list())
    act_pids = set(activities["pid"].to_list())
    in_attrs_not_acts = attr_pids - act_pids
    in_acts_not_attrs = act_pids - attr_pids
    ok = True
    if in_attrs_not_acts:
        logger.error(
            f"{len(in_attrs_not_acts)} pid(s) in attributes but not in activities "
            f"({100 * len(in_attrs_not_acts) / len(attr_pids):.1f}% of attribute pids)"
        )
        ok = False
    if in_acts_not_attrs:
        logger.error(
            f"{len(in_acts_not_attrs)} pid(s) in activities but not in attributes "
            f"({100 * len(in_acts_not_attrs) / len(act_pids):.1f}% of activity pids)"
        )
        ok = False
    return ok


def check_col_cnfg(actual: pl.DataFrame, template: dict) -> bool:
    """Check columns against the template; only ERROR-level problems fail.

    Default values and min/max violations are noted as warnings but don't
    fail the check.
    """
    actual_cols = set(actual.columns)
    template_cols = set(template.keys())

    fails = 0
    for col in actual_cols & template_cols:
        cnfg = template[col]

        expected_dtype = cnfg["dtype"]
        actual_dtype = actual[col].dtype
        good_dtype = check_dtype(expected_dtype, actual_dtype)
        if not good_dtype and castable(actual[col], expected_dtype):
            # fixed automatically by fix.fix_types
            table_logger.note(
                f"Column '{col}' has dtype {actual_dtype}, will be cast to {expected_dtype}",
                level="DEBUG",
            )
        elif not good_dtype:
            table_logger.note(
                f"Column '{col}' has dtype {actual_dtype} but expected {expected_dtype}, "
                "and some values can't be cast (they would become null)",
                level="ERROR",
            )
            fails += 1

        if "default" not in cnfg or not cnfg["default"]:
            good_default = check_no_default(actual[col])
            if not good_default:
                table_logger.note(
                    f"Column '{col}' appears to be using default values but expected none.",
                    level="ERROR",
                )

        if "min" in cnfg:
            expected_min = cnfg["min"]
            good_min = check_min(expected_min, actual[col])
            if not good_min:
                table_logger.note(
                    f"Column '{col}' has min {actual[col].min()} but expected at least {expected_min}",
                    level="ERROR",
                )

        if "max" in cnfg:
            expected_max = cnfg["max"]
            good_max = check_max(expected_max, actual[col])
            if not good_max:
                table_logger.note(
                    f"Column '{col}' has max {actual[col].max()} but expected at most {expected_max}",
                    level="ERROR",
                )

        if "set" in cnfg:
            expected_set = set(cnfg["set"])
            good_set = check_set(expected_set, actual[col].drop_nulls())
            if not good_set:
                table_logger.note(
                    f"Column '{col}' has values outside its expected set",
                    level="ERROR",
                )
                fails += 1

    return fails == 0


def date_consistency(attributes: pl.DataFrame) -> bool:
    """Whether ``month`` and ``day`` agree with ``date`` where all are
    known; notes the share of dated rows that disagree."""
    if "date" not in attributes.columns:
        return True
    dated = attributes.filter(pl.col("date").is_not_null())
    if not dated.height:
        return True
    month = pl.col("month").is_not_null() & (
        pl.col("month") != pl.col("date").dt.month()
    )
    day = (
        pl.col("day").is_not_null()
        & (pl.col("day") != "unknown")
        & (pl.col("day") != utils.weekday_name(pl.col("date")))
    )
    bad = dated.select(month=month.sum(), day=day.sum()).row(0, named=True)
    for col, n in bad.items():
        if n:
            table_logger.note(
                f"{n} of {dated.height} dated rows ({n / dated.height:.1%}) "
                f"have a {col} that disagrees with date; {col} is taken "
                "from date",
                level="WARNING",
            )
    return not any(bad.values())
