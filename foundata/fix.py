from typing import Optional

import polars as pl

from foundata import table_logger, utils

# trip-end locations, which only some sources have
FILLED_AFTER_COMBINING = {"ocode", "dcode", "hh_scale_m"}
# WorldTensor values and conditionals, joined from the combined locations
FILLED_AFTER_COMBINING_PREFIXES = ("wt_", "lctx_", "dctx_")


def day_wrap(trips: pl.DataFrame) -> pl.DataFrame:
    """
    Look for trips with negative duration or time inconsistencies (overlapping trips).
    If found, add 1440 minutes to the tst and tet of the trip and all subsequent trips of the same pid.

    Each pid is shifted by at most one day (a single 1440-minute correction) per
    pass, covering a genuine midnight crossing. Trips still inconsistent after
    that are left as-is rather than cascading further shifts, since repeated
    inconsistencies signal corrupt data — downstream filters (e.g.
    `filter.time_consistent`, `filter.feasible_trips`) are responsible for
    catching and dropping those.
    """
    # first consider case where trip end has moved past midnight.
    # This is identified by tet < tst.
    trips = (
        trips.with_columns(
            flag=pl.when(pl.col("tet") < pl.col("tst")).then(1).otherwise(0)
        )
        .with_columns(
            flag=pl.col("flag").cum_sum().over("pid").clip(upper_bound=1)
        )
        .with_columns(
            tst=pl.col("tst")
            + pl.col("flag").shift(1, fill_value=0).over("pid") * 1440,
            tet=pl.col("tet") + (pl.col("flag") * 1440),
        )
    ).drop("flag")

    # also check for case where tst has moved past midnight.
    trips = (
        trips.with_columns(
            flag=pl.when(pl.col("tst") < pl.col("tet").shift(1).over("pid"))
            .then(1)
            .otherwise(0)
        )
        .with_columns(
            flag=pl.col("flag").cum_sum().over("pid").clip(upper_bound=1)
        )
        .with_columns(
            tst=pl.col("tst") + (pl.col("flag") * 1440),
            tet=pl.col("tet") + (pl.col("flag") * 1440),
        )
    ).drop("flag")

    return trips


def enumerate_trips(trips: pl.DataFrame) -> pl.DataFrame:
    """Order each plan's trips by start time and number them 0, 1, 2, ...

    Loaders may number from 1, and filters that drop single trips (e.g.
    utils.combine_consecutive_acts) leave gaps; activity seq is derived from
    trip seq, so both need it to be a 0-indexed position. Ties on start time
    keep the source's seq order. Expects day-wrapped, non-null times.
    """
    order = ["pid", "tst", "tet"] + (["seq"] if "seq" in trips.columns else [])
    return trips.sort(order, maintain_order=True).with_columns(
        seq=pl.int_range(pl.len(), dtype=pl.Int8).over("pid")
    )


def _cast_df(df: pl.DataFrame, template: dict) -> pl.DataFrame:
    for col, cnfg in template.items():
        if col not in df.columns:
            continue
        polars_type = utils.DTYPE_MAP.get(cnfg["dtype"])
        if polars_type is None:
            continue
        df = df.with_columns(pl.col(col).cast(polars_type, strict=False))
    return df


def fix_types(
    attributes: pl.DataFrame,
    trips: pl.DataFrame,
    template_attributes: Optional[dict] = None,
    template_trips: Optional[dict] = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Cast attributes and trips columns to the exact Polars dtypes defined in the template."""
    if template_attributes is None:
        template_attributes = utils.get_template_attributes()
    if template_trips is None:
        template_trips = utils.get_template_trips()

    attributes = _cast_df(attributes, template_attributes)
    trips = _cast_df(trips, template_trips)
    return attributes, trips


def missing_columns(
    attributes: pl.DataFrame,
    trips: pl.DataFrame,
    template_attributes: Optional[dict] = None,
    template_trips: Optional[dict] = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Add null columns for optional (default=True) template fields absent from data."""
    if template_attributes is None:
        template_attributes = utils.get_template_attributes()
    if template_trips is None:
        template_trips = utils.get_template_trips()

    added = {"attributes": [], "trips": []}
    for col, cnfg in template_attributes.items():
        if cnfg.get("default") and col not in attributes.columns:
            added["attributes"].append(col)
            polars_type = utils.DTYPE_MAP.get(cnfg["dtype"])
            attributes = attributes.with_columns(
                pl.lit(None).cast(polars_type).alias(col)
            )

    for col, cnfg in template_trips.items():
        if cnfg.get("default") and col not in trips.columns:
            added["trips"].append(col)
            polars_type = utils.DTYPE_MAP.get(cnfg["dtype"])
            trips = trips.with_columns(
                pl.lit(None).cast(polars_type).alias(col)
            )

    for table, cols in added.items():
        # filled in after all sources are combined (run.runner)
        cols = [
            c
            for c in cols
            if c not in FILLED_AFTER_COMBINING
            and not c.startswith(FILLED_AFTER_COMBINING_PREFIXES)
        ]
        if cols:
            table_logger.note(
                f"Optional {table} columns missing — added as null: {', '.join(cols)}",
                level="WARNING",
            )
    return attributes, trips


def unknown_to_null(df: pl.DataFrame) -> pl.DataFrame:
    """Convert 'unknown' values in string columns to null."""
    for col in df.columns:
        if df.schema[col] == pl.String:
            df = df.with_columns(
                pl.when(pl.col(col) == "unknown")
                .then(None)
                .otherwise(pl.col(col))
                .alias(col)
            )
    return df
