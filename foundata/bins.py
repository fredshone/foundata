"""Bins for ``binned_attributes``: every bin holds diaries, and the end
bins reach to the edges of the world.

**Edges.** A numeric variable's inner edges are equal-frequency
quantiles of the joined rows, unweighted, so every bin has data. The
lowest and highest bins are open (they take any value below or above),
so a place outside the diaries' range falls in the nearest bin that has
data. Where a variable has a world sample (a ``wt_`` column, from
``gridjoin.worldtensor.world_sample``), the end bins' labels show the
world's range, and each bin gets its share of the world.

**Zeros.** A non-negative variable where at least ``1/n`` of rows are
exactly 0 gets a bin of its own for 0, and quantile edges over the
positive values.

**Number of bins.** From W, the share of the variable's variation (of
its rank) that lies within sources: 3 bins below 0.2, 5 to 0.5, 10
above. Then one step down (10, 5, 3) while more than one bin is
``single_country``, or more than a fifth of bins are ``thin``. An
override fixes the count.

**Feasible range.** The end bins also reach to the feasible range of
any input (``min`` and ``max`` in ``configs/core/template.yaml``, the
context schema), so values from a new location (a colder day, say) have
a bin and a stated range: a variable without a world sample, such as the
weather, gets its first and last bins extended that way.

**bins.json** (version 2). Per variable: its ``units``, ``edges`` and
``labels``, ``range`` (the real values its bins span) and per bin
``lower`` and ``upper`` (open at the ends: which values fall in it) and
``range`` (the real values it stands for, with the end bins reaching to
the variable's range). ``unbinned`` gives the numeric columns left as
they are, with units and range, and ``categories`` the values of each
categorical column.

**Reuse.** A run given an existing ``bins.json`` reuses its bins and
warns for each variable whose fresh bins differ (for example after
adding a source); ``rebin`` replaces them. The bin cache (``cache_dir``)
keeps a copy per run configuration (sources, binned columns and bin
settings), so a new output folder with the same configuration reuses
it.

**Coverage.** ``coverage`` counts rows, households, sources and
countries per bin, and flags ``thin``, ``single_country`` and
``wide_end`` (an end bin holding more than half the world) bins with a
warning. It reports only: it does not change the bins.
"""

import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger

from foundata import utils

VERSION = 2
READS = (1, 2)  # versions load accepts
DEFAULT_CACHE = Path.home() / "Data" / "foundata" / "cache" / "bins"
METADATA_KEY = b"bins"
COUNTS = (3, 5, 10)
W_THRESHOLDS = (0.2, 0.5)
THIN_HOUSEHOLDS = 100
THIN_ROW_SHARE = 0.005
MAX_THIN_SHARE = 0.2
WIDE_END_SHARE = 0.5

# a variable's world sample: values, weights and what was used
World = tuple[np.ndarray, np.ndarray, dict]


def settings() -> dict:
    return {
        "counts": list(COUNTS),
        "w_thresholds": list(W_THRESHOLDS),
        "thin_households": THIN_HOUSEHOLDS,
        "thin_row_share": THIN_ROW_SHARE,
        "max_thin_share": MAX_THIN_SHARE,
        "wide_end_share": WIDE_END_SHARE,
    }


# ---------------------------------------------------------------------------
# fitting
# ---------------------------------------------------------------------------


def within_source_share(df: pl.DataFrame, col: str, by: str = "source"):
    """W: the share of *col*'s variance, on its rank (0-1), that lies
    within groups of *by* (1 - ICC). None if *col* has no variation."""
    d = df.select(col, by).drop_nulls()
    if d.height < 2:
        return None
    d = d.with_columns(r=pl.col(col).rank("average") / d.height)
    total = d["r"].var(ddof=0)
    if not total:
        return None
    within = (
        d.group_by(by)
        .agg(((pl.col("r") - pl.col("r").mean()) ** 2).sum().alias("ss"))["ss"]
        .sum()
        / d.height
    )
    return float(within / total)


def start_count(w: float | None) -> int:
    if w is None or w < W_THRESHOLDS[0]:
        return COUNTS[0]
    if w <= W_THRESHOLDS[1]:
        return COUNTS[1]
    return COUNTS[2]


def edges(values: np.ndarray, n: int) -> tuple[list[float], bool]:
    """Inner edges cutting *values* (non-null) into up to *n* bins of
    about equal size, each holding data, and whether the first is a bin
    for exactly 0. Bins are ``(-inf, e0], (e0, e1], ..., (ek, inf)``."""
    zero_bin = bool(
        values.size
        and values.min() >= 0
        and (values == 0).mean() >= 1 / n
        and (values > 0).any()
    )
    if zero_bin:
        inner = _quantiles(values[values > 0], n - 1)
        out = sorted({0.0, *inner})
    else:
        out = _quantiles(values, n)
    # an edge at the maximum leaves the bin above it empty
    top = float(values.max()) if values.size else 0.0
    return [e for e in out if e < top], zero_bin


def _quantiles(values: np.ndarray, n: int) -> list[float]:
    if n < 2 or not values.size:
        return []
    qs = np.quantile(values, [i / n for i in range(1, n)], method="nearest")
    return sorted({float(q) for q in qs})


def labels(
    edges: list[float], lo: float, hi: float, zero_bin: bool
) -> list[str]:
    """``lo-hi`` labels, the end bins reaching *lo* and *hi*."""
    bounds = [lo, *edges, hi]
    for digits in (6, 10, 17):  # more digits only if labels would clash
        out = [
            f"{_fmt(a, digits)}-{_fmt(b, digits)}"
            for a, b in zip(bounds, bounds[1:])
        ]
        if zero_bin:
            out[0] = "0"
        if len(set(out)) == len(out):
            break
    return out


def _fmt(v: float, digits: int = 6) -> str:
    return str(int(v)) if v == int(v) else f"{v:.{digits}g}"


def fit(
    df: pl.DataFrame,
    cols: list[str],
    overrides: dict[str, int] | None = None,
    world: dict[str, World] | None = None,
) -> dict[str, dict]:
    """Fresh bins for each of *cols* from *df*: their count (from W, the
    steps down, or *overrides*), edges and labels. Columns with fewer
    than two distinct values are left out."""
    overrides = overrides or {}
    world = world or {}
    specs = {}
    for col in cols:
        if col not in df.columns:
            logger.warning(f"bins: {col} not in the data, skipping")
            continue
        values = df[col].drop_nulls().cast(pl.Float64).to_numpy()
        if np.unique(values).size < 2:
            continue
        w = within_source_share(df, col) if "source" in df.columns else None
        override = overrides.get(col)
        n = override or start_count(w)
        steps = []
        while True:
            spec = _spec(col, values, n, world.get(col))
            stats = _bin_stats(df, col, spec)
            if override or n == COUNTS[0]:
                break
            lower = COUNTS[max(COUNTS.index(n) - 1, 0)]
            single = int(stats["single_country"].sum())
            thin = int(stats["thin"].sum())
            if single > 1:
                steps.append(f"{n}->{lower}: {single} single-country bins")
            elif thin > MAX_THIN_SHARE * stats.height:
                steps.append(f"{n}->{lower}: {thin} thin bins")
            else:
                break
            n = lower
        spec.update(
            w=None if w is None else round(w, 4),
            steps=steps,
            override=override,
        )
        specs[col] = spec
    return specs


def feasible(col: str) -> tuple[float | None, float | None]:
    """The lowest and highest value *col* can take, from the context
    schema (None: open)."""
    e = utils.get_template_attributes().get(col) or {}
    return e.get("min"), e.get("max")


def units(col: str) -> str | None:
    return (utils.get_template_attributes().get(col) or {}).get("units")


def _spec(col: str, values: np.ndarray, n: int, world: World | None) -> dict:
    e, zero_bin = edges(values, n)
    lo, hi = float(values.min()), float(values.max())
    fmin, fmax = feasible(col)
    world_meta = None
    if world is not None and world[0].size:
        wv = world[0]
        world_meta = {
            **world[2],
            "range": [float(wv.min()), float(wv.max())],
        }
        lo, hi = min(lo, float(wv.min())), max(hi, float(wv.max()))
    if fmin is not None:
        lo = min(lo, float(fmin))
    if fmax is not None:
        hi = max(hi, float(fmax))
    return {
        "variable": col,
        "units": units(col),
        "n_bins": n,
        "zero_bin": zero_bin,
        "edges": e,
        "labels": labels(e, lo, hi, zero_bin),
        "range": [lo, hi],
        "data_range": [float(values.min()), float(values.max())],
        "world": world_meta,
        "feasible": [fmin, fmax],
    }


# ---------------------------------------------------------------------------
# applying and reusing
# ---------------------------------------------------------------------------


def apply(df: pl.DataFrame, specs: dict[str, dict]) -> pl.DataFrame:
    """*df* with each binned column replaced by its bin labels (nulls stay
    null)."""
    exprs = [
        pl.col(col)
        .cut(spec["edges"], labels=spec["labels"], left_closed=False)
        .cast(pl.String)
        for col, spec in specs.items()
        if col in df.columns
    ]
    return df.with_columns(exprs) if exprs else df


def reconcile(
    fresh: dict[str, dict], saved: dict[str, dict]
) -> dict[str, dict]:
    """The bins to use: *saved*'s where it has the variable, warning
    where *fresh* (the current data's) differ; *fresh*'s for the rest."""
    used = {}
    for col, spec in fresh.items():
        old = saved.get(col)
        if old is None:
            logger.warning(
                f"bins: {col} is not in the saved bins, using its fresh "
                f"bins ({len(spec['labels'])} bins)"
            )
            used[col] = spec
            continue
        # saved by version 1: no units or range
        old = {
            **old,
            **{k: spec[k] for k in ("units", "range") if k not in old},
        }
        if not same_bins(old, spec):
            logger.warning(
                f"bins: {col} would bin differently with the current data "
                f"(saved {len(old['labels'])} bins, edges "
                f"{_fmt_edges(old['edges'])}; fresh {len(spec['labels'])} "
                f"bins, edges {_fmt_edges(spec['edges'])}). Using the saved "
                "bins: rebin to replace them"
            )
        used[col] = old
    return used


def same_bins(a: dict, b: dict) -> bool:
    return (
        a["zero_bin"] == b["zero_bin"]
        and len(a["edges"]) == len(b["edges"])
        and np.allclose(a["edges"], b["edges"], rtol=1e-6, atol=0)
    )


def _fmt_edges(e: list[float]) -> str:
    return "[" + ", ".join(_fmt(x) for x in e) + "]"


def save(
    path: Path,
    specs: dict[str, dict],
    categories: dict | None = None,
    unbinned: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(to_json(specs, categories, unbinned), indent=2, default=str)
    )


def to_json(
    specs: dict[str, dict],
    categories: dict | None = None,
    unbinned: dict | None = None,
) -> dict:
    return {
        "version": VERSION,
        "settings": settings(),
        "variables": specs,
        "unbinned": unbinned or {},
        "categories": categories or {},
    }


def load(path: Path) -> dict[str, dict]:
    raw = json.loads(Path(path).read_text())
    if raw.get("version") not in READS:
        raise ValueError(
            f"{path}: bins version {raw.get('version')}, expected one of "
            f"{READS}"
        )
    return raw["variables"]


def categories(df: pl.DataFrame, skip: tuple[str, ...] = ()) -> dict:
    """Per categorical (string or boolean) column of *df*: its values,
    those the context schema allows (``set``) and any others seen."""
    template = utils.get_template_attributes()
    out = {}
    for col in df.columns:
        if col in skip:
            continue
        dtype = df[col].dtype
        if dtype == pl.Boolean:
            out[col] = {"values": [False, True]}
        elif dtype in (pl.String, pl.Categorical, pl.Enum):
            allowed = list((template.get(col) or {}).get("set") or [])
            seen = sorted(
                set(df[col].drop_nulls().cast(pl.String)) - set(allowed)
            )
            out[col] = {"values": allowed + seen}
    return out


def unbinned_columns(df: pl.DataFrame, cols: list[str]) -> dict:
    """Per numeric column of *df* in *cols* left unbinned: units, the
    range seen and the feasible range."""
    out = {}
    for col in cols:
        if col not in df.columns or not df[col].dtype.is_numeric():
            continue
        v = df[col].drop_nulls()
        out[col] = {
            "units": units(col),
            "data_range": [v.min(), v.max()] if v.len() else None,
            "feasible": list(feasible(col)),
        }
    return out


def cache_key(sources: list[str], cols: list[str], overrides: dict) -> dict:
    """What bins depend on, besides the data: the run's sources, the
    binned columns and the bin settings."""
    return {
        "version": VERSION,
        "sources": sorted(sources),
        "columns": sorted(cols),
        "overrides": dict(sorted((overrides or {}).items())),
        "settings": settings(),
    }


def cache_path(cache_dir: Path, key: dict) -> Path:
    """The cached ``bins.json`` of run configuration *key*."""
    digest = hashlib.sha256(
        json.dumps(key, sort_keys=True).encode()
    ).hexdigest()[:12]
    s = key["sources"]
    name = "+".join(s) if len(s) <= 3 else f"{len(s)}_sources"
    return Path(cache_dir) / f"{name}_{digest}" / "bins.json"


def save_cached(path: Path, key: dict, text: str, output: Path) -> None:
    """Write the bins (*text*, a bins.json) and their key next to them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    (path.parent / "key.json").write_text(
        json.dumps(
            {
                **key,
                "saved": dt.datetime.now().isoformat(timespec="seconds"),
                "output": str(output),
            },
            indent=2,
        )
    )


# ---------------------------------------------------------------------------
# coverage
# ---------------------------------------------------------------------------


def _bin_index(col: str, spec: dict) -> pl.Expr:
    return (
        pl.col(col)
        .cut(
            spec["edges"],
            labels=[str(i) for i in range(len(spec["edges"]) + 1)],
            left_closed=False,
        )
        .cast(pl.String)
        .cast(pl.Int32)
        .alias("bin")
    )


def _bin_stats(df: pl.DataFrame, col: str, spec: dict) -> pl.DataFrame:
    """Per bin: rows, households, sources, countries, and the ``thin`` and
    ``single_country`` flags."""
    n_bins = len(spec["edges"]) + 1
    has = set(df.columns)
    hh = [c for c in ("source", "hid") if c in has]
    d = df.select(
        _bin_index(col, spec),
        *[pl.col(c) for c in {*hh, "country"} & has],
    ).drop_nulls("bin")
    total = d.height
    aggs = [pl.len().alias("rows")]
    aggs.append(
        pl.struct(hh).n_unique().alias("households")
        if hh
        else pl.len().alias("households")
    )
    for c, name in (("source", "sources"), ("country", "countries")):
        aggs.append(
            pl.col(c).n_unique().alias(name)
            if c in has
            else pl.lit(None, pl.UInt32).alias(name)
        )
    stats = (
        pl.DataFrame({"bin": list(range(n_bins))}, schema={"bin": pl.Int32})
        .join(d.group_by("bin").agg(aggs), on="bin", how="left")
        .with_columns(pl.col("rows", "households").fill_null(0))
    )
    many_countries = "country" in has and d["country"].n_unique() > 1
    return stats.with_columns(
        row_share=pl.col("rows") / max(total, 1),
        thin=(pl.col("households") < THIN_HOUSEHOLDS)
        | (pl.col("rows") < THIN_ROW_SHARE * total),
        single_country=pl.lit(many_countries)
        & (pl.col("countries").fill_null(0) == 1),
    )


EMPTY_CATEGORY_SHARE = 0.01  # of the world's weight
COVERAGE_SCHEMA = {
    "variable": pl.String,
    "bin": pl.Int32,
    "label": pl.String,
    "lower": pl.Float64,
    "upper": pl.Float64,
    "rows": pl.UInt32,
    "row_share": pl.Float64,
    "households": pl.UInt32,
    "sources": pl.UInt32,
    "countries": pl.UInt32,
    "world_share": pl.Float64,
    "flags": pl.String,
}


def category_coverage(
    df: pl.DataFrame, world: dict[str, dict[str, float]]
) -> pl.DataFrame:
    """Coverage rows for categorical columns: per variable in *world*
    (``{column: {category: world share}}``) and category, as in
    ``coverage``. Flags ``empty_category`` (no diaries, yet at least
    ``EMPTY_CATEGORY_SHARE`` of the world), ``thin`` and
    ``single_country``, with a warning for each."""
    rows = []
    has = set(df.columns)
    hh = [c for c in ("source", "hid") if c in has]
    for col, shares in world.items():
        if col not in has:
            continue
        d = df.select(col, *[pl.col(c) for c in {*hh, "country"} & has])
        d = d.drop_nulls(col)
        total = d.height
        many = "country" in has and d["country"].n_unique() > 1
        aggs = [
            pl.len().alias("rows"),
            pl.struct(hh).n_unique().alias("households")
            if hh
            else pl.len().alias("households"),
            pl.col("source").n_unique().alias("sources")
            if "source" in has
            else pl.lit(None, pl.UInt32).alias("sources"),
            pl.col("country").n_unique().alias("countries")
            if "country" in has
            else pl.lit(None, pl.UInt32).alias("countries"),
        ]
        stats = {
            r[col]: r for r in d.group_by(col).agg(aggs).iter_rows(named=True)
        }
        labels = sorted(set(shares) | set(stats))
        for i, label in enumerate(labels):
            st = stats.get(label, {})
            n = st.get("rows", 0)
            hhs = st.get("households", 0)
            share = shares.get(label, 0.0)
            flags = []
            if n == 0 and share >= EMPTY_CATEGORY_SHARE:
                flags.append("empty_category")
            elif n and (hhs < THIN_HOUSEHOLDS or n < THIN_ROW_SHARE * total):
                flags.append("thin")
            if n and many and st.get("countries") == 1:
                flags.append("single_country")
            for f in flags:
                logger.warning(
                    f"bins: {col} category {label} is {f} ({n} rows, "
                    f"{hhs} households, {share:.0%} of the world)"
                )
            rows.append(
                {
                    "variable": col,
                    "bin": i,
                    "label": str(label),
                    "lower": None,
                    "upper": None,
                    "rows": n,
                    "row_share": n / max(total, 1),
                    "households": hhs,
                    "sources": st.get("sources"),
                    "countries": st.get("countries"),
                    "world_share": share,
                    "flags": ",".join(flags),
                }
            )
    return pl.DataFrame(rows, schema=COVERAGE_SCHEMA)


def world_shares(spec: dict, world: World | None) -> list[float] | None:
    if world is None or not world[0].size:
        return None
    values, weights, _ = world
    idx = np.searchsorted(np.asarray(spec["edges"]), values, side="left")
    shares = np.bincount(idx, weights, minlength=len(spec["edges"]) + 1)
    return [float(s) for s in shares / weights.sum()]


def coverage(
    df: pl.DataFrame,
    specs: dict[str, dict],
    world: dict[str, World] | None = None,
) -> tuple[pl.DataFrame, dict[str, dict]]:
    """The coverage table (a row per variable and bin) and *specs* with
    each bin's bounds, share of rows and share of the world. Logs a
    warning per flagged bin and a summary line per variable."""
    world = world or {}
    rows, out = [], {}
    for col, spec in specs.items():
        if col not in df.columns:
            continue
        stats = _bin_stats(df, col, spec)
        wshares = world_shares(spec, world.get(col))
        n = stats.height
        bounds = [-np.inf, *spec["edges"], np.inf]
        bins, flagged = [], []
        for i, s in enumerate(stats.iter_rows(named=True)):
            share = None if wshares is None else wshares[i]
            flags = [f for f in ("thin", "single_country") if s[f]]
            if share is not None and i in (0, n - 1) and share > WIDE_END_SHARE:
                flags.append("wide_end")
            label = spec["labels"][i]
            rows.append(
                {
                    "variable": col,
                    "bin": i,
                    "label": label,
                    "lower": bounds[i],
                    "upper": bounds[i + 1],
                    "rows": s["rows"],
                    "row_share": s["row_share"],
                    "households": s["households"],
                    "sources": s["sources"],
                    "countries": s["countries"],
                    "world_share": share,
                    "flags": ",".join(flags),
                }
            )
            rng = spec.get("range")
            bins.append(
                {
                    "label": label,
                    "lower": _bound(bounds[i]),
                    "upper": _bound(bounds[i + 1]),
                    "range": None
                    if rng is None
                    else [
                        rng[0] if i == 0 else bounds[i],
                        rng[1] if i == n - 1 else bounds[i + 1],
                    ],
                    "row_share": round(s["row_share"], 6),
                    "world_share": None if share is None else round(share, 6),
                }
            )
            for f in flags:
                world_txt = (
                    "" if share is None else f", {share:.0%} of the world"
                )
                logger.warning(
                    f"bins: {col} bin {label} is {f} ({s['rows']} rows, "
                    f"{s['households']} households, {s['countries']} "
                    f"countries{world_txt})"
                )
                flagged.append(f)
        out[col] = {**spec, "bins": bins}
        logger.info(f"bins: {_summary(col, spec, stats, wshares, flagged)}")
    table = pl.DataFrame(rows, schema=COVERAGE_SCHEMA)
    return table, out


def _bound(v: float) -> str | float:
    return "-inf" if v == -np.inf else "inf" if v == np.inf else v


def _summary(col, spec, stats, wshares, flagged) -> str:
    text = f"{col}: {stats.height} bins"
    if wshares is not None:
        wr = spec["world"]["range"]
        dr = spec["data_range"]
        text += (
            f", lowest bin {wshares[0]:.0%} and highest {wshares[-1]:.0%} "
            f"of the world (diaries {_fmt(dr[0])} to {_fmt(dr[1])}, world "
            f"{_fmt(wr[0])} to {_fmt(wr[1])})"
        )
    if flagged:
        counts = {f: flagged.count(f) for f in dict.fromkeys(flagged)}
        text += "; " + ", ".join(f"{k} {v}" for k, v in counts.items())
    return text


def outside_range(df: pl.DataFrame, specs: dict[str, dict]) -> dict:
    """Per variable, the share of *df*'s non-null rows below and above
    the range of the diaries its bins were fitted on."""
    out = {}
    for col, spec in specs.items():
        if col not in df.columns:
            continue
        v = df[col].drop_nulls()
        if not v.len():
            continue
        lo, hi = spec["data_range"]
        out[col] = (
            float((v < lo).mean()),
            float((v > hi).mean()),
        )
    return out


# ---------------------------------------------------------------------------
# the whole stage
# ---------------------------------------------------------------------------


def bin_attributes(
    df: pl.DataFrame,
    cols: list[str],
    overrides: dict[str, int] | None = None,
    world: dict[str, World] | None = None,
    saved: Path | None = None,
    rebin: bool = False,
) -> tuple[pl.DataFrame, dict[str, dict], pl.DataFrame]:
    """Bin *cols* of *df*: fit fresh bins, reuse those in *saved* (a
    ``bins.json``, if it exists) unless *rebin*, apply them and check
    coverage. Returns the binned frame, the bins (for ``bins.json``) and
    the coverage table."""
    specs = fit(df, cols, overrides, world)
    if saved is not None and Path(saved).exists() and not rebin:
        logger.info(f"bins: reusing {saved}")
        specs = reconcile(specs, load(saved))
    elif saved is not None and Path(saved).exists():
        logger.info(f"bins: rebinning, replacing {saved}")
    table, specs = coverage(df, specs, world)
    return apply(df, specs), specs, table
