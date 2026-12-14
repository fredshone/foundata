"""Street network and points of interest around each home, from Overture
Maps (one release, a current snapshot).

**Sample points.** A point zone is its point. A polygon zone takes up to
``MAX_POINTS`` centres of its populated GHSL POP 2020 pixels (30"),
drawn in proportion to population (a zone with no people: its point).
Each zone's values are the mean over its points, so they describe the
streets and places around where its people live.

**Build** (``build``, ``foundata ctx build --overture``): points are
grouped by 1 degree tile. Per tile, Overture places and transportation
segments within the tile plus ``MARGIN_DEG`` are read from its public S3
bucket with DuckDB (per diary area, nothing kept but the results), and
each point's values are written to ``<cache>/overture/points/``. Tiles
are done in parallel; finished points are skipped, so a build can be
stopped and resumed.

**Values** (``lctx_`` columns; within ``RADIUS_M`` of a point, straight
line):

- ``poi_density``: places per km^2 (open or unknown status, confidence
  at least ``MIN_CONFIDENCE``, with a category).
- ``poi_share_<class>``: share of those places in each of 8 classes
  (``CLASSES``), and ``poi_entropy``, their Shannon entropy over the 8
  classes divided by log(8) (0: one class, 1: even mix). Null with no
  places.
- ``dist_school_m``, ``dist_food_shop_m``, ``dist_clinic_m``: to the
  nearest such place, capped at ``MAX_DIST_M``.
- ``intersection_density``: street connectors where 3 or more street
  ends meet, per km^2 (a street passing through counts as 2 ends).
- ``dead_end_share``: dead ends / (dead ends + intersections).
- ``street_km_<group>``: km of street per km^2 by group (major, minor,
  local, path), counted at each segment's midpoint.
- ``dist_major_road_m``: to the nearest vertex of a major road (its
  shape points, so an overestimate on long straight roads), capped at
  ``MAX_DIST_M``.

Circuity needs routing and is not computed yet.

Licences: Overture places CDLA Permissive 2.0 (Foursquare records Apache
2.0), transportation ODbL (OpenStreetMap). The grid is internal; models
and outputs built from it credit OpenStreetMap contributors and Overture.
"""

import concurrent.futures as cf
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import rasterio
from loguru import logger
from rasterio.windows import Window
from scipy.spatial import cKDTree

from foundata.ctx import LPREFIX, ghsl, raster
from foundata.gridjoin import zones as zones_mod

SUBDIR = "overture"
RELEASE = "2026-11-18.0"
S3 = "s3://overturemaps-us-west-2/release/{release}/theme={theme}/type={type}/*"
MAX_POINTS = 50
MARGIN_DEG = 0.06  # about 5 km of latitude
RADIUS_M = 1000.0
MAX_DIST_M = 5000.0
MIN_CONFIDENCE = 0.5
WEIGHT_EPOCH = 2020

CLASSES = {
    "shopping": ["shopping"],
    "food_drink": ["food_and_drink"],
    "education": ["education"],
    "health": ["health_care"],
    "leisure": ["arts_and_entertainment", "sports_and_recreation"],
    "services": [
        "services_and_business",
        "lifestyle_services",
        "community_and_government",
        "lodging",
    ],
    "worship": [],  # cultural_and_historic / place_of_worship
    "transport": ["travel_and_transportation"],
}
STREET_GROUPS = {
    "major": ["motorway", "trunk", "primary"],
    "minor": ["secondary", "tertiary"],
    "local": ["residential", "living_street", "unclassified"],
    "path": ["footway", "cycleway", "pedestrian", "path", "steps"],
}
# streets whose ends make intersections and dead ends (not paths, service
# roads or tracks)
NETWORK_CLASSES = [
    c for g in ("major", "minor", "local") for c in STREET_GROUPS[g]
]

POI_COLUMNS = [
    "poi_density",
    *[f"poi_share_{c}" for c in CLASSES],
    "poi_entropy",
    "dist_school_m",
    "dist_food_shop_m",
    "dist_clinic_m",
]
NETWORK_COLUMNS = [
    "intersection_density",
    "dead_end_share",
    *[f"street_km_{g}" for g in STREET_GROUPS],
    "dist_major_road_m",
]
COLUMNS = POI_COLUMNS + NETWORK_COLUMNS


def value_columns() -> list[str]:
    return [LPREFIX + c for c in COLUMNS]


# ---------------------------------------------------------------------------
# sample points
# ---------------------------------------------------------------------------


def sample_points(
    locations: pl.DataFrame, pop: raster.Raster, seed: int = 0
) -> pl.DataFrame:
    """``location_key``, ``lon``, ``lat`` of each zone's sample points."""
    rng = np.random.default_rng(seed)
    zones = zones_mod.from_table(locations.to_arrow())
    keys = locations["location_key"].to_list()
    out_k, out_x, out_y = [], [], []
    for i in np.flatnonzero(zones.located):
        if zones.is_point[i]:
            out_k.append(keys[i])
            out_x.append(zones.lon[i])
            out_y.append(zones.lat[i])
            continue
        rows, cols = raster.zone_pixels(pop, zones, i)
        r0, c0 = rows.min(), cols.min()
        w = np.nan_to_num(
            pop.read(c0, r0, cols.max() - c0 + 1, rows.max() - r0 + 1)[
                rows - r0, cols - c0
            ]
        )
        w = np.clip(w, 0, None)
        if w.sum() <= 0:
            out_k.append(keys[i])
            out_x.append(zones.lon[i])
            out_y.append(zones.lat[i])
            continue
        n = min(MAX_POINTS, int((w > 0).sum()))
        pick = rng.choice(w.size, size=n, replace=False, p=w / w.sum())
        out_k += [keys[i]] * n
        out_x += (pop.x0 + (cols[pick] + 0.5) * pop.dx).tolist()
        out_y += (pop.y0 + (rows[pick] + 0.5) * pop.dy).tolist()
    return pl.DataFrame(
        {"location_key": out_k, "lon": out_x, "lat": out_y},
        schema={
            "location_key": pl.String,
            "lon": pl.Float64,
            "lat": pl.Float64,
        },
    ).with_columns(
        tile_y=pl.col("lat").floor().cast(pl.Int32),
        tile_x=pl.col("lon").floor().cast(pl.Int32),
    )


# ---------------------------------------------------------------------------
# reading Overture
# ---------------------------------------------------------------------------


def _connect():
    import duckdb

    con = duckdb.connect()
    con.sql("INSTALL httpfs; LOAD httpfs; INSTALL spatial; LOAD spatial;")
    con.sql("SET s3_region='us-west-2'")
    con.sql("SET enable_progress_bar=false")
    con.sql("SET geometry_always_xy = true")
    return con


def _where(box) -> str:
    w, s, e, n = box
    return (
        f"bbox.xmin < {e} AND bbox.xmax > {w} "
        f"AND bbox.ymin < {n} AND bbox.ymax > {s}"
    )


def read_places(con, box, release: str = RELEASE) -> pl.DataFrame:
    """``lon``, ``lat``, ``l1``, ``l2``, ``l3`` (taxonomy levels) of the
    places in *box* (w, s, e, n)."""
    src = S3.format(release=release, theme="places", type="place")
    return con.sql(
        f"""
        SELECT ST_X(geometry) AS lon, ST_Y(geometry) AS lat,
               taxonomy.hierarchy[1] AS l1, taxonomy.hierarchy[2] AS l2,
               taxonomy.hierarchy[3] AS l3
        FROM read_parquet('{src}')
        WHERE {_where(box)}
          AND coalesce(confidence, 0) >= {MIN_CONFIDENCE}
          AND coalesce(operating_status, 'open') = 'open'
          AND taxonomy.hierarchy[1] IS NOT NULL
        """
    ).pl()


def read_segments(con, box, release: str = RELEASE):
    """Road segments in *box*: (midpoints with class and length, connector
    ends with their degree, major-road vertices)."""
    src = S3.format(release=release, theme="transportation", type="segment")
    con.sql(
        f"""
        CREATE OR REPLACE TEMP TABLE seg AS
        SELECT id, class, connectors, geometry,
               ST_Length_Spheroid(geometry) AS len_m
        FROM read_parquet('{src}')
        WHERE {_where(box)} AND subtype = 'road'
        """
    )
    mids = con.sql(
        """
        SELECT class,
               ST_X(ST_LineInterpolatePoint(geometry, 0.5)) AS lon,
               ST_Y(ST_LineInterpolatePoint(geometry, 0.5)) AS lat, len_m
        FROM seg
        """
    ).pl()
    classes = ", ".join(f"'{c}'" for c in NETWORK_CLASSES)
    ends = con.sql(
        f"""
        WITH c AS (
            SELECT unnest(connectors) AS k, geometry FROM seg
            WHERE class IN ({classes})
        )
        SELECT k.connector_id AS id,
               sum(CASE WHEN k.at <= 0 OR k.at >= 1 THEN 1 ELSE 2 END)
                   AS degree,
               any_value(ST_X(ST_LineInterpolatePoint(geometry, k.at))) AS lon,
               any_value(ST_Y(ST_LineInterpolatePoint(geometry, k.at))) AS lat
        FROM c GROUP BY 1
        """
    ).pl()
    major = ", ".join(f"'{c}'" for c in STREET_GROUPS["major"])
    vertices = con.sql(
        f"""
        SELECT ST_X(p.geom) AS lon, ST_Y(p.geom) AS lat FROM (
            SELECT unnest(ST_Dump(ST_Points(geometry)))
                AS p
            FROM seg WHERE class IN ({major})
        )
        """
    ).pl()
    return mids, ends, vertices


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def _xy(lon, lat, lon0: float, lat0: float) -> np.ndarray:
    """Metres on a local equirectangular projection."""
    k = np.cos(np.radians(lat0))
    return np.column_stack(
        [
            (np.asarray(lon) - lon0) * 111_320.0 * k,
            (np.asarray(lat) - lat0) * 110_574.0,
        ]
    )


def _nearest(tree: cKDTree | None, pts: np.ndarray) -> np.ndarray:
    if tree is None:
        return np.full(len(pts), MAX_DIST_M)
    d, _ = tree.query(pts, distance_upper_bound=MAX_DIST_M)
    return np.minimum(d, MAX_DIST_M)


def _tree(xy: np.ndarray) -> cKDTree | None:
    return cKDTree(xy) if len(xy) else None


def _count(tree: cKDTree | None, pts: np.ndarray) -> np.ndarray:
    if tree is None:
        return np.zeros(len(pts))
    return np.asarray(tree.query_ball_point(pts, RADIUS_M, return_length=True))


def place_class(places: pl.DataFrame) -> pl.Series:
    """Each place's class (``CLASSES``), null for other categories."""
    expr = pl.when(
        (pl.col("l1") == "cultural_and_historic")
        & (pl.col("l2") == "place_of_worship")
    ).then(pl.lit("worship"))
    for cls, tops in CLASSES.items():
        if tops:
            expr = expr.when(pl.col("l1").is_in(tops)).then(pl.lit(cls))
    return places.select(expr.otherwise(None).alias("cls"))["cls"]


def poi_metrics(
    places: pl.DataFrame, points: np.ndarray, lon0: float, lat0: float
) -> dict[str, np.ndarray]:
    """``POI_COLUMNS`` at *points* (lon, lat)."""
    pts = _xy(points[:, 0], points[:, 1], lon0, lat0)
    xy = _xy(places["lon"], places["lat"], lon0, lat0)
    cls = place_class(places).to_numpy()
    area_km2 = np.pi * (RADIUS_M / 1000) ** 2
    counts = np.column_stack(
        [_count(_tree(xy[cls == c]), pts) for c in CLASSES]
    ).astype(float)
    total = counts.sum(1)
    out = {"poi_density": total / area_km2}
    with np.errstate(invalid="ignore", divide="ignore"):
        shares = counts / total[:, None]
        logs = np.where(shares > 0, np.log(shares), 0.0)
    for k, c in enumerate(CLASSES):
        out[f"poi_share_{c}"] = shares[:, k]
    out["poi_entropy"] = np.where(
        total > 0, -(shares * logs).sum(1) / np.log(len(CLASSES)), np.nan
    )
    l1 = places["l1"].to_numpy()
    l2 = places["l2"].to_numpy()
    l3 = places["l3"].to_numpy()
    school = (l1 == "education") & np.array(
        [
            isinstance(x, str) and x.endswith("school") and "driving" not in x
            for x in l3
        ],
        dtype=bool,
    )
    food = l2 == "food_and_beverage_store"
    clinic = (l1 == "health_care") & np.isin(
        l2, ["outpatient_care_facility", "inpatient_care_facility"]
    )
    out["dist_school_m"] = _nearest(_tree(xy[school]), pts)
    out["dist_food_shop_m"] = _nearest(_tree(xy[food]), pts)
    out["dist_clinic_m"] = _nearest(_tree(xy[clinic]), pts)
    return out


def network_metrics(
    mids: pl.DataFrame,
    ends: pl.DataFrame,
    vertices: pl.DataFrame,
    points: np.ndarray,
    lon0: float,
    lat0: float,
) -> dict[str, np.ndarray]:
    """``NETWORK_COLUMNS`` at *points* (lon, lat)."""
    pts = _xy(points[:, 0], points[:, 1], lon0, lat0)
    area_km2 = np.pi * (RADIUS_M / 1000) ** 2
    deg = ends["degree"].to_numpy()
    exy = _xy(ends["lon"], ends["lat"], lon0, lat0)
    inter = _count(_tree(exy[deg >= 3]), pts)
    dead = _count(_tree(exy[deg == 1]), pts)
    out = {"intersection_density": inter / area_km2}
    with np.errstate(invalid="ignore", divide="ignore"):
        out["dead_end_share"] = np.where(
            inter + dead > 0, dead / (inter + dead), np.nan
        )
    mxy = _xy(mids["lon"], mids["lat"], lon0, lat0)
    cls = mids["class"].to_numpy()
    length = mids["len_m"].to_numpy()
    for g, classes in STREET_GROUPS.items():
        sel = np.isin(cls, classes)
        tree = _tree(mxy[sel])
        km = np.zeros(len(pts))
        if tree is not None:
            lens = length[sel]
            for k, idx in enumerate(tree.query_ball_point(pts, RADIUS_M)):
                km[k] = lens[idx].sum() / 1000
        out[f"street_km_{g}"] = km / area_km2
    vxy = _xy(vertices["lon"], vertices["lat"], lon0, lat0)
    out["dist_major_road_m"] = _nearest(_tree(vxy), pts)
    return out


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------


def tile_values(
    tile: tuple[int, int], points: pl.DataFrame, release: str = RELEASE
) -> pl.DataFrame:
    """Values at *points* (all in *tile*), read from Overture."""
    y, x = tile
    box = (
        x - MARGIN_DEG,
        y - MARGIN_DEG,
        x + 1 + MARGIN_DEG,
        y + 1 + MARGIN_DEG,
    )
    lon0, lat0 = x + 0.5, y + 0.5
    con = _connect()
    try:
        places = read_places(con, box, release)
        mids, ends, vertices = read_segments(con, box, release)
    finally:
        con.close()
    p = points.select("lon", "lat").to_numpy()
    values = poi_metrics(places, p, lon0, lat0) | network_metrics(
        mids, ends, vertices, p, lon0, lat0
    )
    return (
        points.select("location_key", "lon", "lat")
        .with_columns(
            [pl.Series(k, v, dtype=pl.Float32) for k, v in values.items()]
        )
        .with_columns(pl.col(pl.Float32).fill_nan(None))
    )


def build(
    locations: pl.DataFrame,
    cache: Path,
    workers: int = 4,
    limit: int | None = None,
    release: str = RELEASE,
    keep_downloads: bool = False,
) -> None:
    """Add *locations*' zones to the cache, a tile at a time (*limit*:
    at most that many tiles)."""
    out = cache / SUBDIR
    (out / "points").mkdir(parents=True, exist_ok=True)
    pending_dir = out / "pending"
    pending_dir.mkdir(exist_ok=True)
    done = set()
    for d in ("points", "pending"):
        for f in (out / d).glob("*.parquet"):
            done |= set(
                pl.read_parquet(f, columns=["location_key"])["location_key"]
            )
    todo = locations.filter(
        ~pl.col("location_key").is_in(list(done)) & pl.col("lon").is_not_null()
    )
    stamp = time.strftime("%Y%m%d%H%M%S")
    pop_zip = None
    if todo.height:
        stem = ghsl.PRODUCTS["pop"].format(e=WEIGHT_EPOCH)
        pop_zip = ghsl._download(
            f"{ghsl.BASE}/{stem}.zip",
            cache
            / ghsl.SUBDIR
            / "downloads"
            / f"{stem.rsplit('/', 1)[-1]}.zip",
        )
        pop_tif = ghsl._unzip_tif(pop_zip, stem)
        pop = raster.Raster.open(pop_tif)
        points = sample_points(todo, pop)
        pop.ds.close()
        pop_tif.unlink(missing_ok=True)
        # each tile's points wait in pending/ until its values are stored,
        # so a failed tile is retried with the same points
        for (ty, tx), pts in points.group_by("tile_y", "tile_x"):
            pts.write_parquet(pending_dir / f"{ty}_{tx}_{stamp}.parquet")
        logger.info(
            f"ctx overture: {todo.height} zones, {points.height} points"
        )
    pending = sorted(
        pending_dir.glob("*.parquet"), key=lambda f: -f.stat().st_size
    )
    if not pending:
        logger.info("ctx overture: up to date")
        return
    logger.info(f"ctx overture: {len(pending)} tiles to query")
    rows = pending[:limit] if limit is not None else pending

    def run(path):
        t0 = time.perf_counter()
        pts = pl.read_parquet(path)
        ty, tx = int(pts["tile_y"][0]), int(pts["tile_x"][0])
        table = tile_values((ty, tx), pts, release)
        table.write_parquet(out / "points" / path.name)
        path.unlink()
        return (ty, tx), pts.height, time.perf_counter() - t0

    n = 0
    with cf.ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(run, p): p for p in rows}
        for f in cf.as_completed(futures):
            n += 1
            try:
                tile, k, secs = f.result()
                logger.info(
                    f"ctx overture [{n}/{len(rows)}] tile {tile}: {k} points "
                    f"in {secs:.0f}s"
                )
            except Exception as e:  # a rerun retries it
                logger.warning(
                    f"ctx overture: tile {futures[f].stem} failed: {e}"
                )
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "release": release,
                "radius_m": RADIUS_M,
                "max_points": MAX_POINTS,
                "min_confidence": MIN_CONFIDENCE,
            },
            indent=2,
        )
    )
    if pop_zip is not None and not keep_downloads:
        pop_zip.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# world grid
# ---------------------------------------------------------------------------

_SHARE = np.concatenate([[-np.inf], np.linspace(0.0, 1.0, 1001)])
_DIST = np.concatenate([[-np.inf], np.linspace(0.0, MAX_DIST_M, 2001)])
# fine histogram edges and units of each column on the world grid
GRID_SPECS = {
    "poi_density": (raster.log_edges(0.1, 1e5), "places/km2"),
    **{f"poi_share_{c}": (_SHARE, "share of places") for c in CLASSES},
    "poi_entropy": (_SHARE, "entropy / log 8"),
    "dist_school_m": (_DIST, "m"),
    "dist_food_shop_m": (_DIST, "m"),
    "dist_clinic_m": (_DIST, "m"),
    "intersection_density": (raster.log_edges(0.1, 1e4), "per km2"),
    "dead_end_share": (_SHARE, "share"),
    **{
        f"street_km_{g}": (raster.log_edges(1e-3, 1e3), "km/km2")
        for g in STREET_GROUPS
    },
    "dist_major_road_m": (_DIST, "m"),
}
GRID_DIR = "grid_tiles"


def grid_tiles(g) -> pl.DataFrame:
    """``tile_y``, ``tile_x`` and ``cells``: the 1 degree tiles holding
    populated cells of grid *g* (by cell centre), most cells first."""
    b = g.base
    ds = g._open("populated.tif")
    counts: dict[int, int] = {}
    for r0 in range(0, b.ny, 512):
        nr = min(512, b.ny - r0)
        rows, cols = np.nonzero(ds.read(1, window=Window(0, r0, b.nx, nr)))
        if not rows.size:
            continue
        ty = np.floor(b.y0 + (r0 + rows + 0.5) * b.dy).astype(np.int64)
        # the grid reaches a fraction of a cell past +-180: those cells go
        # to the edge tiles
        tx = np.clip(np.floor(b.x0 + (cols + 0.5) * b.dx), -180, 179).astype(
            np.int64
        )
        keys, n = np.unique((ty + 90) * 1000 + (tx + 180), return_counts=True)
        for k, c in zip(keys.tolist(), n.tolist()):
            counts[k] = counts.get(k, 0) + c
    keys = np.array(list(counts), dtype=np.int64)
    return pl.DataFrame(
        {
            "tile_y": (keys // 1000 - 90).astype(np.int32),
            "tile_x": (keys % 1000 - 180).astype(np.int32),
            "cells": np.array(list(counts.values()), dtype=np.int64),
        }
    ).sort("cells", descending=True)


def tile_cells(g, ty: int, tx: int) -> tuple[np.ndarray, np.ndarray]:
    """Base-grid rows and columns of the populated cells whose centres lie
    in tile (*ty*, *tx*)."""
    b = g.base
    r0 = max(int(b.row(ty + 1)) - 1, 0)
    r1 = min(int(b.row(ty)) + 1, b.ny - 1)
    c0 = max(int(b.col(tx)) - 1, 0)
    c1 = min(int(b.col(tx + 1)) + 1, b.nx - 1)
    with rasterio.open(g.path / "populated.tif") as ds:
        a = ds.read(1, window=Window(c0, r0, c1 - c0 + 1, r1 - r0 + 1))
    rows, cols = np.nonzero(a)
    rows, cols = rows + r0, cols + c0
    lat = b.y0 + (rows + 0.5) * b.dy
    lon = b.x0 + (cols + 0.5) * b.dx
    keep = (np.floor(lat) == ty) & (np.clip(np.floor(lon), -180, 179) == tx)
    return rows[keep], cols[keep]


def build_grid(
    cache: Path,
    workers: int = 4,
    limit: int | None = None,
    release: str = RELEASE,
) -> None:
    """Overture values at every populated cell of the world grid, a 1
    degree tile at a time (*limit*: at most that many tiles), into
    ``<cache>/overture/grid_tiles/``; once every tile is done, the
    world-grid layers (``grid.add_layers``). Finished tiles are skipped,
    so a build resumes."""
    from foundata.ctx import grid as grid_mod

    g = grid_mod.Grid.open(cache)
    if g is None:
        raise FileNotFoundError("no world grid: run foundata ctx grid first")
    out = cache / SUBDIR / GRID_DIR
    out.mkdir(parents=True, exist_ok=True)
    index = out / "tiles.parquet"
    if not index.exists():
        grid_tiles(g).write_parquet(index)
    tiles = pl.read_parquet(index)
    done = {f.stem for f in out.glob("t_*.parquet")}
    todo = tiles.filter(
        ~pl.format("t_{}_{}", "tile_y", "tile_x").is_in(list(done))
    )
    logger.info(
        f"ctx overture grid: {tiles.height} tiles, {todo.height} to query "
        f"({todo['cells'].sum()} cells)"
    )
    rows = todo.head(limit) if limit is not None else todo

    def run(ty: int, tx: int):
        t0 = time.perf_counter()
        r, c = tile_cells(g, ty, tx)
        b = g.base
        pts = pl.DataFrame(
            {
                "location_key": pl.repeat("", r.size, eager=True),
                "lon": b.x0 + (c + 0.5) * b.dx,
                "lat": b.y0 + (r + 0.5) * b.dy,
            }
        )
        values = tile_values((ty, tx), pts, release)
        table = pl.DataFrame(
            {"row": r.astype(np.int32), "col": c.astype(np.int32)}
        ).with_columns(values.select(COLUMNS))
        tmp = out / f"t_{ty}_{tx}.part"
        table.write_parquet(tmp)
        tmp.rename(out / f"t_{ty}_{tx}.parquet")
        return (ty, tx), r.size, time.perf_counter() - t0

    t_start = time.perf_counter()
    n = 0
    with cf.ThreadPoolExecutor(workers) as pool:
        futures = {
            pool.submit(run, ty, tx): (ty, tx)
            for ty, tx in rows.select("tile_y", "tile_x").iter_rows()
        }
        for f in cf.as_completed(futures):
            n += 1
            try:
                tile, k, secs = f.result()
                rate = (time.perf_counter() - t_start) / n
                logger.info(
                    f"ctx overture grid [{n}/{rows.height}] tile {tile}: "
                    f"{k} cells in {secs:.0f}s "
                    f"(about {rate * (rows.height - n) / 3600:.1f} h left)"
                )
            except Exception as e:  # a rerun retries it
                logger.warning(
                    f"ctx overture grid: tile {futures[f]} failed: {e}"
                )
    g.close()
    remaining = tiles.height - len(list(out.glob("t_*.parquet")))
    if remaining:
        logger.info(f"ctx overture grid: {remaining} tiles still to query")
        return
    finish_grid(cache, release)


def finish_grid(cache: Path, release: str = RELEASE) -> None:
    """Code the queried tiles into world-grid layers."""
    from foundata.ctx import grid as grid_mod

    files = sorted((cache / SUBDIR / GRID_DIR).glob("t_*.parquet"))
    cells = pl.concat([pl.read_parquet(f) for f in files])
    grid_mod.add_layers(
        cache,
        cells,
        GRID_SPECS,
        f"Overture Maps {release}, within {RADIUS_M:.0f} m",
    )


# ---------------------------------------------------------------------------
# join
# ---------------------------------------------------------------------------


def to_attributes(
    attributes: pl.DataFrame, locations: pl.DataFrame, cache: Path
) -> pl.DataFrame:
    """*attributes* with the Overture ``lctx_`` columns: each zone's mean
    over its sample points (null where the cache has none)."""
    names = value_columns()
    attributes = attributes.drop([c for c in names if c in attributes.columns])
    files = sorted((cache / SUBDIR / "points").glob("*.parquet"))
    if not files:
        logger.warning(
            "ctx overture: not built (foundata ctx build --overture)"
        )
        return attributes.with_columns(
            [pl.lit(None, pl.Float32).alias(c) for c in names]
        )
    zones = (
        pl.concat([pl.read_parquet(f) for f in files])
        .group_by("location_key")
        .agg(
            [
                pl.col(c).mean().cast(pl.Float32).alias(LPREFIX + c)
                for c in COLUMNS
            ]
        )
    )
    values = (
        locations.select(
            pl.col("location_id").alias("hh_location"), "location_key"
        )
        .join(zones, on="location_key", how="left")
        .drop("location_key")
        .with_columns(
            pl.col("hh_location").cast(attributes.schema["hh_location"])
        )
    )
    out = attributes.join(
        values, on="hh_location", how="left", maintain_order="left"
    )
    n = out.filter(
        pl.col("hh_location").is_not_null()
        & pl.col(LPREFIX + "intersection_density").is_null()
    ).height
    if n:
        logger.warning(f"ctx overture: {n} rows with a home but no values")
    return out
