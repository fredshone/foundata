"""World grid of location context (``lctx_`` columns): any coordinate to
its values, with no downloads at lookup time.

**Grid.** GHSL's 30 arc second grid (EPSG:4326, about 1 km), the "base"
grid. Only populated cells (at least ``MIN_PEOPLE`` in one of the grid's
epochs) hold values; a coordinate in an empty cell takes the nearest populated cell
(``Grid.cells``).

**Storage** (``<cache>/grid/``): one whole-world GeoTIFF per layer (and
per epoch where it changes), tiled and zstd-compressed, plus
``meta.json``:

- numeric variables (``NUMERIC``) as 1-byte codes: 255 levels of the
  variable's world population-weighted distribution, pooled over the
  epochs; 0 means no value. ``meta.json`` holds, per code, its value
  range and representative value (the population-weighted mean of the
  values it holds), and its world weight per epoch. Lookups return the
  representative value, so model bins (equal-frequency over the diaries)
  fall on code boundaries.
- classes (SMOD per epoch; Köppen at 2.5', the population-weighted mode
  of its 5 x 5 base cells) as their class codes.
- GDP per capita and Gini as a region id per 5' cell (cells with the same
  yearly series share an id) and a table of values by region and year
  (``econ.parquet``).
- the country as an id per base cell (Natural Earth admin 0, public
  domain) and ``countries.parquet`` (id to ISO 3166 alpha-3), for country
  indicators and holidays.

**Build** (``build``, ``foundata ctx grid``), in two passes so that the
codes can pool every epoch while only one epoch's downloads are on disk:

1. per source bundle: download, compute each cell's value (as in
   ``ghsl``, ``urban``, ``access``), write it as an index into fine
   histogram bins (uint16, temporary), add to fine world histograms
   weighted by population, and delete the download. Classes, regions and
   countries are written in their final form here.
2. turn the fine histograms into code tables and the fine indices into
   codes, keeping populated cells only.

Each step is skipped when its output exists, so a build resumes.

**Training values** (``to_attributes``): a home known as a point takes
its (nearest populated) cell. A home known only as a zone takes one
populated cell inside the zone, drawn per household in proportion to
population in the epoch nearest the survey year, by a hash of ``hid``
(so the same on every run). Values for a year are interpolated between
the epochs either side; classes come from the nearer epoch.
"""

import datetime as dt
import json
import shutil
import subprocess
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np
import polars as pl
import rasterio
import shapely
from loguru import logger
from rasterio import features
from rasterio.transform import Affine
from rasterio.windows import Window
from scipy import ndimage

from foundata.ctx import (
    LPREFIX,
    access,
    econ,
    ghsl,
    koppen,
    raster,
    schema,
    urban,
)
from foundata.gridjoin import worldtensor as wt_mod
from foundata.gridjoin import zones as zones_mod

SUBDIR = "grid"
EPOCHS = list(range(2000, 2031, 5))
WEIGHT_EPOCH = 2020  # population weights for static layers
# a cell is populated with at least this many people in some epoch: GHSL
# spreads a census unit's people thinly over all its land (ice caps,
# deserts); cells below hold about 0.04% of the world's people
MIN_PEOPLE = 1.0
BLOCK = 512  # rows read and written at a time
TILE = 512  # GeoTIFF tile size
N_CODES = 255
FILL_PX = 10  # sea pixels near land take the nearest land value
KOPPEN_FACTOR = 5  # 2.5' cells of 5 x 5 base cells
COUNTRY_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/"
    "geojson/ne_10m_admin_0_countries.geojson"
)
COUNTRY_FILL_PX = 60  # about 7 km at the equator: coasts and small islands
SEARCH_PX = (8, 60, 240, 1200)  # windows searched for a populated cell
NONRES_EDGES = np.concatenate([[-np.inf], np.linspace(0.0, 1.0, 1001)])

# numeric variables: fine histogram edges, and whether they change by epoch
NUMERIC = {
    "pop_density": (ghsl.EDGES["pop_density"], True),
    "built_share": (ghsl.EDGES["built_share"], True),
    "built_volume": (urban.EDGES["built_volume"], True),
    "nonres_share": (NONRES_EDGES, True),
    **{v: (access.EDGES, False) for v in access.VARIABLES},
}
UNITS = {
    "pop_density": "people/km2",
    "built_share": "m2 built / m2 land",
    "built_volume": "m3 / m2 land",
    "nonres_share": "share of built-up surface",
    **{v: "minutes" for v in access.VARIABLES},
}
ECON_VARIABLES = list(econ.FILES)


def value_columns(meta: dict | None = None) -> list[str]:
    """The grid's columns: with a built grid's *meta*, also the numeric
    layers added to it (``add_layers``, e.g. Overture)."""
    numeric = list(meta["numeric"]) if meta else list(NUMERIC)
    return [
        LPREFIX + c
        for c in [
            *numeric,
            "smod",
            "smod_l1",
            "koppen",
            "koppen_main",
            *ECON_VARIABLES,
        ]
    ]


def nearest_epochs(year: int, epochs: list[int]) -> tuple[int, int, float]:
    """The epochs either side of *year* and the weight of the later one
    (the nearest epoch outside their range)."""
    if year <= epochs[0]:
        return epochs[0], epochs[0], 0.0
    if year >= epochs[-1]:
        return epochs[-1], epochs[-1], 0.0
    lo = max(e for e in epochs if e <= year)
    hi = min(e for e in epochs if e >= year)
    return lo, hi, 0.0 if hi == lo else (year - lo) / (hi - lo)


def nearest_epoch(year: int, epochs: list[int]) -> int:
    lo, hi, t = nearest_epochs(year, epochs)
    return hi if t >= 0.5 else lo


def _file(var: str, epoch: int | None) -> str:
    return f"{var}.tif" if epoch is None else f"{var}_{epoch}.tif"


# ---------------------------------------------------------------------------
# fine bins and codes
# ---------------------------------------------------------------------------


def fine_index(v: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """1 + the fine bin of each value (values outside go to the end
    bins); 0 for NaN."""
    n = len(edges) - 1
    idx = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, n - 1)
    out = (idx + 1).astype(np.uint16)
    out[np.isnan(v)] = 0
    return out


def bin_centres(edges: np.ndarray) -> np.ndarray:
    lo, hi = edges[:-1], edges[1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(
            np.isinf(lo),
            hi,
            np.where(lo > 0, np.sqrt(lo * hi), (lo + hi) / 2),
        )


def code_table(hist: np.ndarray, edges: np.ndarray, n: int = N_CODES):
    """Codes from a fine world histogram: ``(fine_to_code, values, lower,
    upper)``. Fine bin *j* (0-based) has code ``fine_to_code[j]`` (1..n);
    code *c* covers values ``lower[c-1]`` to ``upper[c-1]`` and stands for
    ``values[c-1]``, its weighted mean (unweighted for a code with no
    weight). Codes hold about equal world weight; a bin holding more than
    one code's share is a code of its own."""
    total = hist.sum()
    if total <= 0:
        hist = np.ones_like(hist)
        total = hist.sum()
    cdf = np.cumsum(hist) / total
    cuts = np.searchsorted(cdf, np.arange(1, n) / n, side="left")
    starts = np.unique(cuts + 1)
    starts = starts[(starts > 0) & (starts < len(hist))]
    fine_to_code = (
        1 + np.searchsorted(starts, np.arange(len(hist)), side="right")
    ).astype(np.uint8)
    n_codes = int(fine_to_code.max())
    centres = bin_centres(edges)
    w = np.bincount(fine_to_code - 1, hist, minlength=n_codes)
    wv = np.bincount(fine_to_code - 1, hist * centres, minlength=n_codes)
    count = np.bincount(fine_to_code - 1, minlength=n_codes)
    plain = np.bincount(fine_to_code - 1, centres, minlength=n_codes)
    with np.errstate(invalid="ignore", divide="ignore"):
        values = np.where(w > 0, wv / w, plain / count)
    first = np.concatenate([[0], starts])
    last = np.concatenate([starts, [len(hist)]])
    return fine_to_code, values, edges[first], edges[last]


# ---------------------------------------------------------------------------
# raster io
# ---------------------------------------------------------------------------


def _profile(base: dict, dtype: str, predictor: int = 1, level: int = 9):
    return {
        "driver": "GTiff",
        "width": base["nx"],
        "height": base["ny"],
        "count": 1,
        "dtype": dtype,
        "crs": "EPSG:4326",
        "transform": Affine(
            base["dx"], 0, base["x0"], 0, base["dy"], base["y0"]
        ),
        "nodata": 0,
        "tiled": True,
        "blockxsize": TILE,
        "blockysize": TILE,
        "compress": "zstd",
        "zstd_level": level,
        "predictor": predictor,
        "BIGTIFF": "IF_SAFER",
    }


def _base_of(pop: raster.Raster) -> dict:
    return {
        "x0": pop.x0,
        "y0": pop.y0,
        "dx": pop.dx,
        "dy": pop.dy,
        "nx": pop.nx,
        "ny": pop.ny,
    }


def _blocks(ny: int, size: int = BLOCK):
    for r0 in range(0, ny, size):
        yield r0, min(size, ny - r0)


def _fill(v: np.ndarray, max_px: int, bad: np.ndarray | None = None):
    """*v* with each bad cell (default NaN) within *max_px* cells of a good
    one set to the nearest good cell's value."""
    bad = np.isnan(v) if bad is None else bad
    if not bad.any() or bad.all():
        return v
    dist, (ir, ic) = ndimage.distance_transform_edt(bad, return_indices=True)
    take = bad & (dist <= max_px)
    out = v.copy()
    out[take] = v[ir[take], ic[take]]
    return out


def _read_padded(
    layer: raster.Raster, dc: int, dr: int, r0: int, nr: int, nx: int, pad: int
):
    """Rows ``r0 - pad`` to ``r0 + nr + pad`` (NaN outside the layer)."""
    return layer.read(dc, r0 + dr - pad, nx, nr + 2 * pad)


def _hist_add(hist: np.ndarray, fine: np.ndarray, w: np.ndarray) -> None:
    ok = (fine > 0) & (w > 0)
    hist += np.bincount(
        fine[ok].astype(np.int64) - 1, w[ok], minlength=len(hist)
    )


# ---------------------------------------------------------------------------
# build: pass 1
# ---------------------------------------------------------------------------


def _ghsl_tifs(epoch: int, downloads: Path, products: dict) -> dict:
    out = {}
    for p, stem in products.items():
        s = stem.format(e=epoch)
        z = ghsl._download(
            f"{ghsl.BASE}/{s}.zip", downloads / f"{s.rsplit('/', 1)[-1]}.zip"
        )
        out[p] = (z, ghsl._unzip_tif(z, s))
    return out


def _cleanup(files: dict, keep_downloads: bool) -> None:
    for z, tif in files.values():
        tif.unlink(missing_ok=True)
        if not keep_downloads:
            z.unlink(missing_ok=True)


def _epoch_pass(epoch: int, work: Path, keep_downloads: bool) -> dict:
    """Fine indices of the epoch's numeric variables, its populated cells
    and SMOD classes, and fine histograms; returns the base grid."""
    done = work / f"epoch_{epoch}.json"
    if done.exists():
        return json.loads(done.read_text())
    t0 = time.perf_counter()
    files = _ghsl_tifs(epoch, work / "downloads", urban.PRODUCTS)
    layers = {p: raster.Raster.open(tif) for p, (_, tif) in files.items()}
    pop = layers["pop"]
    base = _base_of(pop)
    offsets = {p: pop.offset_to(layer) for p, layer in layers.items()}
    names = [v for v, (_, by_epoch) in NUMERIC.items() if by_epoch]
    hists = {v: np.zeros(len(NUMERIC[v][0]) - 1) for v in names}
    smod_w = np.zeros(31)
    outs = {
        v: rasterio.open(
            work / f"{v}_{epoch}.fine.tif",
            "w",
            **_profile(base, "uint16", 2, 1),
        )
        for v in names
    }
    outs["populated"] = rasterio.open(
        work / f"populated_{epoch}.tif", "w", **_profile(base, "uint8")
    )
    outs["smod"] = rasterio.open(
        work / _file("smod", epoch), "w", **_profile(base, "uint8")
    )
    try:
        for r0, nr in _blocks(pop.ny):

            def read(p):
                dc, dr = offsets[p]
                return layers[p].read(dc, r0 + dr, pop.nx, nr)

            p = read("pop")
            area = pop.pixel_area_km2(np.arange(r0, r0 + nr))[:, None]
            built = read("built_s")
            nres = read("built_s_nres")
            with np.errstate(invalid="ignore", divide="ignore"):
                values = {
                    "pop_density": p / area,
                    "built_share": built / (area * 1e6),
                    "built_volume": read("built_v") / (area * 1e6),
                    "nonres_share": np.where(
                        built > 0, np.clip(nres / built, 0, 1), np.nan
                    ),
                }
            w = np.nan_to_num(p)
            win = Window(0, r0, pop.nx, nr)
            for v in names:
                fine = fine_index(values[v], NUMERIC[v][0])
                _hist_add(hists[v], fine, w)
                outs[v].write(fine, 1, window=win)
            outs["populated"].write(
                (w >= MIN_PEOPLE).astype(np.uint8), 1, window=win
            )
            smod = np.nan_to_num(read("smod")).astype(np.int64)
            smod[(smod < 10) | (smod > 30)] = 0
            smod_w += np.bincount(smod[w > 0], w[w > 0], minlength=31)
            outs["smod"].write(smod.astype(np.uint8), 1, window=win)
    finally:
        for o in outs.values():
            o.close()
        for layer in layers.values():
            layer.ds.close()
    np.savez(
        work / f"hist_{epoch}.npz",
        **{v: h for v, h in hists.items()},
        smod=smod_w,
    )
    if epoch == WEIGHT_EPOCH:  # the weight for the static layers
        files.pop("pop")
    _cleanup(files, keep_downloads)
    done.write_text(json.dumps(base))
    logger.info(f"ctx grid {epoch}: pass 1 in {time.perf_counter() - t0:.0f}s")
    return base


def _weight(work: Path) -> raster.Raster:
    """GHSL POP for ``WEIGHT_EPOCH`` (downloaded again if deleted)."""
    files = _ghsl_tifs(
        WEIGHT_EPOCH, work / "downloads", {"pop": urban.PRODUCTS["pop"]}
    )
    return raster.Raster.open(files["pop"][1])


def _access_pass(work: Path, base: dict, keep_downloads: bool) -> None:
    done = work / "access.json"
    if done.exists():
        return
    t0 = time.perf_counter()
    downloads = work / "downloads"
    tifs = {
        k: ghsl._download(url, downloads / f"travel_time_to_cities_{k}.tif")
        for k, url in access.FILES.items()
    }
    layers = {
        k: raster.Raster.open(p, nodata=access.NODATA) for k, p in tifs.items()
    }
    pop = _weight(work)
    offsets = {k: pop.offset_to(layer) for k, layer in layers.items()}
    names = list(access.VARIABLES)
    hists = {v: np.zeros(len(NUMERIC[v][0]) - 1) for v in names}
    outs = {
        v: rasterio.open(
            work / f"{v}.fine.tif", "w", **_profile(base, "uint16", 2, 1)
        )
        for v in names
    }
    pad = FILL_PX
    try:
        for r0, nr in _blocks(pop.ny):
            blocks = {
                k: _read_padded(layer, *offsets[k], r0, nr, pop.nx, pad)
                for k, layer in layers.items()
            }
            w = np.nan_to_num(pop.read(0, r0, pop.nx, nr))
            win = Window(0, r0, pop.nx, nr)
            for v, ks in access.VARIABLES.items():
                vals = access._combine([blocks[k] for k in ks])
                vals = _fill(vals, FILL_PX)[pad : pad + nr]
                fine = fine_index(vals, NUMERIC[v][0])
                _hist_add(hists[v], fine, w)
                outs[v].write(fine, 1, window=win)
    finally:
        for o in outs.values():
            o.close()
        for layer in layers.values():
            layer.ds.close()
        pop.ds.close()
    np.savez(work / "hist_static.npz", **hists)
    if not keep_downloads:
        for p in tifs.values():
            p.unlink(missing_ok=True)
    done.write_text("{}")
    logger.info(f"ctx grid access: pass 1 in {time.perf_counter() - t0:.0f}s")


def _koppen_pass(
    out: Path, work: Path, base: dict, keep_downloads: bool
) -> None:
    """``koppen.tif``: per 2.5' cell, the population-weighted mode of its
    base cells' classes (1-30, sea filled from land within ``FILL_PX``);
    unpopulated land cells count with a tiny weight."""
    done = work / "koppen.json"
    if done.exists():
        return
    t0 = time.perf_counter()
    downloads = work / "downloads"
    zip_path = ghsl._download(koppen.URL, downloads / "koppen_geiger_tif.zip")
    tif = downloads / "koppen_1991_2020.tif"
    if not tif.exists():
        with zipfile.ZipFile(zip_path) as z, open(tif, "wb") as f:
            f.write(z.read(koppen.MEMBER))
    layer = raster.Raster.open(tif)
    pop = _weight(work)
    dc, dr = pop.offset_to(layer)
    f = KOPPEN_FACTOR
    ny, nx = -(-pop.ny // f), -(-pop.nx // f)
    result = np.zeros((ny, nx), np.uint8)
    world = np.zeros(koppen.N + 1)
    rows = BLOCK - BLOCK % f  # a multiple of f
    pad = FILL_PX
    try:
        for r0, nr in _blocks(pop.ny, rows):
            cls = _read_padded(layer, dc, dr, r0, nr, pop.nx, pad)
            cls[(cls < 1) | (cls > koppen.N)] = np.nan
            cls = _fill(cls, FILL_PX)[pad : pad + nr]
            p = np.nan_to_num(pop.read(0, r0, pop.nx, nr))
            c = np.nan_to_num(cls).astype(np.int64)
            world += np.bincount(c[p > 0], p[p > 0], minlength=koppen.N + 1)
            w = p + 1e-6 * (c > 0)
            # pad to whole 2.5' cells
            nr5 = -(-nr // f)
            cp = np.zeros((nr5 * f, nx * f), np.int64)
            wp = np.zeros((nr5 * f, nx * f))
            cp[:nr, : pop.nx] = c
            wp[:nr, : pop.nx] = w
            best = np.zeros((nr5, nx))
            arg = np.zeros((nr5, nx), np.uint8)
            for k in range(1, koppen.N + 1):
                s = (
                    np.where(cp == k, wp, 0.0)
                    .reshape(nr5, f, nx, f)
                    .sum(axis=(1, 3))
                )
                better = s > best
                best[better] = s[better]
                arg[better] = k
            result[r0 // f : r0 // f + nr5] = arg
    finally:
        layer.ds.close()
        pop.ds.close()
    b5 = base | {"dx": base["dx"] * f, "dy": base["dy"] * f, "nx": nx, "ny": ny}
    with rasterio.open(out / "koppen.tif", "w", **_profile(b5, "uint8")) as ds:
        ds.write(result, 1)
    if not keep_downloads:
        zip_path.unlink(missing_ok=True)
        tif.unlink(missing_ok=True)
    done.write_text(json.dumps({"weights": world[1:].tolist()}))
    logger.info(f"ctx grid koppen: in {time.perf_counter() - t0:.0f}s")


def _econ_pass(out: Path, work: Path, keep_downloads: bool) -> None:
    """Per variable, ``econ_<var>.tif`` (region id per 5' cell, cells
    with no value filled from the nearest within ``econ.NEAREST_PX``) and
    rows in ``econ.parquet`` (var, region, year, value, population)."""
    done = work / "econ.json"
    if done.exists():
        return
    t0 = time.perf_counter()
    downloads = work / "downloads"
    pop = _weight(work)
    tables = []
    for var, spec in econ.FILES.items():
        path = ghsl._download(
            econ.ZENODO.format(record=spec["record"], key=spec["key"]),
            downloads / spec["key"],
        )
        with rasterio.open(path) as ds:
            data = ds.read().astype(np.float32)
            transform = ds.transform
            nodata = ds.nodata
        if nodata is not None and not np.isnan(nodata):
            data[data == nodata] = np.nan
        years = list(range(spec["years"][0], spec["years"][1] + 1))
        if data.shape[0] != len(years):
            raise ValueError(f"{path}: {data.shape[0]} bands, not {len(years)}")
        bad = np.isnan(data).all(axis=0)
        dist, (ir, ic) = ndimage.distance_transform_edt(
            bad, return_indices=True
        )
        take = bad & (dist <= econ.NEAREST_PX)
        data[:, take] = data[:, ir[take], ic[take]]
        valid = ~np.isnan(data).all(axis=0)
        series = np.nan_to_num(data[:, valid].T, nan=-1e30)
        uniq, inverse = np.unique(series, axis=0, return_inverse=True)
        region = np.zeros(valid.shape, np.uint32)
        region[valid] = inverse.ravel() + 1
        dtype = "uint16" if len(uniq) < 65535 else "uint32"
        # population per region: base cells mapped to the 5' cell holding
        # their centre
        cell_pop = np.zeros(region.shape)
        for r0, nr in _blocks(pop.ny):
            p = np.nan_to_num(pop.read(0, r0, pop.nx, nr))
            rr, cc = np.nonzero(p > 0)
            lon = pop.x0 + (cc + 0.5) * pop.dx
            lat = pop.y0 + (r0 + rr + 0.5) * pop.dy
            col = np.floor((lon - transform.c) / transform.a).astype(np.int64)
            row = np.floor((lat - transform.f) / transform.e).astype(np.int64)
            ok = (
                (col >= 0)
                & (col < region.shape[1])
                & (row >= 0)
                & (row < region.shape[0])
            )
            cell_pop += np.bincount(
                row[ok] * region.shape[1] + col[ok],
                p[rr[ok], cc[ok]],
                minlength=region.size,
            ).reshape(region.shape)
        region_pop = np.bincount(
            region.ravel(), cell_pop.ravel(), minlength=len(uniq) + 1
        )
        b = {
            "x0": transform.c,
            "y0": transform.f,
            "dx": transform.a,
            "dy": transform.e,
            "nx": region.shape[1],
            "ny": region.shape[0],
        }
        with rasterio.open(
            out / f"econ_{var}.tif", "w", **_profile(b, dtype)
        ) as ds:
            ds.write(region.astype(dtype), 1)
        values = np.where(uniq <= -1e29, np.nan, uniq)
        tables.append(
            pl.DataFrame(
                {
                    "var": var,
                    "region": np.repeat(
                        np.arange(1, len(uniq) + 1), len(years)
                    ).astype(np.uint32),
                    "year": np.tile(np.array(years, np.int32), len(uniq)),
                    "value": values.ravel().astype(np.float32),
                    "population": np.repeat(region_pop[1:], len(years)),
                }
            ).with_columns(pl.col("value").fill_nan(None))
        )
        if not keep_downloads:
            path.unlink(missing_ok=True)
        logger.info(f"ctx grid econ {var}: {len(uniq)} regions")
    pop.ds.close()
    pl.concat(tables).write_parquet(out / "econ.parquet")
    done.write_text("{}")
    logger.info(f"ctx grid econ: in {time.perf_counter() - t0:.0f}s")


def iso3(props: dict) -> str | None:
    """A Natural Earth feature's ISO 3166 alpha-3 code ("-99" fields
    skipped)."""
    for key in ("ISO_A3", "ISO_A3_EH", "ADM0_A3"):
        v = props.get(key)
        if v and v != "-99":
            return v
    return None


def _country_pass(
    out: Path, work: Path, base: dict, keep_downloads: bool
) -> None:
    """``country.tif`` (id per base cell; cells within ``COUNTRY_FILL_PX``
    of a country take the nearest) and ``countries.parquet``."""
    done = work / "country.json"
    if done.exists():
        return
    t0 = time.perf_counter()
    path = ghsl._download(
        COUNTRY_URL, work / "downloads" / "ne_10m_admin_0_countries.geojson"
    )
    feats = json.loads(path.read_text())["features"]
    codes = sorted({c for f in feats if (c := iso3(f["properties"]))})
    ids = {c: i + 1 for i, c in enumerate(codes)}
    geoms, vals = [], []
    for f in feats:
        c = iso3(f["properties"])
        if c:
            geoms.append(shapely.from_geojson(json.dumps(f["geometry"])))
            vals.append(ids[c])
    geoms = np.array(geoms)
    vals = np.array(vals)
    tree = shapely.STRtree(geoms)
    pad = COUNTRY_FILL_PX
    dtype = "uint16"
    with rasterio.open(out / "country.tif", "w", **_profile(base, dtype)) as ds:
        for r0, nr in _blocks(base["ny"]):
            top = base["y0"] + (r0 - pad) * base["dy"]
            bottom = base["y0"] + (r0 + nr + pad) * base["dy"]
            box = shapely.box(
                base["x0"], bottom, base["x0"] + base["nx"] * base["dx"], top
            )
            hit = tree.query(box)
            shape = (nr + 2 * pad, base["nx"])
            if hit.size:
                t = Affine(base["dx"], 0, base["x0"], 0, base["dy"], top)
                block = features.rasterize(
                    zip(geoms[hit], vals[hit]),
                    out_shape=shape,
                    transform=t,
                    fill=0,
                    dtype=dtype,
                )
                block = _fill(block, COUNTRY_FILL_PX, bad=block == 0)
            else:
                block = np.zeros(shape, dtype)
            ds.write(
                block[pad : pad + nr].astype(dtype),
                1,
                window=Window(0, r0, base["nx"], nr),
            )
    pl.DataFrame(
        {"id": np.arange(1, len(codes) + 1, dtype=np.uint16), "iso3": codes}
    ).write_parquet(out / "countries.parquet")
    if not keep_downloads:
        path.unlink(missing_ok=True)
    done.write_text("{}")
    logger.info(f"ctx grid country: in {time.perf_counter() - t0:.0f}s")


# ---------------------------------------------------------------------------
# build: pass 2
# ---------------------------------------------------------------------------


def _code_pass(out: Path, work: Path, base: dict, epochs: list[int]) -> dict:
    """Code tables from the pooled fine histograms, and coded layers of
    populated cells; returns the ``numeric`` part of ``meta.json``."""
    hist = {e: dict(np.load(work / f"hist_{e}.npz")) for e in epochs}
    static = dict(np.load(work / "hist_static.npz"))
    meta = {}
    for var, (edges, by_epoch) in NUMERIC.items():
        if by_epoch:
            pooled = sum(hist[e][var] for e in epochs)
        else:
            pooled = static[var]
        lut, values, lower, upper = code_table(pooled, edges)
        weights = (
            {
                str(e): np.bincount(
                    lut - 1, hist[e][var], minlength=len(values)
                ).tolist()
                for e in epochs
            }
            if by_epoch
            else {
                "static": np.bincount(
                    lut - 1, pooled, minlength=len(values)
                ).tolist()
            }
        )
        meta[var] = {
            "epochs": epochs if by_epoch else None,
            "units": UNITS[var],
            "values": values.tolist(),
            "lower": lower.tolist(),
            "upper": upper.tolist(),
            "weights": weights,
        }
        lut0 = np.concatenate([[0], lut]).astype(np.uint8)
        for e in epochs if by_epoch else [None]:
            dest = out / _file(var, e)
            if dest.exists():
                continue
            t0 = time.perf_counter()
            src = work / (
                f"{var}.fine.tif" if e is None else f"{var}_{e}.fine.tif"
            )
            tmp = dest.with_suffix(".part.tif")
            with (
                rasterio.open(src) as fin,
                rasterio.open(tmp, "w", **_profile(base, "uint8", 2)) as fout,
            ):
                for r0, nr in _blocks(base["ny"]):
                    win = Window(0, r0, base["nx"], nr)
                    mask = _populated(out, win)
                    fine = fin.read(1, window=win)
                    fout.write(
                        np.where(mask, lut0[fine], 0).astype(np.uint8),
                        1,
                        window=win,
                    )
            tmp.rename(dest)
            logger.info(
                f"ctx grid {dest.name}: {dest.stat().st_size / 1e6:.1f} MB in {time.perf_counter() - t0:.0f}s"
            )
    return meta


def _populated_pass(
    out: Path, work: Path, base: dict, epochs: list[int]
) -> None:
    """``populated.tif``: cells with people in any epoch."""
    dest = out / "populated.tif"
    if dest.exists():
        return
    tmp = dest.with_suffix(".part.tif")
    srcs = [rasterio.open(work / f"populated_{e}.tif") for e in epochs]
    try:
        with rasterio.open(tmp, "w", **_profile(base, "uint8")) as ds:
            for r0, nr in _blocks(base["ny"]):
                win = Window(0, r0, base["nx"], nr)
                m = np.zeros((nr, base["nx"]), bool)
                for src in srcs:
                    m |= src.read(1, window=win) > 0
                ds.write(m.astype(np.uint8), 1, window=win)
    finally:
        for src in srcs:
            src.close()
    tmp.rename(dest)


def _populated(out: Path, win: Window) -> np.ndarray:
    with rasterio.open(out / "populated.tif") as ds:
        return ds.read(1, window=win) > 0


def _smod_pass(out: Path, work: Path, base: dict, epochs: list[int]) -> None:
    """The SMOD layers restricted to populated cells."""
    for e in epochs:
        dest = out / _file("smod", e)
        if dest.exists():
            continue
        src = work / _file("smod", e)
        tmp = dest.with_suffix(".part.tif")
        with (
            rasterio.open(src) as fin,
            rasterio.open(tmp, "w", **_profile(base, "uint8")) as fout,
        ):
            for r0, nr in _blocks(base["ny"]):
                win = Window(0, r0, base["nx"], nr)
                mask = _populated(out, win)
                fout.write(
                    np.where(mask, fin.read(1, window=win), 0).astype(np.uint8),
                    1,
                    window=win,
                )
        tmp.rename(dest)


def build(
    cache: Path,
    epochs: list[int] | None = None,
    keep_downloads: bool = False,
    keep_work: bool = False,
) -> Path:
    """Build (or finish) the world grid in ``<cache>/grid``; returns it."""
    epochs = sorted(epochs or EPOCHS)
    out = cache / SUBDIR
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    bases = [_epoch_pass(e, work, keep_downloads) for e in epochs]
    base = bases[0]
    _access_pass(work, base, keep_downloads)
    _koppen_pass(out, work, base, keep_downloads)
    _econ_pass(out, work, keep_downloads)
    _country_pass(out, work, base, keep_downloads)
    if not keep_downloads:
        shutil.rmtree(work / "downloads", ignore_errors=True)
    _populated_pass(out, work, base, epochs)
    numeric = _code_pass(out, work, base, epochs)
    _smod_pass(out, work, base, epochs)
    smod = {
        str(e): np.load(work / f"hist_{e}.npz")["smod"].tolist() for e in epochs
    }
    meta = {
        "version": 1,
        "base": base,
        "epochs": epochs,
        "weight_epoch": WEIGHT_EPOCH,
        "numeric": numeric,
        "smod": {"weights": smod},
        "koppen": json.loads((work / "koppen.json").read_text()),
        "sources": {
            "ghsl": "GHSL R2023A 30ss (POP, BUILT-S, BUILT-S NRES, BUILT-V, SMOD)",
            "access": "Nelson et al. 2019, travel time to cities 2015",
            "koppen": "Beck et al. 2023, Koppen-Geiger 1991-2020",
            "econ": {v: f["source"] for v, f in econ.FILES.items()},
            "country": COUNTRY_URL,
        },
    }
    (out / "meta.json").write_text(json.dumps(meta))
    if not keep_work:
        for p in work.glob("*.tif"):
            p.unlink()
    size = sum(p.stat().st_size for p in out.glob("*") if p.is_file())
    logger.info(
        f"ctx grid: built in {time.perf_counter() - t0:.0f}s, "
        f"{size / 1e6:.0f} MB in {out}"
    )
    return out


def add_layers(
    cache: Path, cells: pl.DataFrame, specs: dict[str, tuple], source: str
) -> None:
    """Add numeric layers to a built grid from per-cell values: *cells*
    has base-grid ``row`` and ``col`` (populated cells) and a column per
    variable in *specs* (``{var: (fine edges, units)}``). Each is coded
    like the grid's own (weighted by ``WEIGHT_EPOCH`` population) and
    written as ``<var>.tif``; ``meta.json`` gains its code table."""
    g = Grid.open(cache)
    if g is None:
        raise FileNotFoundError("no world grid: run foundata ctx grid first")
    b = g.meta["base"]
    rows = cells["row"].to_numpy().astype(np.int64)
    cols = cells["col"].to_numpy().astype(np.int64)
    lon = b["x0"] + (cols + 0.5) * b["dx"]
    lat = b["y0"] + (rows + 0.5) * b["dy"]
    e = nearest_epoch(WEIGHT_EPOCH, g.epochs)
    w = g.decode("pop_density", g.sample(_file("pop_density", e), lon, lat))
    w = np.nan_to_num(w * g.base.pixel_area_km2(rows))
    g.close()
    for var, (edges, units) in specs.items():
        t0 = time.perf_counter()
        fine = fine_index(cells[var].to_numpy().astype(np.float64), edges)
        hist = np.zeros(len(edges) - 1)
        _hist_add(hist, fine, w)
        lut, values, lower, upper = code_table(hist, edges)
        lut0 = np.concatenate([[0], lut]).astype(np.uint8)
        world = np.zeros((b["ny"], b["nx"]), np.uint8)
        world[rows, cols] = lut0[fine]
        dest = g.path / _file(var, None)
        tmp = dest.with_suffix(".part.tif")
        with rasterio.open(tmp, "w", **_profile(b, "uint8", 2)) as ds:
            for r0, nr in _blocks(b["ny"]):
                ds.write(
                    world[r0 : r0 + nr], 1, window=Window(0, r0, b["nx"], nr)
                )
        tmp.rename(dest)
        del world
        g.meta["numeric"][var] = {
            "epochs": None,
            "units": units,
            "source": source,
            "values": values.tolist(),
            "lower": lower.tolist(),
            "upper": upper.tolist(),
            "weights": {
                "static": np.bincount(
                    lut - 1, hist, minlength=len(values)
                ).tolist()
            },
        }
        logger.info(
            f"ctx grid {dest.name}: {dest.stat().st_size / 1e6:.1f} MB "
            f"in {time.perf_counter() - t0:.0f}s"
        )
    (g.path / "meta.json").write_text(json.dumps(g.meta))


# licence of each source family, for the package README
LICENCES = {
    "ghsl": ("GHSL R2023A, European Commission JRC", "CC BY 4.0"),
    "access": (
        "Nelson et al. 2019, doi:10.6084/m9.figshare.7638134",
        "CC BY 4.0",
    ),
    "koppen": (
        "Beck et al. 2023, doi:10.6084/m9.figshare.21789074",
        "CC BY 4.0",
    ),
    "gdp_pc": ("Kummu et al. 2025, zenodo 18429133", "CC BY 4.0"),
    "gini": ("Chrisendo et al. 2025, zenodo 16410778", "CC BY 4.0"),
    "country": ("Natural Earth v5.1.2 admin 0", "public domain"),
    "climate": (
        "WorldTensor (zenodo 19047618) annual ERA5 (Copernicus)",
        "CC BY 4.0 (ERA5; see the WorldTensor record)",
    ),
    "overture_places": (
        "Overture Maps places theme",
        "CDLA Permissive 2.0 (Foursquare records Apache 2.0)",
    ),
    "overture_streets": (
        "Overture Maps transportation theme (OpenStreetMap)",
        "ODbL 1.0",
    ),
    "worldtensor": (
        "WorldTensor (zenodo 19047618): ERA5, GHSL, GPW, Kummu, HDI, "
        "night lights, GMTED2010, Weiss et al. 2018",
        "per layer, see the WorldTensor record",
    ),
}
OVERTURE_STREETS = (
    "intersection_density",
    "dead_end_share",
    "street_km_",
    "dist_major_road_m",
)
COUNTRY_FILES = (
    "annual.parquet",
    "countries.parquet",
    "fuel.parquet",
    "vehicles.parquet",
    "manifest.json",
)
ATTRIBUTION = (
    "Contains data from OpenStreetMap © OpenStreetMap contributors (ODbL) "
    "and Overture Maps Foundation."
)


def _family(var: str, spec: dict) -> str:
    """The ``LICENCES`` key of numeric layer *var*."""
    if str(spec.get("source", "")).startswith("Overture"):
        streets = any(var.startswith(p) for p in OVERTURE_STREETS)
        return "overture_streets" if streets else "overture_places"
    return "access" if var.startswith("tt_") else "ghsl"


def _build_info() -> dict:
    """foundata version and git commit (best effort) for the README."""
    from importlib import metadata

    info = {"on": dt.date.today().isoformat()}
    try:
        info["foundata"] = metadata.version("foundata")
    except metadata.PackageNotFoundError:
        pass
    try:
        here = Path(__file__).parent
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=here,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=here,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        info["commit"] = commit + (
            " (with uncommitted changes)" if dirty else ""
        )
    except (OSError, subprocess.CalledProcessError):
        pass
    return info


def _readme(
    meta: dict,
    files: list[str],
    country: bool,
    info: dict,
    wt: dict | None = None,
) -> str:
    """The package README: layers, codes, sources, licences, rebuild."""
    b = meta["base"]
    eps = meta["epochs"]
    lines = [
        "# foundata context package",
        "",
        "The context foundata derives from a location and a time, for any "
        "coordinate on Earth, as used for training and generation: the "
        "world grid (`lctx_`, with the default weather), the country "
        "tables and the WorldTensor layers (`wt_`). The daily calendar and "
        "solar values (`dctx_`) are computed by foundata from the location "
        "and date; the weather is given, or defaults from `climate.tif`. "
        "Read with `foundata ctx lookup --cache <this folder> -- LON LAT "
        "DATE` or `foundata.ctx.context.at(..., cache=<this folder>)`.",
        "",
        "**`SCHEMA.md`** (and `schema.json`) lists every column: the "
        "context it depends on (survey, location, year, month, date), its "
        "units and feasible range, and how inference gets it (looked up "
        "here, computed, or given by the user with a default).",
        "",
        "- Built: " + ", ".join(f"{k} {v}" for k, v in info.items()),
        f"- Grid: EPSG:4326, {abs(b['dx']) * 3600:.0f}″ cells "
        f"({b['nx']} x {b['ny']}), origin ({b['x0']:.6f}, {b['y0']:.6f})",
        f"- Epochs: {', '.join(map(str, eps))} (a year between two epochs "
        "interpolates them; outside, the nearest)",
        "- Only populated cells (at least one person in some epoch, "
        "`populated.tif`) hold values; a lookup elsewhere takes the nearest "
        "populated cell.",
        "",
        "## Codes",
        "",
        "Each numeric layer is a 1-byte GeoTIFF (zstd) of codes 1-255, "
        "equal population-weighted world quantiles; 0 is no data. "
        "`meta.json` gives, per layer, each code's `lower` and `upper` bound "
        "and its representative `values` (the population-weighted mean "
        "inside it). Class layers (SMOD, Köppen, country, GDP and Gini "
        "regions) store ids decoded by `meta.json`, `countries.parquet` and "
        "`econ.parquet`.",
        "",
        "## Layers",
        "",
        "| Layer | Units | Epochs | Source | Licence |",
        "|---|---|---|---|---|",
    ]
    for var, spec in meta["numeric"].items():
        src, lic = LICENCES[_family(var, spec)]
        if spec.get("source"):
            # Overture: the release (densities and shares within the
            # radius; distances to the nearest, capped)
            src = spec["source"].split(",")[0]
        lines.append(
            f"| `{var}` | {spec.get('units', '')} | "
            f"{'yes' if spec['epochs'] else 'static'} | {src} | {lic} |"
        )
    for var, key, units, by_epoch in (
        ("smod", "ghsl", "class (GHSL degree of urbanisation)", "yes"),
        ("koppen", "koppen", "class (12 Köppen-Geiger classes)", "static"),
        (
            "econ_gdp_pc",
            "gdp_pc",
            "PPP 2017 int. $ by region and year",
            "yearly",
        ),
        ("econ_gini", "gini", "Gini by region and year", "yearly"),
        ("country", "country", "ISO 3166 alpha-3", "static"),
    ):
        src, lic = LICENCES[key]
        lines.append(f"| `{var}` | {units} | {by_epoch} | {src} | {lic} |")
    if "climate" in meta:
        c = meta["climate"]
        src, lic = LICENCES["climate"]
        lines.append(
            f"| `climate` | default `apparent_c` (C), `precip_mm` (mm/day), "
            f"{c['resolution_deg']} deg | {c['year']} | {src}; dew point "
            f"{c['dew_point']} | {lic} |"
        )
    if wt:
        src, lic = LICENCES["worldtensor"]
        lines += [
            "",
            "## WorldTensor layers (`worldtensor/`)",
            "",
            "The `wt_` columns: 0.25 degree layers (721 x 1440, rows south "
            "to north, columns from longitude 0 east), one compressed "
            "`.npz` per variable and year, listed in `manifest.json`. A "
            "lookup reads the location's cell in the nearest year here "
            "(`foundata.gridjoin.worldtensor.point_values`). Source: "
            f"{src}; licence: {lic}.",
            "",
            "| Layer | Units | Years |",
            "|---|---|---|",
        ]
        for var, e in wt.items():
            yrs = e["available"]
            span = (
                ("static" + (f" ({e['year']})" if e.get("year") else ""))
                if e["static"]
                else f"{min(yrs)}-{max(yrs)}"
                if len(yrs) > 1
                else str(yrs[0])
            )
            lines.append(f"| `wt_{var}` | {e.get('units') or ''} | {span} |")
    if country:
        lines += [
            "",
            "## Country tables (`country/`)",
            "",
            "Indicators by country and year (`annual.parquet`; sources in "
            "`manifest.json`): World Bank indicators and ILOSTAT (CC BY "
            "4.0), World Bank Global Fuel Prices (ODbL 1.0), WHO GHO "
            "registered vehicles (CC BY-NC-SA 3.0 IGO, non-commercial).",
        ]
    lines += [
        "",
        "## Licences and attribution",
        "",
        "Each layer keeps its source's licence (table above); this folder "
        "is a collection of them. It is kept for internal use and rebuilt "
        "with the foundata pipeline, not published. Models trained on it "
        "and outputs published from them must credit:",
        "",
        f"> {ATTRIBUTION}",
        "",
        "and cite the other sources above. Overture densities and shares "
        "count within 1 km of the cell centre; distances are to the nearest "
        "feature, capped at 5 km. The country table's fuel prices (World "
        "Bank Global Fuel Prices) are also ODbL: credit the World Bank when "
        "using `fuel_affordability`. The WHO data is non-commercial.",
        "",
        "## Rebuilding",
        "",
        "```bash",
        "foundata ctx grid --overture --workers 6   # about 1 h + 36 h",
        "foundata ctx climate                       # weather defaults",
        "foundata ctx worldtensor                   # wt_ layers 2000-2025",
        "foundata ctx build <locations> --country   # country tables",
        "foundata ctx export <dest> -e all",
        "```",
        "",
        "## Files",
        "",
        *[f"- `{f}`" for f in sorted(files)],
        "",
    ]
    return "\n".join(lines)


def export(
    cache: Path,
    dest: Path,
    epochs: list[int] | None = None,
    country: bool = True,
    worldtensor: bool = True,
) -> Path:
    """Copy the context package to *dest*: the grid, keeping only *epochs*
    (default: all) of the layers that change by epoch (a year outside the
    kept epochs takes the nearest one); with *country*, the country tables
    (``country/``) when built; with *worldtensor*, the cached WorldTensor
    layers (``worldtensor/``) for every year from the first kept epoch to
    the last (one epoch: its year). Writes the context schema
    (``SCHEMA.md``, ``schema.json``) and a ``README.md`` (layers, codes,
    sources, licences). Returns *dest*."""
    g = Grid.open(cache)
    if g is None:
        raise FileNotFoundError("no world grid: run foundata ctx grid")
    keep = sorted(epochs or g.epochs)
    missing = set(keep) - set(g.epochs)
    if missing:
        raise ValueError(f"epochs {sorted(missing)} not in the grid {g.epochs}")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    meta = json.loads(json.dumps(g.meta))
    meta["epochs"] = keep
    files = ["populated.tif", "koppen.tif", "country.tif", "countries.parquet"]
    files += ["econ.parquet", *[f"econ_{v}.tif" for v in ECON_VARIABLES]]
    for var, spec in meta["numeric"].items():
        if spec["epochs"] is None:
            files.append(_file(var, None))
        else:
            spec["epochs"] = keep
            spec["weights"] = {str(e): spec["weights"][str(e)] for e in keep}
            files += [_file(var, e) for e in keep]
    meta["smod"]["weights"] = {
        str(e): meta["smod"]["weights"][str(e)] for e in keep
    }
    files += [_file("smod", e) for e in keep]
    if "climate" in meta:
        files.append(meta["climate"]["file"])
    for f in files:
        shutil.copy2(g.path / f, dest / f)
    (dest / "meta.json").write_text(json.dumps(meta))
    files.append("meta.json")
    src = g.path.parent / "country"
    has_country = country and (src / "annual.parquet").exists()
    if has_country:
        (dest / "country").mkdir(exist_ok=True)
        for f in COUNTRY_FILES:
            if (src / f).exists():
                shutil.copy2(src / f, dest / "country" / f)
                files.append(f"country/{f}")
    wt_meta = None
    if worldtensor and (cache / "worldtensor" / "manifest.json").exists():
        years = list(range(keep[0], keep[-1] + 1))
        files += wt_mod.export(cache, dest, years)
        wt_meta = json.loads(
            (dest / "worldtensor" / "manifest.json").read_text()
        )
    files += schema.write(dest)
    (dest / "README.md").write_text(
        _readme(meta, files, has_country, _build_info(), wt_meta)
    )
    files.append("README.md")
    size = sum((dest / f).stat().st_size for f in files)
    logger.info(
        f"ctx grid: exported epochs {keep} to {dest}, {size / 1e6:.0f} MB"
    )
    return dest


# ---------------------------------------------------------------------------
# lookup
# ---------------------------------------------------------------------------


class Grid:
    """A built world grid: coordinates to ``lctx_`` values."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        b = self.meta["base"]
        self.base = raster.Raster(
            str(self.path / "populated.tif"),
            None,
            b["x0"],
            b["y0"],
            b["dx"],
            b["dy"],
            b["nx"],
            b["ny"],
            0,
        )
        self.epochs = self.meta["epochs"]
        self._ds: dict = {}
        self._econ = None
        self._countries = None

    @classmethod
    def open(cls, cache: Path) -> "Grid | None":
        """The grid in ``<cache>/grid``, or in *cache* itself (an exported
        package, ``export``); None if neither has one."""
        for path in (Path(cache), Path(cache) / SUBDIR):
            if (path / "meta.json").exists():
                return cls(path)
        return None

    def _open(self, name: str):
        if name not in self._ds:
            self._ds[name] = rasterio.open(self.path / name)
        return self._ds[name]

    def close(self) -> None:
        for ds in self._ds.values():
            ds.close()
        self._ds.clear()

    def sample(self, name: str, lon, lat) -> np.ndarray:
        """Pixel values of layer file *name* at (*lon*, *lat*) (0 outside),
        reading each tile once."""
        ds = self._open(name)
        lon = np.asarray(lon, float)
        lat = np.asarray(lat, float)
        t = ds.transform
        finite = np.isfinite(lon) & np.isfinite(lat)
        col = np.full(lon.shape, -1, np.int64)
        row = np.full(lon.shape, -1, np.int64)
        col[finite] = np.floor((lon[finite] - t.c) / t.a)
        row[finite] = np.floor((lat[finite] - t.f) / t.e)
        out = np.zeros(lon.shape, ds.dtypes[0])
        ok = (col >= 0) & (col < ds.width) & (row >= 0) & (row < ds.height)
        if not ok.any():
            return out
        bh, bw = ds.block_shapes[0]
        idx = np.flatnonzero(ok)
        tiles = (row[idx] // bh) * (ds.width // bw + 1) + col[idx] // bw
        order = np.argsort(tiles, kind="stable")
        idx, tiles = idx[order], tiles[order]
        bounds = np.flatnonzero(np.diff(tiles)) + 1
        for part in np.split(idx, bounds):
            r0 = int(row[part[0]] // bh) * bh
            c0 = int(col[part[0]] // bw) * bw
            win = Window(
                c0, r0, min(bw, ds.width - c0), min(bh, ds.height - r0)
            )
            block = ds.read(1, window=win)
            out[part] = block[row[part] - r0, col[part] - c0]
        return out

    def cells(self, lon, lat) -> tuple[np.ndarray, np.ndarray]:
        """Centres of the populated cells holding, or nearest to, each
        coordinate (NaN where none is within the largest search window,
        or for a NaN coordinate)."""
        lon = np.asarray(lon, float)
        lat = np.asarray(lat, float)
        b = self.base
        col = b.col(lon)
        row = b.row(lat)
        clon = b.x0 + (col + 0.5) * b.dx
        clat = b.y0 + (row + 0.5) * b.dy
        finite = np.isfinite(lon) & np.isfinite(lat)
        pop = np.zeros(lon.shape, bool)
        pop[finite] = (
            self.sample("populated.tif", clon[finite], clat[finite]) > 0
        )
        clon = np.where(finite, clon, np.nan)
        clat = np.where(finite, clat, np.nan)
        ds = self._open("populated.tif")
        for i in np.flatnonzero(finite & ~pop):
            r, c = int(row[i]), int(col[i])
            found = False
            for px in SEARCH_PX:
                r0, c0 = r - px, c - px
                n = 2 * px + 1
                win = np.zeros((n, n), np.uint8)
                a0, b0 = max(c0, 0), max(r0, 0)
                a1, b1 = min(c0 + n, b.nx), min(r0 + n, b.ny)
                if a1 > a0 and b1 > b0:
                    win[b0 - r0 : b1 - r0, a0 - c0 : a1 - c0] = ds.read(
                        1, window=Window(a0, b0, a1 - a0, b1 - b0)
                    )
                if not win.any():
                    continue
                dr, dc = np.mgrid[-px : px + 1, -px : px + 1]
                d = (dc * np.cos(np.radians(lat[i]))) ** 2 + dr**2
                k = int(np.argmin(np.where(win > 0, d, np.inf)))
                rr, cc = divmod(k, n)
                clon[i] = b.x0 + (c0 + cc + 0.5) * b.dx
                clat[i] = b.y0 + (r0 + rr + 0.5) * b.dy
                found = True
                break
            if not found:
                clon[i] = clat[i] = np.nan
        return clon, clat

    def decode(self, var: str, codes: np.ndarray) -> np.ndarray:
        values = np.concatenate([[np.nan], self.meta["numeric"][var]["values"]])
        return values[codes.astype(np.int64)]

    def numeric(self, var: str, lon, lat, years) -> np.ndarray:
        """*var* at cell centres for each year (interpolated between
        epochs; a value missing in one epoch takes the other's)."""
        spec = self.meta["numeric"][var]
        lon = np.asarray(lon, float)
        if spec["epochs"] is None:
            return self.decode(var, self.sample(_file(var, None), lon, lat))
        years = np.asarray(years)
        out = np.full(lon.shape, np.nan)
        cache: dict = {}

        def at(e):
            if e not in cache:
                cache[e] = self.decode(
                    var, self.sample(_file(var, e), lon, lat)
                )
            return cache[e]

        for y in np.unique(years):
            sel = years == y
            lo, hi, t = nearest_epochs(int(y), self.epochs)
            a, b = at(lo)[sel], at(hi)[sel]
            a2 = np.where(np.isnan(a), b, a)
            b2 = np.where(np.isnan(b), a, b)
            out[sel] = (1 - t) * a2 + t * b2
        return out

    def smod(self, lon, lat, years) -> np.ndarray:
        years = np.asarray(years)
        out = np.zeros(np.shape(lon), np.uint8)
        for y in np.unique(years):
            sel = years == y
            e = nearest_epoch(int(y), self.epochs)
            out[sel] = self.sample(
                _file("smod", e), np.asarray(lon)[sel], np.asarray(lat)[sel]
            )
        return out

    def econ(self, var: str, lon, lat, years) -> np.ndarray:
        if self._econ is None:
            self._econ = pl.read_parquet(self.path / "econ.parquet")
        t = self._econ.filter(pl.col("var") == var)
        region = self.sample(f"econ_{var}.tif", lon, lat).astype(np.int64)
        lo, hi = t["year"].min(), t["year"].max()
        y = np.clip(np.asarray(years, np.int64), lo, hi)
        n_years = hi - lo + 1
        values = t.sort("region", "year")["value"].to_numpy()
        out = np.full(region.shape, np.nan)
        ok = region > 0
        out[ok] = values[(region[ok] - 1) * n_years + (y[ok] - lo)]
        return out

    def country(self, lon, lat) -> np.ndarray:
        """ISO 3166 alpha-3 code at each coordinate (None outside)."""
        if self._countries is None:
            self._countries = np.concatenate(
                [
                    [None],
                    pl.read_parquet(self.path / "countries.parquet")
                    .sort("id")["iso3"]
                    .to_numpy(),
                ]
            )
        return self._countries[
            self.sample("country.tif", lon, lat).astype(np.int64)
        ]

    def values(self, lon, lat, years) -> pl.DataFrame:
        """The ``lctx_`` columns at cell centres (*lon*, *lat*) per year."""
        lon = np.asarray(lon, float)
        lat = np.asarray(lat, float)
        years = np.broadcast_to(np.asarray(years), lon.shape)
        cols = {
            LPREFIX + v: self.numeric(v, lon, lat, years).astype(np.float32)
            for v in self.meta["numeric"]
        }
        smod = self.smod(lon, lat, years)
        cols[LPREFIX + "smod"] = [urban.SMOD.get(int(c)) for c in smod]
        cols[LPREFIX + "smod_l1"] = [urban.L1.get(int(c)) for c in smod]
        k = self.sample("koppen.tif", lon, lat).astype(np.int64)
        names = [None] + koppen.CODES
        cols[LPREFIX + "koppen"] = [
            None if c == 0 else koppen.merged(names[c]) for c in k
        ]
        cols[LPREFIX + "koppen_main"] = [
            None if c == 0 else names[c][0] for c in k
        ]
        for var in ECON_VARIABLES:
            cols[LPREFIX + var] = self.econ(var, lon, lat, years).astype(
                np.float32
            )
        return pl.DataFrame(
            cols,
            schema_overrides={
                c: pl.String
                for c in cols
                if c.endswith(("smod", "smod_l1", "koppen", "koppen_main"))
            },
        ).with_columns(pl.col(pl.Float32).fill_nan(None))


def lookup(lon, lat, year, cache: Path | None = None) -> pl.DataFrame:
    """The ``lctx_`` values for coordinates in a year (the nearest
    populated cell's), with ``cell_lon``, ``cell_lat`` and ``iso3``."""
    from foundata.ctx import DEFAULT_CACHE

    g = Grid.open(Path(cache or DEFAULT_CACHE).expanduser())
    if g is None:
        raise FileNotFoundError("no world grid: run foundata ctx grid")
    lon = np.atleast_1d(np.asarray(lon, float))
    lat = np.atleast_1d(np.asarray(lat, float))
    clon, clat = g.cells(lon, lat)
    out = pl.DataFrame(
        {
            "lon": lon,
            "lat": lat,
            "cell_lon": clon,
            "cell_lat": clat,
            "iso3": g.country(clon, clat),
        }
    )
    out = pl.concat([out, g.values(clon, clat, year)], how="horizontal")
    g.close()
    return out


# ---------------------------------------------------------------------------
# training join
# ---------------------------------------------------------------------------


def household_draw(hid) -> float:
    """A uniform number in [0, 1) fixed by the household id."""
    return zlib.crc32(f"foundata-grid:{hid}".encode()) / 2**32


def zone_cells(g: Grid, zones: zones_mod.Zones, i: int):
    """Rows and columns (base grid) of the populated cells whose centres
    lie inside polygon zone *i*; empty for a point, or a zone holding
    none (these take their point's cell, ``Grid.cells``)."""
    rows, cols = raster.zone_pixels(g.base, zones, i)
    if rows.size > 1:
        lon = g.base.x0 + (cols + 0.5) * g.base.dx
        lat = g.base.y0 + (rows + 0.5) * g.base.dy
        keep = g.sample("populated.tif", lon, lat) > 0
        if keep.any():
            return rows[keep], cols[keep]
    return np.array([], np.int64), np.array([], np.int64)


def home_cells(
    g: Grid, homes: pl.DataFrame, locations: pl.DataFrame
) -> pl.DataFrame:
    """For each (``hid``, ``hh_location``, ``year``) of *homes*, the centre
    of its cell (``cell_lon``, ``cell_lat``; see the module docstring)."""
    used = locations.filter(
        pl.col("location_id").is_in(homes["hh_location"].unique().implode())
    )
    zones = zones_mod.from_table(used.to_arrow())
    index = {int(k): i for i, k in enumerate(used["location_id"])}
    b = g.base
    # each zone's populated cells; points (and zones holding none) take
    # their point's cell, looked up together
    cells: dict[int, tuple] = {}
    single = []
    for i in np.flatnonzero(zones.located):
        rows, cols = (
            zone_cells(g, zones, i)
            if not zones.is_point[i]
            else (np.array([], np.int64),) * 2
        )
        if rows.size:
            cells[i] = (rows, cols)
        else:
            single.append(i)
    if single:
        single = np.array(single)
        clon, clat = g.cells(zones.lon[single], zones.lat[single])
        for i, x, y in zip(single.tolist(), clon, clat):
            if np.isfinite(x):
                cells[i] = (b.row(np.array([y])), b.col(np.array([x])))
    out_lon = np.full(homes.height, np.nan)
    out_lat = np.full(homes.height, np.nan)
    homes = homes.with_row_index("_row")
    for (loc,), part in homes.group_by(["hh_location"]):
        i = index.get(int(loc))
        if i not in cells:
            continue
        rows, cols = cells[i]
        clon = b.x0 + (cols + 0.5) * b.dx
        clat = b.y0 + (rows + 0.5) * b.dy
        if rows.size == 1:
            out_lon[part["_row"].to_numpy()] = clon[0]
            out_lat[part["_row"].to_numpy()] = clat[0]
            continue
        area = b.pixel_area_km2(rows)
        for (year,), p in part.group_by(["year"]):
            e = nearest_epoch(int(year), g.epochs)
            w = g.decode(
                "pop_density", g.sample(_file("pop_density", e), clon, clat)
            )
            w = np.nan_to_num(w * area)
            if w.sum() <= 0:
                w = np.ones(w.size)
            cdf = np.cumsum(w) / w.sum()
            u = np.array([household_draw(h) for h in p["hid"]])
            k = np.minimum(np.searchsorted(cdf, u, side="right"), w.size - 1)
            out_lon[p["_row"].to_numpy()] = clon[k]
            out_lat[p["_row"].to_numpy()] = clat[k]
    return homes.drop("_row").with_columns(
        cell_lon=pl.Series(out_lon), cell_lat=pl.Series(out_lat)
    )


def to_attributes(
    attributes: pl.DataFrame, locations: pl.DataFrame, cache: Path
) -> pl.DataFrame:
    """*attributes* with the grid's ``lctx_`` columns at each household's
    cell (null without a home location or a built grid)."""
    g = Grid.open(cache)
    names = value_columns(g.meta if g is not None else None)
    attributes = attributes.drop([c for c in names if c in attributes.columns])
    strings = {
        LPREFIX + c for c in ("smod", "smod_l1", "koppen", "koppen_main")
    }
    if g is None:
        logger.warning(
            "ctx grid: not built (foundata ctx grid); lctx_ grid columns are null"
        )
        return attributes.with_columns(
            [
                pl.lit(None, pl.String if c in strings else pl.Float32).alias(c)
                for c in names
            ]
        )
    t0 = time.perf_counter()
    homes = (
        attributes.select("hid", "hh_location", "year").unique().drop_nulls()
    )
    cells = home_cells(g, homes, locations)
    located = cells.filter(pl.col("cell_lon").is_not_nan())
    values = g.values(
        located["cell_lon"].to_numpy(),
        located["cell_lat"].to_numpy(),
        located["year"].to_numpy(),
    )
    g.close()
    table = pl.concat(
        [located.select("hid", "hh_location", "year"), values], how="horizontal"
    )
    logger.info(
        f"ctx grid: {located.height} households and years in {time.perf_counter() - t0:.0f}s"
    )
    out = attributes.join(
        table,
        on=["hid", "hh_location", "year"],
        how="left",
        maintain_order="left",
    )
    n = out.filter(
        pl.col("hh_location").is_not_null()
        & pl.col(LPREFIX + "pop_density").is_null()
    ).height
    if n:
        logger.warning(f"ctx grid: {n} rows with a home but no grid values")
    return out


# ---------------------------------------------------------------------------
# world ranges and shares
# ---------------------------------------------------------------------------


def world_samples(cache: Path, years: list[int]) -> dict:
    """Per numeric ``lctx_`` grid column, its codes' representative values
    and world weights (pooled over *years*, each taking its nearest
    epoch), as ``bins.World`` tuples."""
    g = Grid.open(cache)
    if g is None:
        return {}
    out = {}
    for var, spec in g.meta["numeric"].items():
        if spec["epochs"] is None:
            w = np.array(spec["weights"]["static"])
        else:
            w = sum(
                np.array(spec["weights"][str(nearest_epoch(y, g.epochs))])
                for y in years
            )
        values = np.array(spec["values"])
        keep = w > 0
        out[LPREFIX + var] = (
            values[keep],
            w[keep],
            {
                "weight": "population",
                "years": [min(years), max(years)],
                "source": "foundata world grid",
            },
        )
    for var in ECON_VARIABLES:
        t = pl.read_parquet(g.path / "econ.parquet").filter(
            pl.col("var") == var
        )
        lo, hi = t["year"].min(), t["year"].max()
        ys = [min(max(y, lo), hi) for y in years]
        d = t.filter(pl.col("year").is_in(ys) & pl.col("value").is_not_null())
        if d.height:
            out[LPREFIX + var] = (
                d["value"].to_numpy().astype(np.float64),
                d["population"].to_numpy().astype(np.float64),
                {
                    "weight": "population 2020",
                    "years": [min(years), max(years)],
                    "source": econ.FILES[var]["source"],
                },
            )
    return out


def world_categories(
    cache: Path, years: list[int]
) -> dict[str, dict[str, float]]:
    """World population shares of the grid's categories (SMOD over
    *years*' nearest epochs, Köppen), for ``bins.category_coverage``."""
    g = Grid.open(cache)
    if g is None:
        return {}
    out: dict[str, dict[str, float]] = {}
    if years:
        w = sum(
            np.array(g.meta["smod"]["weights"][str(nearest_epoch(y, g.epochs))])
            for y in years
        )
        tot = w.sum()
        if tot > 0:
            l2: dict[str, float] = {}
            l1: dict[str, float] = {}
            for code, name in urban.SMOD.items():
                l2[name] = l2.get(name, 0.0) + w[code] / tot
                l1[urban.L1[code]] = l1.get(urban.L1[code], 0.0) + w[code] / tot
            out[LPREFIX + "smod"] = l2
            out[LPREFIX + "smod_l1"] = l1
    kw = np.array(g.meta["koppen"]["weights"])
    if kw.sum() > 0:
        cls: dict[str, float] = {}
        main: dict[str, float] = {}
        for code, share in zip(koppen.CODES, kw / kw.sum()):
            cls[koppen.merged(code)] = cls.get(koppen.merged(code), 0.0) + share
            main[code[0]] = main.get(code[0], 0.0) + share
        out[LPREFIX + "koppen"] = cls
        out[LPREFIX + "koppen_main"] = main
    return out
