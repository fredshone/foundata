"""Default weather for generation: the year's typical ``dctx_`` weather at
any coordinate, from WorldTensor's annual ERA5 layers (see docs/ctx.md).

``build`` writes ``<cache>/grid/climate.tif``: two float32 bands on
WorldTensor's 0.25 degree grid (rolled to -180..180, north first),

- ``apparent_c``: Steadman's apparent temperature from the year's mean
  2 m temperature (``t2m_mean``), wind (the magnitude of the mean 10 m
  components, ``u10_mean`` and ``v10_mean``) and a dew point estimated
  as ``d2m_min + DEW_STD * d2m_std`` (WorldTensor has no mean dew
  point; against ERA5-Land at the training zones this gives a bias of
  +0.1 C and a mean error of 0.6 C);
- ``precip_mm``: mean daily precipitation, ``tp_sum / 12`` (the sum of
  12 monthly means of daily totals) in mm,

and records it in the grid's ``meta.json`` under ``climate``. These are
the same kind of values as the training rows with yearly weather
(``dctx_weather_time_res = "year"``: ERA5-Land monthly means averaged
over the year), so a default is one the model has seen. There is no snow
default (yearly rows have none either). Nothing is downloaded: the
WorldTensor files are already on disk for the ``wt_`` columns.
"""

import json
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr
from loguru import logger
from rasterio.transform import Affine

from foundata.ctx import DEFAULT_CACHE
from foundata.ctx import grid as grid_mod
from foundata.ctx.era5 import apparent_temperature
from foundata.gridjoin import DEFAULT_WORLD

YEAR = 2025
FOLDER = "worldtensor_climate/climate"
DEW_STD = 1.5  # dew point = d2m_min + DEW_STD * d2m_std
FILE = "climate.tif"
BANDS = ["apparent_c", "precip_mm"]
RES = 0.25
SOURCE = (
    "WorldTensor (zenodo 19047618) annual ERA5: t2m_mean, d2m_min, "
    "d2m_std, u10_mean, v10_mean, tp_sum"
)


def _read(world: Path, var: str, year: int) -> np.ndarray:
    """A WorldTensor annual layer as (lat, lon), north first and
    longitude from -180."""
    with xr.open_dataset(world / FOLDER / var / f"{year}.nc") as ds:
        da = ds[list(ds.data_vars)[0]].isel(time=0)
        lat = da["lat"].values
        lon = da["lon"].values
        a = da.values.astype(np.float64)
    if lat[0] < lat[-1]:
        a = a[::-1]
    if lon.max() > 180:
        a = np.roll(a, -int(np.searchsorted(lon, 180.0)), axis=1)
    return a


def compute(world: Path, year: int = YEAR) -> dict[str, np.ndarray]:
    """``apparent_c`` and ``precip_mm`` (lat, lon) for *year*."""
    t = _read(world, "t2m_mean", year) - 273.15
    dew = (
        _read(world, "d2m_min", year)
        + DEW_STD * _read(world, "d2m_std", year)
        - 273.15
    )
    dew = np.minimum(dew, t)  # a dew point above the temperature is noise
    wind = np.hypot(
        _read(world, "u10_mean", year), _read(world, "v10_mean", year)
    )
    precip = _read(world, "tp_sum", year) / 12 * 1000
    return {
        "apparent_c": apparent_temperature(t, dew, wind),
        "precip_mm": np.maximum(precip, 0.0),
    }


def build(cache: Path, world: Path = DEFAULT_WORLD, year: int = YEAR) -> Path:
    """Write ``climate.tif`` into the world grid and record it in its
    ``meta.json``. Returns the file."""
    g = grid_mod.Grid.open(cache)
    if g is None:
        raise FileNotFoundError("no world grid: run foundata ctx grid first")
    layers = compute(Path(world), year)
    ny, nx = layers["apparent_c"].shape
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "count": len(BANDS),
        "width": nx,
        "height": ny,
        "crs": "EPSG:4326",
        # cell centres at -180 + k * RES and 90 - k * RES
        "transform": Affine(RES, 0, -180 - RES / 2, 0, -RES, 90 + RES / 2),
        "compress": "zstd",
        "predictor": 3,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }
    path = g.path / FILE
    with rasterio.open(path, "w", **profile) as ds:
        for i, b in enumerate(BANDS, start=1):
            ds.write(layers[b].astype(np.float32), i)
            ds.set_band_description(i, b)
    meta = json.loads((g.path / "meta.json").read_text())
    meta["climate"] = {
        "file": FILE,
        "year": year,
        "bands": BANDS,
        "units": {"apparent_c": "C", "precip_mm": "mm/day"},
        "resolution_deg": RES,
        "dew_point": f"d2m_min + {DEW_STD} * d2m_std",
        "source": SOURCE,
    }
    (g.path / "meta.json").write_text(json.dumps(meta))
    g.close()
    logger.info(
        f"ctx climate: {year} defaults in {path}, "
        f"{path.stat().st_size / 1e6:.1f} MB"
    )
    return path


def normal(
    lon, lat, cache: Path | None = None, g: grid_mod.Grid | None = None
) -> dict[str, np.ndarray] | None:
    """The default ``apparent_c`` and ``precip_mm`` at each (*lon*, *lat*)
    (the 0.25 degree cell holding it), or None without a climate layer."""
    own = g is None
    g = g or grid_mod.Grid.open(cache or DEFAULT_CACHE)
    if g is None or "climate" not in g.meta:
        return None
    lon = np.atleast_1d(np.asarray(lon, dtype=np.float64))
    lat = np.atleast_1d(np.asarray(lat, dtype=np.float64))
    with rasterio.open(g.path / g.meta["climate"]["file"]) as ds:
        data = ds.read()
    if own:
        g.close()
    nx, ny = data.shape[2], data.shape[1]
    col = np.round((((lon + 180) % 360) / RES)).astype(np.int64) % nx
    row = np.clip(np.round((90 - lat) / RES).astype(np.int64), 0, ny - 1)
    return {
        b: data[i, row, col].astype(np.float64) for i, b in enumerate(BANDS)
    }
