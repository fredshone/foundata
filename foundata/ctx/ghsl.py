"""GHSL R2023A sources for the world grid (``grid``), and the download
helpers the ``ctx`` builders share.

POP (people per pixel) and BUILT-S (m^2 of built-up surface per pixel)
at 30 arc seconds (EPSG:4326), epochs 1975-2030 every 5 years, from the
JRC (CC BY 4.0). POP's grid starts one pixel further west than the other
products' (see ``raster.Raster.offset_to``). The grid derives:

- ``pop_density``: people per km^2 of each pixel.
- ``built_share``: built-up surface per unit of land area (0-1).
"""

import os
import time
import zipfile
from pathlib import Path

import requests
from loguru import logger

from foundata.ctx import raster

EPOCHS = list(range(1975, 2031, 5))
BASE = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL"
PRODUCTS = {
    "pop": "GHS_POP_GLOBE_R2023A/GHS_POP_E{e}_GLOBE_R2023A_4326_30ss/V1-0/"
    "GHS_POP_E{e}_GLOBE_R2023A_4326_30ss_V1_0",
    "built_s": "GHS_BUILT_S_GLOBE_R2023A/GHS_BUILT_S_E{e}_GLOBE_R2023A_4326_30ss"
    "/V1-0/GHS_BUILT_S_E{e}_GLOBE_R2023A_4326_30ss_V1_0",
}
# fine histogram edges (the grid's codes are built on them)
EDGES = {
    "pop_density": raster.log_edges(1e-3, 1e6),
    "built_share": raster.log_edges(1e-6, 1.0),
}
SUBDIR = "ghsl"


def _download(url: str, dest: Path) -> Path:
    """*url* saved to *dest* (kept if it exists)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    tmp = dest.with_suffix(".part")
    t0 = time.perf_counter()
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    os.replace(tmp, dest)
    logger.info(
        f"ctx: downloaded {dest.name} ({dest.stat().st_size / 1e6:.0f} MB) "
        f"in {time.perf_counter() - t0:.0f}s"
    )
    return dest


def _unzip_tif(zip_path: Path, stem: str) -> Path:
    """The GeoTIFF in *zip_path*, unpacked next to it (reading it inside
    the deflated zip is slow for windows)."""
    name = f"{stem.rsplit('/', 1)[-1]}.tif"
    tif = zip_path.with_name(name)
    if not tif.exists():
        with zipfile.ZipFile(zip_path) as z:
            z.extract(name, zip_path.parent)
    return tif
