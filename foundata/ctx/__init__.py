"""Conditional variables (``lctx_`` columns) on each household's home and
diary day, joined after sources are combined.

- ``day``: calendar and solar conditions, computed on the fly.
- ``ghsl``: population density and built-up share from GHSL, read from
  an extract cache that ``foundata ctx build`` fills (``raster``).
- ``urban``: GHSL built volume, non-residential share and SMOD class,
  same cache.
- ``access``: travel time to cities by size (Nelson et al. 2019), same
  cache.
- ``overture``: street network and points of interest (Overture Maps),
  same cache (``foundata ctx build --overture``).
- ``koppen``: Köppen-Geiger climate class (Beck et al. 2023), same cache.
- ``econ``: subnational GDP per capita and Gini (Kummu group), same
  cache.
- ``country``: country indicators (fuel prices, motorisation, labour),
  same cache.
- ``era5``: ERA5-Land weather on the diary day (or month, or year), from
  the same cache (``foundata ctx build --era5``).
"""

from pathlib import Path

LPREFIX = "lctx_"  # location context: from a coordinate (and year)
DPREFIX = "dctx_"  # daily context: given for a day (weather, calendar)
DEFAULT_CACHE = Path.home() / "Data" / "foundata" / "cache" / "ctx"

from foundata.ctx import (  # noqa: E402
    access,
    context,
    country,
    day,
    econ,
    era5,
    ghsl,
    grid,
    koppen,
    overture,
    raster,
    urban,
)
