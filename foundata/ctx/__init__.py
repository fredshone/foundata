"""Conditional variables: ``lctx_`` (location context, from a coordinate
and year) and ``dctx_`` (daily context: calendar, daylight, weather),
joined after sources are combined (see docs/ctx.md).

- ``grid``: the world grid (GHSL, travel time, Köppen, GDP, Gini,
  country, Overture layers) that ``foundata ctx grid`` builds; training
  joins and generation lookups read it, with no downloads.
- ``climate``: default weather for generation (WorldTensor annual ERA5),
  a layer of the grid (``foundata ctx climate``).
- ``context``: every ``lctx_`` and ``dctx_`` value at a coordinate and
  day, for generation.
- ``day``: calendar and solar conditions, computed on the fly.
- ``era5``: ERA5-Land weather on the diary day (or month, or year), from
  an extract cache (``foundata ctx build --era5``).
- ``overture``: streets and places (Overture Maps), on the grid or per
  home zone.
- ``country``: country indicators (fuel prices, motorisation, labour).
- ``ghsl``, ``urban``, ``access``, ``koppen``, ``econ``: source
  definitions the grid build uses; ``raster``: raster helpers.
"""

from pathlib import Path

LPREFIX = "lctx_"  # location context: from a coordinate (and year)
DPREFIX = "dctx_"  # daily context: given for a day (weather, calendar)
DEFAULT_CACHE = Path.home() / "Data" / "foundata" / "cache" / "ctx"

from foundata.ctx import (  # noqa: E402
    access,
    climate,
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
    schema,
    urban,
)
