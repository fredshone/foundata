"""Attach WorldTensor's gridded data to locations, and from them to
households, by cell index on its regular 0.25 degree grid. See
docs/gridjoin.md."""

from pathlib import Path

DEFAULT_WORLD = Path.home() / "Data" / "foundata" / "WORLD"
# the layers are cached in the ctx cache (worldtensor/), with the world
# grid, so the context package holds them
DEFAULT_CACHE = Path.home() / "Data" / "foundata" / "cache" / "ctx"

from foundata.gridjoin import join, worldtensor  # noqa: E402
