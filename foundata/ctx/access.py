"""Travel time to cities by size, a source for the world grid (``grid``).

**Data.** Nelson et al. (2019), travel time to cities in 2015 at 30 arc
seconds, minutes (figshare doi:10.6084/m9.figshare.7638134, CC BY 4.0;
about 1.8 GB). Its layers are bands of city size; the grid uses:

- ``tt_city_1m``: cities of 1 million or more (the nearer of layers 1,
  5-50 million, and 2, 1-5 million).
- ``tt_city_50k``: cities of 50,000 or more (layer 11).
- ``tt_town_5k``: urban areas of 5,000 or more (layer 12).

It replaces ``wt_travel_time_to_cities`` (Weiss et al. 2018 at 0.25°).
"""

import numpy as np

SUBDIR = "access"
FILES = {
    1: "https://ndownloader.figshare.com/files/14189804",
    2: "https://ndownloader.figshare.com/files/14189807",
    11: "https://ndownloader.figshare.com/files/14189849",
    12: "https://ndownloader.figshare.com/files/14189852",
}
NODATA = 65535
VARIABLES = {"tt_city_1m": [1, 2], "tt_city_50k": [11], "tt_town_5k": [12]}
EDGES = np.concatenate([[-np.inf, 0.0], np.geomspace(0.5, 1e5, 2000)])


def _combine(blocks: list[np.ndarray]) -> np.ndarray:
    return blocks[0] if len(blocks) == 1 else np.fmin.reduce(blocks)
