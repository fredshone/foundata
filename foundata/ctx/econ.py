"""Subnational GDP per capita and income inequality, sources for the
world grid (``grid``).

**Data.** Two annual 5 arc-minute grids from Matti Kummu's group (Aalto
University), both CC BY 4.0, each a multiband GeoTIFF with one band per
year (about 210 MB):

- ``gdp_pc``: GDP per capita, PPP (constant 2017 international dollars)
  by admin-2 unit, 1990-2024. Kummu, Kosonen & Sayyar (2025), Sci Data
  12, 178 (zenodo 18429133, the March 2026 version).
- ``gini``: Gini coefficient of disposable income (SWIID-based) by
  admin-1 unit, 1990-2023. Chrisendo et al. (2025), Nature
  Sustainability (zenodo 16410778, v3).

They replace ``wt_gdp_per_capita`` and ``wt_gini`` (the same group's
earlier data on WorldTensor's 0.25 degree grid). A year outside a grid's
years takes its nearest year.
"""

SUBDIR = "econ"
ZENODO = "https://zenodo.org/api/records/{record}/files/{key}/content"
FILES = {
    "gdp_pc": {
        "record": 18429133,
        "key": "rast_adm2_gdp_perCapita_1990_2024.tif",
        "years": (1990, 2024),
        "source": "Kummu et al. 2025",
    },
    "gini": {
        "record": 16410778,
        "key": "rast_adm1_gini_disp_1990_2023.tif",
        "years": (1990, 2023),
        "source": "Chrisendo et al. 2025",
    },
}
# 5' cells (about 9 km) searched around a cell with no value
NEAREST_PX = 3
