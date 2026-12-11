"""GHSL R2023A urban-form sources for the world grid (``grid``).

At 30 arc seconds (EPSG:4326, on POP's grid to within a pixel), per
epoch: BUILT-S NRES (non-residential built-up surface), BUILT-V (m^3 of
building) and SMOD (Degree of Urbanisation, level 2). The grid derives:

- ``built_volume``: m^3 of building per m^2 of land.
- ``nonres_share``: non-residential share of the built-up surface (null
  for a cell with none).
- ``smod`` (level-2 class) and ``smod_l1`` (``L1``).
"""

from foundata.ctx import ghsl, raster

SUBDIR = "urban"
PRODUCTS = {
    "pop": ghsl.PRODUCTS["pop"],
    "built_s": ghsl.PRODUCTS["built_s"],
    "built_s_nres": "GHS_BUILT_S_GLOBE_R2023A/GHS_BUILT_S_NRES_E{e}_GLOBE_"
    "R2023A_4326_30ss/V1-0/GHS_BUILT_S_NRES_E{e}_GLOBE_R2023A_4326_30ss_V1_0",
    "built_v": "GHS_BUILT_V_GLOBE_R2023A/GHS_BUILT_V_E{e}_GLOBE_R2023A_4326"
    "_30ss/V1-0/GHS_BUILT_V_E{e}_GLOBE_R2023A_4326_30ss_V1_0",
    "smod": "GHS_SMOD_GLOBE_R2023A/GHS_SMOD_E{e}_GLOBE_R2023A_4326_30ss/V2-0/"
    "GHS_SMOD_E{e}_GLOBE_R2023A_4326_30ss_V2_0",
}
NUMERIC = ["built_volume", "nonres_share"]
EDGES = {"built_volume": raster.log_edges(1e-6, 1e3)}
SMOD = {
    30: "urban_centre",
    23: "dense_urban_cluster",
    22: "semi_dense_urban_cluster",
    21: "suburban",
    13: "rural_cluster",
    12: "low_density_rural",
    11: "very_low_density_rural",
    10: "water",
}
L1 = {30: "urban_centre", 23: "urban_cluster", 22: "urban_cluster"}
L1 |= {21: "urban_cluster", 13: "rural", 12: "rural", 11: "rural"}
L1 |= {10: "rural"}
L1_CLASSES = ["urban_centre", "urban_cluster", "rural"]
