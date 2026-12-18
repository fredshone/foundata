# Context schema

Every attribute column: the context it depends on and how inference gets it for a new location and time. Generated from `configs/core/template.yaml` by `foundata ctx schema`; do not edit.

**Context** (yes/no each): **S**urvey (from the travel survey), **L**ocation, **Y**ear, **M**onth, **D**ate. Weather is L and D; population density L and Y; age S only.

**Inference**:

- `input`: Given by the user: it describes the person or household.
- `query`: Taken from the query: its location or date.
- `lookup`: Read from the context package at the location (and year or month); no downloads.
- `compute`: Computed from the location and date by foundata code.
- `input_or_default`: Given by the user; if not, a default from the context package.
- `none`: Not a condition of the model.

**Range**: the feasible values of any input (numbers), or the categories. Binned columns' end bins reach to it (`bins.json`).

## Survey

| Column | S | L | Y | M | D | Units | Range | Inference | At inference |
|---|---|---|---|---|---|---|---|---|---|
| `hid` | yes |  |  |  |  |  | 0 or more | none | An id, not a condition. |
| `pid` | yes |  |  |  |  |  | 0 or more | none | An id, not a condition. |
| `age` | yes |  |  |  |  | years | 0 to 120 | input |  |
| `hh_size` | yes |  |  |  |  | persons | 1 to 100 | input |  |
| `hh_income` | yes |  |  |  |  | EUR/year | 0 or more | input |  |
| `sex` | yes |  |  |  |  |  | male, female, other, unknown | input |  |
| `dwelling` | yes |  |  |  |  |  | house, flat, other, unknown | input |  |
| `ownership` | yes |  |  |  |  |  | owned, rented, other, unknown | input |  |
| `vehicles` | yes |  |  |  |  | vehicles | 0 to 100 | input |  |
| `hh_adults` | yes |  |  |  |  | persons | 0 to 100 | input |  |
| `hh_children` | yes |  |  |  |  | persons | 0 to 100 | input |  |
| `veh_per_adult` | yes |  |  |  |  |  | 0, 0-1, 1+, unknown | input |  |
| `disability` | yes |  |  |  |  |  | yes, no, unknown | input |  |
| `education` | yes |  |  |  |  |  | some, none, school, high-school, degree, unknown, void | input |  |
| `can_wfh` | yes |  |  |  |  |  | yes, no, unknown, void | input |  |
| `occupation` | yes |  |  |  |  |  | clerical, manual, managerial, operator, professional, service, other, technical, unknown, void | input |  |
| `race` | yes |  |  |  |  |  | white, black, asian, non-white, other, multiracial, unknown | input |  |
| `has_licence` | yes |  |  |  |  |  | yes, no, unknown, void | input |  |
| `relationship` | yes |  |  |  |  |  | self, partner, child, parent, sibling, unrelated, relative, other, unknown | input |  |
| `employment` | yes |  |  |  |  |  | employed, unemployed, retired, student, unknown, void | input |  |
| `employed_type` | yes |  |  |  |  |  | ft, pt, void, unknown | input |  |
| `source` | yes |  |  |  |  |  |  | input | The survey a row comes from: not known for a new location; a model conditioned on it is given the survey to imitate. |
| `weight` | yes |  |  |  |  | weight | 0 or more | none | The survey weight, not a condition. |
| `access_egress_distance` | yes |  |  |  |  | km | 0 or more | input |  |
| `avg_speed` | yes |  |  |  |  | km/h | 0 or more | input |  |

## Query

| Column | S | L | Y | M | D | Units | Range | Inference | At inference |
|---|---|---|---|---|---|---|---|---|---|
| `country` |  | yes |  |  |  |  |  | query | From the location: the world grid's country (grid/country.tif, ISO 3166 alpha-3), as the survey code training used where there is one (foundata.ctx.country.ISO3 maps the codes); a country no survey covers is new to the model. |
| `continent` |  | yes |  |  |  |  | north_americas, south_americas, europe, africa, asia, oceania | query | From the location's country. |
| `year` |  |  | yes |  |  |  |  | query | From the query's date (or year). |
| `month` |  |  |  | yes |  |  | 1 to 12 | query | From the query's date. |
| `day` |  |  |  |  | yes |  | monday, tuesday, wednesday, thursday, friday, saturday, sunday, unknown | query | The query date's day of the week. |
| `date` |  |  |  |  | yes |  |  | query | The query's date. |

## Location context (lctx_)

| Column | S | L | Y | M | D | Units | Range | Inference | At inference |
|---|---|---|---|---|---|---|---|---|---|
| `lctx_pop_density` |  | yes | yes |  |  | people/km2 | 0 or more | lookup | Look up the world grid (grid/) at the nearest populated 30" cell, interpolating the GHSL epochs either side of the year. |
| `lctx_built_share` |  | yes | yes |  |  | m2 built / m2 land | 0 or more | lookup | Look up the world grid (grid/) at the nearest populated 30" cell, interpolating the GHSL epochs either side of the year. |
| `lctx_built_volume` |  | yes | yes |  |  | m3 / m2 land | 0 or more | lookup | Look up the world grid (grid/) at the nearest populated 30" cell, interpolating the GHSL epochs either side of the year. |
| `lctx_nonres_share` |  | yes | yes |  |  | share of built-up surface | 0 to 1 | lookup | Look up the world grid (grid/) at the nearest populated 30" cell, interpolating the GHSL epochs either side of the year. |
| `lctx_smod` |  | yes | yes |  |  |  | urban_centre, dense_urban_cluster, semi_dense_urban_cluster, suburban, rural_cluster, low_density_rural, very_low_density_rural, water | lookup | Look up the world grid (grid/) at the nearest populated 30" cell, in the GHSL epoch nearest the year. |
| `lctx_smod_l1` |  | yes | yes |  |  |  | urban_centre, urban_cluster, rural | lookup | Look up the world grid (grid/) at the nearest populated 30" cell, in the GHSL epoch nearest the year. |
| `lctx_tt_city_1m` |  | yes |  |  |  | minutes | 0 or more | lookup | Look up the world grid (grid/) at the nearest populated 30" cell; the same in every year. |
| `lctx_tt_city_50k` |  | yes |  |  |  | minutes | 0 or more | lookup | Look up the world grid (grid/) at the nearest populated 30" cell; the same in every year. |
| `lctx_tt_town_5k` |  | yes |  |  |  | minutes | 0 or more | lookup | Look up the world grid (grid/) at the nearest populated 30" cell; the same in every year. |
| `lctx_poi_density` |  | yes |  |  |  | places/km2 | 0 or more | lookup | Look up the world grid (grid/) at the nearest populated 30" cell (one Overture release, the same in every year). |
| `lctx_poi_share_shopping` |  | yes |  |  |  | share of places | 0 to 1 | lookup | Look up the world grid (grid/) at the nearest populated 30" cell (one Overture release, the same in every year). |
| `lctx_poi_share_food_drink` |  | yes |  |  |  | share of places | 0 to 1 | lookup | Look up the world grid (grid/) at the nearest populated 30" cell (one Overture release, the same in every year). |
| `lctx_poi_share_education` |  | yes |  |  |  | share of places | 0 to 1 | lookup | Look up the world grid (grid/) at the nearest populated 30" cell (one Overture release, the same in every year). |
| `lctx_poi_share_health` |  | yes |  |  |  | share of places | 0 to 1 | lookup | Look up the world grid (grid/) at the nearest populated 30" cell (one Overture release, the same in every year). |
| `lctx_poi_share_leisure` |  | yes |  |  |  | share of places | 0 to 1 | lookup | Look up the world grid (grid/) at the nearest populated 30" cell (one Overture release, the same in every year). |
| `lctx_poi_share_services` |  | yes |  |  |  | share of places | 0 to 1 | lookup | Look up the world grid (grid/) at the nearest populated 30" cell (one Overture release, the same in every year). |
| `lctx_poi_share_worship` |  | yes |  |  |  | share of places | 0 to 1 | lookup | Look up the world grid (grid/) at the nearest populated 30" cell (one Overture release, the same in every year). |
| `lctx_poi_share_transport` |  | yes |  |  |  | share of places | 0 to 1 | lookup | Look up the world grid (grid/) at the nearest populated 30" cell (one Overture release, the same in every year). |
| `lctx_poi_entropy` |  | yes |  |  |  | entropy / log 8 | 0 to 1 | lookup | Look up the world grid (grid/) at the nearest populated 30" cell (one Overture release, the same in every year). |
| `lctx_dist_school_m` |  | yes |  |  |  | m | 0 to 5000 | lookup | Look up the world grid (grid/) at the nearest populated 30" cell (one Overture release, the same in every year). |
| `lctx_dist_food_shop_m` |  | yes |  |  |  | m | 0 to 5000 | lookup | Look up the world grid (grid/) at the nearest populated 30" cell (one Overture release, the same in every year). |
| `lctx_dist_clinic_m` |  | yes |  |  |  | m | 0 to 5000 | lookup | Look up the world grid (grid/) at the nearest populated 30" cell (one Overture release, the same in every year). |
| `lctx_intersection_density` |  | yes |  |  |  | per km2 | 0 or more | lookup | Look up the world grid (grid/) at the nearest populated 30" cell (one Overture release, the same in every year). |
| `lctx_dead_end_share` |  | yes |  |  |  | share | 0 to 1 | lookup | Look up the world grid (grid/) at the nearest populated 30" cell (one Overture release, the same in every year). |
| `lctx_street_km_major` |  | yes |  |  |  | km/km2 | 0 or more | lookup | Look up the world grid (grid/) at the nearest populated 30" cell (one Overture release, the same in every year). |
| `lctx_street_km_minor` |  | yes |  |  |  | km/km2 | 0 or more | lookup | Look up the world grid (grid/) at the nearest populated 30" cell (one Overture release, the same in every year). |
| `lctx_street_km_local` |  | yes |  |  |  | km/km2 | 0 or more | lookup | Look up the world grid (grid/) at the nearest populated 30" cell (one Overture release, the same in every year). |
| `lctx_street_km_path` |  | yes |  |  |  | km/km2 | 0 or more | lookup | Look up the world grid (grid/) at the nearest populated 30" cell (one Overture release, the same in every year). |
| `lctx_dist_major_road_m` |  | yes |  |  |  | m | 0 to 5000 | lookup | Look up the world grid (grid/) at the nearest populated 30" cell (one Overture release, the same in every year). |
| `lctx_gdp_pc` |  | yes | yes |  |  | PPP 2017 int. $/person | 0 or more | lookup | Look up the cell's admin 2 region (grid/econ_gdp_pc.tif) in grid/econ.parquet for the year (nearest year outside 1990-2024). |
| `lctx_gini` |  | yes | yes |  |  | index 0-1 | 0 to 1 | lookup | Look up the cell's admin 1 region (grid/econ_gini.tif) in grid/econ.parquet for the year (nearest year outside 1990-2023). |
| `lctx_koppen` |  | yes |  |  |  |  | Af, Am, Aw, BW, BS, Cs, Cw, Cf, Ds, Dw, Df, E | lookup | Look up the world grid (grid/) at the nearest populated 30" cell; the same in every year. |
| `lctx_koppen_main` |  | yes |  |  |  |  | A, B, C, D, E | lookup | Look up the world grid (grid/) at the nearest populated 30" cell; the same in every year. |
| `lctx_fuel_affordability` |  | yes | yes | yes |  | share of monthly GDP per capita (40 l petrol) | 0 or more | lookup | Look up the location's country (grid/country.tif) in the country tables (country/): the month's price if there is one, else the year's (nearest year with data). |
| `lctx_petrol_price_ppp` |  | yes | yes | yes |  | int. $/litre | 0 or more | lookup | Look up the location's country (grid/country.tif) in the country tables (country/): the month's price if there is one, else the year's (nearest year with data). |
| `lctx_diesel_price_ppp` |  | yes | yes | yes |  | int. $/litre | 0 or more | lookup | Look up the location's country (grid/country.tif) in the country tables (country/): the month's price if there is one, else the year's (nearest year with data). |
| `lctx_vehicles_per_1000` |  | yes |  |  |  | vehicles/1000 people | 0 or more | lookup | Look up the location's country (grid/country.tif) in the country tables (country/); one report year (about 2016). |
| `lctx_female_lfp` |  | yes | yes |  |  | % of women 15+ | 0 to 100 | lookup | Look up the location's country (grid/country.tif) in the country tables (country/) for the year (the nearest year with data). |
| `lctx_weekly_hours` |  | yes | yes |  |  | hours/week | 0 or more | lookup | Look up the location's country (grid/country.tif) in the country tables (country/) for the year (the nearest year with data). |
| `lctx_informality` |  | yes | yes |  |  | % of employment | 0 to 100 | lookup | Look up the location's country (grid/country.tif) in the country tables (country/) for the year (the nearest year with data). |
| `lctx_fuel_time_res` |  | yes | yes | yes |  |  | month, year | lookup | month if the country has a price for the month, else year. |
| `lctx_fuel_imputed` |  | yes | yes |  |  |  | true, false | lookup | Look up the location's country (grid/country.tif) in the country tables (country/) for the year (the nearest year with data). |
| `lctx_labour_imputed` |  | yes | yes |  |  |  | true, false | lookup | Look up the location's country (grid/country.tif) in the country tables (country/) for the year (the nearest year with data). |
| `lctx_informality_imputed` |  | yes | yes |  |  |  | true, false | lookup | Look up the location's country (grid/country.tif) in the country tables (country/) for the year (the nearest year with data). |

## WorldTensor (wt_)

| Column | S | L | Y | M | D | Units | Range | Inference | At inference |
|---|---|---|---|---|---|---|---|---|---|
| `wt_gdp_per_capita` |  | yes | yes |  |  | USD/person (PPP, constant 2021) |  | lookup | Look up WorldTensor (worldtensor/) at the location's 0.25 degree cell in the cached year nearest the year. |
| `wt_ghsl_built_volume` |  | yes | yes |  |  | m3 |  | lookup | Look up WorldTensor (worldtensor/) at the location's 0.25 degree cell in the cached year nearest the year. |
| `wt_gini` |  | yes | yes |  |  | index 0-1 |  | lookup | Look up WorldTensor (worldtensor/) at the location's 0.25 degree cell in the cached year nearest the year. |
| `wt_hdi` |  | yes | yes |  |  | index 0-1 |  | lookup | Look up WorldTensor (worldtensor/) at the location's 0.25 degree cell in the cached year nearest the year. |
| `wt_ntl_harmonized` |  | yes | yes |  |  | DN (0-63) |  | lookup | Look up WorldTensor (worldtensor/) at the location's 0.25 degree cell in the cached year nearest the year. |
| `wt_population_density` |  | yes | yes |  |  | persons/km2 |  | lookup | Look up WorldTensor (worldtensor/) at the location's 0.25 degree cell in the cached year nearest the year. |
| `wt_tp_sum` |  | yes | yes |  |  | m (sum of 12 monthly mean daily totals) |  | lookup | Look up WorldTensor (worldtensor/) at the location's 0.25 degree cell in the cached year nearest the year. |
| `wt_t2m_mean` |  | yes | yes |  |  | K |  | lookup | Look up WorldTensor (worldtensor/) at the location's 0.25 degree cell in the cached year nearest the year. |
| `wt_skt_max` |  | yes | yes |  |  | K |  | lookup | Look up WorldTensor (worldtensor/) at the location's 0.25 degree cell in the cached year nearest the year. |
| `wt_elevation_mean` |  | yes |  |  |  | m |  | lookup | Look up WorldTensor (worldtensor/) at the location's 0.25 degree cell; the same in every year. |
| `wt_travel_time_to_cities` |  | yes |  |  |  | minutes |  | lookup | Look up WorldTensor (worldtensor/) at the location's 0.25 degree cell; the same in every year. |

## Daily context (dctx_)

| Column | S | L | Y | M | D | Units | Range | Inference | At inference |
|---|---|---|---|---|---|---|---|---|---|
| `dctx_day_length_h` |  | yes |  |  | yes | hours | 0 to 24 | compute | Compute from the location and date (foundata.ctx.day: solar geometry, the country's time zone and holidays). |
| `dctx_dark_am_h` |  | yes |  |  | yes | hours | 0 to 3 | compute | Compute from the location and date (foundata.ctx.day: solar geometry, the country's time zone and holidays). |
| `dctx_dark_pm_h` |  | yes |  |  | yes | hours | 0 to 4 | compute | Compute from the location and date (foundata.ctx.day: solar geometry, the country's time zone and holidays). |
| `dctx_daylight_time_res` |  |  |  |  | yes |  | day, month | compute | day when the date is given (month only in training rows without a date). |
| `dctx_solar_offset_h` |  | yes |  |  | yes | hours | -12 to 14 | compute | Compute from the location and date (foundata.ctx.day: solar geometry, the country's time zone and holidays). |
| `dctx_solar_offset_time_res` |  |  |  |  | yes |  | day, month, year | compute | day when the date is given. |
| `dctx_public_holiday` |  | yes |  |  | yes |  | true, false | compute | Compute from the location and date (foundata.ctx.day: solar geometry, the country's time zone and holidays). |
| `dctx_bridge_day` |  | yes |  |  | yes |  | true, false | compute | Compute from the location and date (foundata.ctx.day: solar geometry, the country's time zone and holidays). |
| `dctx_apparent_c` |  | yes |  |  | yes | C | -70 to 60 | input_or_default | Given by the user for the day; if not, the climate default at the location (grid/climate.tif, WorldTensor 2025 annual ERA5), standing for a typical day of the year. |
| `dctx_precip_mm` |  | yes |  |  | yes | mm/day | 0 to 2000 | input_or_default | Given by the user for the day; if not, the climate default at the location (grid/climate.tif, WorldTensor 2025 annual ERA5), standing for a typical day of the year. |
| `dctx_snow` |  | yes |  |  | yes |  | true, false | input_or_default | Given by the user for the day (at least 1 cm of snow on the ground); if not, null (unknown): the climate default has no snow. |
| `dctx_weather_time_res` |  |  |  |  | yes |  | day, month, year | input_or_default | day when the user gives any weather value; year when all come from the climate default (as training rows with only yearly weather). |

## Other survey values

| Column | S | L | Y | M | D | Units | Range | Inference | At inference |
|---|---|---|---|---|---|---|---|---|---|
| `hh_zone` | yes | yes |  |  |  |  | urban, suburban, rural, unknown | input | Reported by the survey; for a new location, given or approximated by lctx_smod_l1. |
| `hh_location` | yes | yes |  |  |  |  | 0 or more | none | A key into locations.parquet; at inference the location is the query's. |
| `hh_scale_m` | yes | yes |  |  |  | m | 0 or more | input | How precisely the home is known; for a point, the smallest scale_m seen in training. |
| `max_temp_c` | yes | yes |  |  | yes | C |  | input | Weather reported by a few surveys; superseded by dctx_apparent_c. |
| `rain` | yes | yes |  |  | yes |  | true, false | input | Weather reported by a few surveys; superseded by dctx_precip_mm. |
