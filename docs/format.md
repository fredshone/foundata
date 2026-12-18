# Output format

`foundata batch` (and `foundata run`) write the following files to the output
directory. Tables are Parquet by default; pass `--csv` to write them as CSV
(`attributes.csv`, `trips.csv`, ...) instead. `locations.parquet` is always
GeoParquet.

| File | One row per | Description |
|---|---|---|
| `attributes.parquet` | person-day | Person, household and diary-day attributes |
| `trips.parquet` | trip | Trip times, distance, mode, origin and destination activity and zone |
| `activity_schedules.parquet` | activity | Plans as a sequence of activities with preceeding trip duration included with activity |
| `binned_attributes.parquet` | person-day | `attributes` with numeric columns binned into string labels and nulls filled |
| `bins.json` | — | The bins used for `binned_attributes`: edges, labels, and each bin's share of the rows and of the world |
| `bin_coverage.csv` | variable × bin | Rows, households, sources, countries and world share per bin, with flags. Always CSV |
| `locations.parquet` | location | GeoParquet of the home and trip-end zones (or points) referenced by the other tables |
| `original_ids.parquet` | person-day | Only with `--keep-ids`: `source`, `pid`, `hid` and the survey's own `original_pid` and `original_hid`. Keep it private |
| `*.png` | — | Summary plots (add `--diagnostics` for anomaly reports and extra heatmaps) |
| `*_matrix*.csv` | — | Only with `--diagnostics`: anomaly-detection summary tables, always CSV |

The canonical schema is `configs/core/template.yaml`.

## Conventions

- **Plans.** A plan is one person's diary day, from midnight to midnight.
  Some surveys record several diary days per person (NTS, the KTDB and
  Mexico weekend diaries, Mongolia). Each of those days becomes a separate
  `pid`, so a `pid` is really a person-day.
- **IDs.** `pid` and `hid` are integers, unique across all sources. They
  are numbered per source and do not carry the surveys' own ids, so records
  can't be joined back to the raw data by id (unless you run with
  `--keep-ids`). Each source's ids follow the
  previous source's, with gaps where plans were filtered out. Where a survey
  does not record households (KTDB 2021, ODIN), each person is their own
  household.
- **Times.** `tst`/`tet` (trip start and end) and `start`/`end` (activities)
  are integer minutes since midnight. All plans end by 1440 (midnight).
- **Distance** is in km. Depending on the source it is reported, routed,
  straight-line or estimated from duration × mode speed (see
  [Sources](sources.md)).
- **Missing values.** In `attributes`, missing or unknown values are
  null (an empty cell). `void` means the field does not apply, for example
  `employment` for young children. In `trips`, unknown categories are
  the string `unknown`.
- **Weights** are normalised to a mean of 1 within each source. They are not
  comparable across sources. KTDB has no weights.
- **Default filters.** By default `batch` keeps only plans that start and
  end at home (`--any-based` turns this off). It also merges consecutive
  home, work and education activities (`--any-consecutive` turns this off).
  Every source also has time-inconsistent, activity-inconsistent and
  infeasible plans removed (trips over 1000 km, over 12 h, or too fast).
- **Non-travellers.** Persons who made no trips stay in `attributes` and
  get a single all-day `home` activity. They usually make up 15–30% of a
  source.

## attributes

| Column | Type | Values / range | Description |
|---|---|---|---|
| `pid` | int | | Person (person-day) ID |
| `hid` | int | | Household ID |
| `source` | str | e.g. `nhts`, `odin` | Survey source |
| `country` | str | e.g. `usa`, `nl` | Country code |
| `continent` | str | `north_americas`, `south_americas`, `europe`, `africa`, `asia`, `oceania` | Continent |
| `year` | int | | Calendar year of the diary day where the source gives it, else the survey year. LTDS records no month, so it has the first year of its April–March survey year (right for about three quarters of diaries) |
| `month` | int | 1–12 | Month of the diary day |
| `day` | str | `monday` … `sunday` | Day of week of the diary day |
| `date` | date | | Calendar date of the diary day; null where the source gives none. Where known, `month` and `day` are taken from it. See [Diary dates](#diary-dates) |
| `weight` | float | ≥ 0 | Expansion weight, mean 1 per source |
| `age` | int | 0–120 | Age in years. Sampled within the band where the source gives bands |
| `sex` | str | male, female, other | |
| `relationship` | str | self, partner, child, parent, sibling, relative, unrelated, other | Relationship to the household reference person |
| `employment` | str | employed, unemployed, retired, student, void | |
| `employed_type` | str | ft, pt, void | Full time or part time, where known |
| `occupation` | str | clerical, manual, managerial, operator, professional, service, technical, other, void | |
| `education` | str | none, some, school, high-school, degree, void | Highest level attained |
| `can_wfh` | str | yes, no, void | Can work from home |
| `has_licence` | str | yes, no, void | Holds a driving licence |
| `disability` | str | yes, no | Has a disability that affects travel |
| `race` | str | white, black, asian, non-white, multiracial, other | Self-reported |
| `hh_size` | int | 1–100 | Persons in the household |
| `hh_income` | int | ≥ 0 | Annual gross household income in euros, usually sampled from a coded band |
| `vehicles` | int | 0–100 | Motor vehicles available to the household |
| `hh_adults` | int | 0–100 | Adults (18+) in the household. From the source's own count where it has one (NTS counts 16+), else counted from the ages of the household's members where the survey lists them all |
| `hh_children` | int | 0–100 | Children (under 18; NTS under 16) in the household |
| `veh_per_adult` | str | 0, 0-1, 1+ | `vehicles` / `hh_adults`: no vehicles, fewer vehicles than adults, or at least one per adult |
| `dwelling` | str | house, flat, other | |
| `ownership` | str | owned, rented, other | Housing tenure |
| `hh_zone` | str | urban, suburban, rural | Urban/rural class of the home |
| `hh_location` | int | | `location_id` of the home in `locations.parquet` |
| `hh_scale_m` | float | ≥ 0 | How precisely the home is known: the `scale_m` of `hh_location` (metres). Null without a home location |
| `access_egress_distance` | float | ≥ 0 | Average km of access and egress on transit trips |
| `avg_speed` | float | ≥ 0 | Total distance / total trip duration (km/h) |
| `max_temp_c` | float | | Daily maximum temperature on the diary day (CMAP, ODIN, some KTDB) |
| `rain` | bool | | Precipitation > 0 mm on the diary day (CMAP, ODIN, some KTDB) |
| `wt_<var>` | float | | WorldTensor values at the home location, for example `wt_population_density` and `wt_travel_time_to_cities`, from each variable's year nearest the survey year. Null without a home location, or with `--no-grid`. See [Gridded data](gridjoin.md) |
| `dctx_day_length_h` | float | | Hours from sunrise to sunset at the home on the diary day, or the month's average without a date |
| `dctx_dark_am_h`, `dctx_dark_pm_h` | float | 0–3, 0–4 | Hours of darkness at the home in the morning (06–09) and evening (16–20) peaks, by local clock time |
| `dctx_daylight_time_res` | str | `day`, `month` | Which time key the daylight columns use. Null without a month |
| `dctx_solar_offset_h` | float | | UTC offset in force (DST included) minus longitude / 15: how far clocks run ahead of local mean solar time |
| `dctx_solar_offset_time_res` | str | `day`, `month`, `year` | The offset on the date, on most days of the month, or at standard time |
| `dctx_public_holiday`, `dctx_bridge_day` | bool | | National public holiday, or a working weekday between a holiday and a day off (python-holidays). Null without a date |
| `lctx_pop_density` | float | ≥ 0 | GHSL people per km² at the household's world-grid cell (30″; its home's, or one drawn from its home zone by population; see [Conditional variables](ctx.md)), interpolated to the survey year. Null until `foundata ctx grid` has built the grid |
| `lctx_built_share` | float | 0–1 | GHSL built-up surface per unit land area at the grid cell, as above |
| `lctx_built_volume` | float | ≥ 0 | GHSL building volume per unit land area (m³/m²) at the grid cell |
| `lctx_nonres_share` | float | 0–1 | GHSL non-residential share of built-up surface at the grid cell |
| `lctx_smod`, `lctx_smod_l1` | str | | GHSL Degree of Urbanisation class (level 2, level 1) at the grid cell |
| `lctx_tt_city_1m`, `lctx_tt_city_50k`, `lctx_tt_town_5k` | float | ≥ 0 | Minutes from the grid cell to a city of 1 million or more, 50,000 or more, or an urban area of 5,000 or more (Nelson et al. 2019) |
| `lctx_poi_density`, `lctx_poi_share_<class>`, `lctx_poi_entropy` | float | | Overture places within 1 km of the home: per km², share in each of 8 classes, mix entropy (0–1) |
| `lctx_dist_school_m`, `lctx_dist_food_shop_m`, `lctx_dist_clinic_m`, `lctx_dist_major_road_m` | float | 0–5000 | Distance to the nearest school, food shop, clinic or major road |
| `lctx_intersection_density`, `lctx_dead_end_share`, `lctx_street_km_<group>` | float | | Overture street network within 1 km: intersections per km², dead-end share, km of street per km² (major, minor, local, path) |
| `lctx_koppen`, `lctx_koppen_main` | str | | Köppen-Geiger class (12, rare subclasses merged) and main group (A–E) at the grid cell (2.5′ cells) |
| `lctx_gdp_pc` | float | ≥ 0 | GDP per capita, PPP (2017 international $) of the grid cell's admin-2 unit for the diary year (Kummu et al. 2025) |
| `lctx_gini` | float | 0–1 | Gini of disposable income of the grid cell's admin-1 unit for the diary year (Chrisendo et al. 2025) |
| `lctx_fuel_affordability` | float | ≥ 0 | 40 litres of petrol over monthly GDP per capita in the diary's country. Null before 2014 |
| `lctx_petrol_price_ppp`, `lctx_diesel_price_ppp` | float | ≥ 0 | Retail fuel prices, international $ per litre |
| `lctx_fuel_time_res` | str | `month`, `year` | Which time key the fuel prices use |
| `lctx_vehicles_per_1000` | float | ≥ 0 | Registered vehicles per 1,000 people (WHO, about 2016) |
| `lctx_female_lfp`, `lctx_weekly_hours`, `lctx_informality` | float | | Country female labour-force participation (%), weekly hours per employed person, informal employment (%) |
| `lctx_fuel_imputed`, `lctx_labour_imputed`, `lctx_informality_imputed` | bool | | Value from the nearest year with data, not the survey year |
| `dctx_apparent_c`, `dctx_precip_mm` | float | | ERA5-Land apparent temperature (°C) and precipitation (mm) at the home over the local diary day, else the month's (precipitation: mean daily total), else the year's. See [Conditional variables](ctx.md) |
| `dctx_snow` | bool | | ERA5-Land snow depth ≥ 1 cm over the local diary day. Null without a date |
| `dctx_weather_time_res` | str | `day`, `month`, `year` | Which time key the ERA5-Land columns use. Null where nothing is cached |

The `lctx_` (location context) and `dctx_` (daily context) columns are
computed from the home location (`hh_location`) and the diary day, after
sources are combined (`foundata/ctx/`). They are null without a home
location. The world-grid, Overture and ERA5-Land columns need `--grid`;
the calendar and country columns do not (see [Conditional
variables](ctx.md)).

### Diary dates

Where a survey records the diary date, or the date can be read off
reliably, `date` holds it:

| Source | `date` | Notes |
|---|---|---|
| argentina | 4 of 5 surveys | From each person's trips, else the household's, else the day before the interview. ENMODO has none |
| brazil | travellers | The last reported weekday before the interview. Null for non-travellers, whose weekday isn't recorded |
| chile | all | Assigned travel day |
| cmap | all | Assigned travel day |
| france | most surveys | Trip dates, else the day before the interview. Dates a day after the recorded weekday (many CEREMA surveys) are moved back a day; other disagreements are null. arras_2014 has placeholder dates, so none |
| ktdb | 2016, 2021 | None in 2010 |
| mon, odin, ovin | all | Year, month and day of the month |
| mongolia | 2023 | As for france, checked against the recorded weekday. 2011 and 2019 record only visit dates |
| nts | all | Travel-week start plus the day's number in the week |
| qhts | all | Travel year, month and day of the month |
| india, ltds, mexico, nhts, uruguay, vista | none | No day of the month in the released data |

## trips

| Column | Type | Values / range | Description |
|---|---|---|---|
| `pid` | int | | Joins to `attributes.pid` |
| `seq` | int | ≥ 0 | Trip order within the plan |
| `oact` | str | home, work, education, shop, leisure, visit, escort, other | Activity at the origin |
| `dact` | str | same as `oact` | Activity at the destination (the trip purpose) |
| `mode` | str | walk, bike, car, bus, rail, other, unknown | Main mode |
| `tst` | int | ≥ 0 | Start time (minutes since midnight) |
| `tet` | int | ≤ 1440 | End time (minutes since midnight) |
| `distance` | float | ≥ 0 | km |
| `ozone` | str | urban, suburban, rural, unknown | Urban/rural class of the origin |
| `dzone` | str | same as `ozone` | Urban/rural class of the destination |
| `ocode` | int | | `location_id` of the origin, null if the source gives none |
| `dcode` | int | | `location_id` of the destination, null if the source gives none |

## activities

Built from the trips. Each activity includes the trip that leads to it, so
an activity's `start` is the start time of the trip that precedes it. The
first activity starts at 0 and the last ends at 1440.

| Column | Type | Description |
|---|---|---|
| `pid` | int | Joins to `attributes.pid` |
| `seq` | int | Activity order within the plan |
| `act` | str | Activity type, as in `trips.oact` |
| `start` | int | Start time (minutes since midnight) |
| `end` | int | End time (minutes since midnight) |
| `zone` | str | Urban/rural class of the activity's location |
| `location` | int | `location_id` of the activity. For home activities with no trip location, and for non-travellers, this is `hh_location` |

## binned_attributes

This table has the same columns as `attributes`. Numeric columns
(except `hid`, `pid`, `year`, `month`, `weight`, `vehicles`, `hh_size`,
`hh_adults`, `hh_children` and `hh_location`) are replaced by bin labels
such as `54-66`. Null strings become `unknown` and null numerics become
`-1`.

**Edges.** Bins are equal-frequency quantiles of the joined rows, without
weights, so every bin holds data. The lowest and highest bins are open:
they take any value below or above. For the `wt_` columns, the end bins'
labels reach to the world's range, from the WorldTensor layers pooled over
every year from the first survey year to the last. For example, `210-28722`
for `wt_gdp_per_capita` means the lowest bin runs from the poorest cell in
the world up to 28,722, although the diaries start at about 1,700. A
non-negative variable where at least 1/n of rows are exactly 0 gets a bin
of its own labelled `0`.

**Number of bins.** Each variable's count comes from W, the share of its
variation (by rank) that lies within sources: 3 bins where W < 0.2, 5 up
to 0.5, 10 above. The count then steps down (10, 5, 3) while more than one
bin holds a single country, or more than a fifth of bins are thin. `age`
is fixed at 10.

**Feasible range.** End bins also reach to the feasible range of any
input, `min` and `max` in the [context schema](context_schema.md):
`dctx_apparent_c` runs from −70 °C, for example, so a day colder than
any diary still has a bin and a stated range.

**Reuse.** The bins are saved in `bins.json`. A later run reuses them,
from `<output>/bins.json` or `--bins`, else from the bin cache
(`--bin-cache`, default `~/Data/foundata/cache/bins/`), which keeps a
copy per run configuration (sources, binned columns, bin settings) with
its `key.json`. It warns for each variable the current data would bin
differently, for example after adding a source. `--rebin` recomputes
them. `foundata bin --bins bins.json` applies them to
any attributes file. The parquet file also carries `bins.json` in its
metadata, under the key `bins`.

**bins.json** (version 2) has, per variable: `units`, the count
(`n_bins`), `w`, any `steps` down and `override`, `zero_bin`, the inner
`edges`, `labels`, `range` (the real values the bins span: the diaries',
the world's and the feasible range together), `data_range` (the
diaries' range), `world` (its weight, years pooled and range; null
without a world layer), `feasible`, and `bins`: per bin its `label`,
`lower` and `upper` (which values fall in it: `-inf` and `inf` at the
open ends), `range` (the real values it stands for, in `units`),
`row_share` and `world_share`. `unbinned` gives the numeric columns
left as they are (`year`, `hh_size`, ...) with units and ranges, and
`categories` each categorical column's values (the schema's set, then
any others seen). The world share is weighted by population, or by inhabited
area for `area`-weighted layers (climate, elevation).

**bin_coverage.csv** has a row per variable and bin: `rows`, `row_share`,
`households`, `sources`, `countries`, `world_share`, and `flags`, each
also logged as a warning:

- `thin`: fewer than 100 households or 0.5% of rows
- `single_country`: all its rows come from one country (with more than one
  country in the run). It can act as a country label
- `wide_end`: an end bin holding more than half the world, so most of the
  world is treated like the diaries' extremes

The flags are reported only. They do not change the bins, apart from the
steps down in the count.

## locations.parquet

This file has one row per distinct home or trip-end location. The geometry
is WKB in WGS84, so you can read it with `geopandas.read_parquet`.

| Column | Description |
|---|---|
| `location_id` | ID referenced by `hh_location`, `ocode`, `dcode` and `location`. It is only valid within this run |
| `location_key` | ID that is stable across runs: `<source>/<geo>/<code>` or `<source>/point/<lon>,<lat>` |
| `source`, `country`, `continent` | Source, country and continent |
| `level`, `code` | Unit type (for example `sa1`, `gemeente`, `point`) and its code |
| `geo` | Lookup table and vintage the code comes from (for example `gemeente_2018`) |
| `precision` | coordinate, small area, large area or region |
| `lon`, `lat` | A point inside the unit |
| `scale_m` | Radius of a circle with the unit's area, or the assumed uncertainty of a point |
| `geom_source` | `point`, `boundary`, `parent` (a containing unit), `estimated` or `none` |
| `geom_dataset`, `geom_year` | Boundary dataset and its vintage |
| `geometry` | Point, or the simplified polygon |
| `wt_cell`, `wt_spans_cells` | The WorldTensor cell of the location's point (`row * 1440 + col`), and whether its box crosses a cell edge (its `wt_` values then average the cells it covers, see docs/gridjoin.md) |

The `gridjoin` metadata key records, for each `wt_` variable, its units,
source, the year used for each survey year, and how many home locations
fell back to a nearby cell.

Location precision varies widely between sources, from about 50 m points
(Brazil, Chile) to whole regions (NTS, NHTS). The README's household
location summary has the figures for each source.
