# Conditional variables (`lctx_`, `dctx_`)

Conditional variables describe where and when each diary was kept, for
conditioning activity-schedule models across the world. They come in two
groups:

- **`lctx_` (location context)**: what a coordinate says about a place
  in a year: density, built form, urban class, climate class, travel
  times, GDP and inequality, country indicators, streets and places.
  For a diary, the coordinate is its household's home.
- **`dctx_` (daily context)**: the conditions of one day at a place:
  weather (apparent temperature, precipitation, snow on the ground),
  public holidays and bridge days, daylight. Day of week, month and year
  are the core `day`, `month` and `year` attributes.

To generate a schedule for person A on day B at coordinate C, A and B
are given (with B's weather supplied for now; see "Daily context"), and
C's `lctx_` values are looked up in the world grid, with no downloads.

They are joined after sources are combined, from the home location
(`hh_location` in `locations.parquet`) and the diary day (`date`, else
`month`, else `year`).

## Context package, schema and bins

Everything derived from a location and a time (all but the survey's own
values) lives in one cache, `~/Data/foundata/cache/ctx/`, meant to change
only when sources are added:

| Folder | Holds | Used by |
|---|---|---|
| `grid/` | the world grid (`lctx_`), with the default weather (`climate.tif`) | training and generation |
| `country/` | country indicator tables (`lctx_` fuel, motorisation, labour) | training and generation |
| `worldtensor/` | WorldTensor 0.25° layers (`wt_`), 2000–2025 (`foundata ctx worldtensor`) | training and generation |
| `era5/` | ERA5-Land weather at the surveys' homes and days | training only |
| `overture/` | Overture per home zone, and the tiles the grid was built from | training only |

`foundata ctx export DEST -e all` copies the generation part (grid,
country tables, WorldTensor layers as compressed `.npz`; 1.7 GB with
every epoch) with a README and the context schema; `ctx lookup --cache
DEST` and `foundata.ctx.context.at(..., cache=DEST)` read it. The daily
calendar and solar values are computed by foundata from the location and
date, so they need no data.

**Context schema.** Every attribute column has, in
`configs/core/template.yaml`, `context` (the kinds of context it depends
on: `survey`, `location`, `year`, `month`, `date`), `inference` (how
inference gets it: `input` from the user, `query` from the query's
location or date, `lookup` in the package, `compute` by foundata,
`input_or_default` given or defaulted, `none`), `at_inference` (the
details), `units`, and `min`/`max` (the feasible range of any input).
For example the weather is location and date, `input_or_default`;
population density location and year, `lookup`; age survey only,
`input`. `foundata ctx schema` renders it to
[context_schema.md](context_schema.md); the package carries it as
`SCHEMA.md` and `schema.json`.

**Bins.** The context cache keeps raw values (numbers, or 1-byte codes
standing for them). Binning depends on the run, so its output is
separate: `bins.json` in each output folder and, per run configuration
(sources, binned columns, bin settings), in the bin cache
`~/Data/foundata/cache/bins/<sources>_<hash>/` (`--bin-cache`), which a
new output folder with the same configuration reuses. `bins.json` maps
each bin to its real range with units, the end bins reaching the
feasible range (so a value from any location has a bin), and lists each
categorical column's values (see
[binned_attributes](format.md#binned_attributes)).

## World grid (`foundata/ctx/grid.py`)

```bash
# build once (about 7 GB of downloads, each deleted when done; resumable)
foundata ctx grid
# then Overture streets and places at every populated cell (days)
foundata ctx grid --overture --workers 6
# default weather for generation (WorldTensor 2025 on disk; after ctx grid)
foundata ctx climate
# WorldTensor layers (wt_) for every year 2000-2025, from the files on disk
foundata ctx worldtensor
# the context schema (docs/context_schema.md) after editing template.yaml
foundata ctx schema
# a generation package with only the epochs needed
foundata ctx export ~/foundata-grid -e 2025
# the whole dataset, to archive: every epoch, the country tables (country/)
# and a README with each layer's source and licence
foundata ctx export ~/foundata-ctx-world -e all
# lctx_ values at a coordinate in a year (-- before a negative longitude)
foundata ctx lookup --cache ~/foundata-grid -- -0.1276 51.5072 2026
# lctx_ and dctx_ values for a day there, with its weather
foundata ctx lookup --apparent-c 8 --precip-mm 2.5 --no-snow -- -0.1276 51.5072 2026-03-14
# the same with the default weather (the year's typical values there)
foundata ctx lookup -- -0.1276 51.5072 2026-03-14
```

In code, `foundata.ctx.context.at(lon, lat, date, apparent_c=...,
precip_mm=..., snow=...)` returns the same as a dict, and
`foundata.ctx.grid.lookup(lons, lats, year)` the `lctx_` values for many
coordinates at once.

**Cells.** GHSL's 30″ grid (about 1 km). Only cells with at least one
person in some epoch hold values (GHSL spreads a census unit's people
thinly over all its land, so without the threshold ice caps and deserts
count as populated; the cells below it hold about 0.04% of the world's
people); a coordinate in an empty cell takes the nearest
populated cell (searching out to about 10°).

**Storage** (`~/Data/foundata/cache/ctx/grid/`): one whole-world
GeoTIFF per layer, and per epoch where it changes, tiled and
zstd-compressed, plus `meta.json`. A lookup reads one tile per layer.

- **Numeric variables** are 1-byte codes: 255 levels of the variable's
  world population-weighted distribution, pooled over the epochs (0: no
  value). Each code stands for the population-weighted mean of the
  values it holds; `meta.json` has its value range and its world weight
  per epoch. Model bins are equal-frequency over the diaries, so their
  edges fall between codes and re-binning needs no rebuild. A cell with
  few people shares its code with similar cells: the lowest code spans
  the sparsest 1/255 of the world's population.
- **Classes** are their codes: SMOD per epoch at 30″, Köppen at 2.5′
  (the population-weighted mode of its 5 × 5 cells).
- **GDP per capita and Gini** are a region id per 5′ cell (cells with
  the same yearly series share one) and `econ.parquet` (values by region
  and year).
- **Country** is an id per 30″ cell (Natural Earth admin 0, public
  domain; cells within about 7 km of a country take the nearest) and
  `countries.parquet` (ISO 3166 alpha-3).

**Size.** The full grid (7 epochs, with Overture) is 1.47 GB: 32.2
million populated cells, about 8 bits per cell per layer after
compression (zstd 22 saves 7%, LERC 2%). Each epoch adds about 150 MB
(population density, built share, built volume, non-residential share,
SMOD); the static layers about 110 MB, and the 20 Overture layers 358 MB.
Training uses the full grid; a generation package (`foundata ctx
export`) needs only the epochs of the years it serves: 620 MB with one
epoch, 768 MB with two (without Overture: 261 and 410 MB). Fewer code
levels would shrink it further (64 levels: about 23% less; 16 levels:
about 42%); with `--keep-work` the build keeps its intermediate fine
bins (2.6 GB), so codes can be rebuilt without downloading again.

**Years.** The GHSL-based layers have epochs 2000–2030 every 5 years. A
year between epochs interpolates their values; outside, the nearest
epoch is used; classes come from the nearer epoch. GDP and Gini take the
year, clamped to their range. Travel time (2015) and Köppen (1991–2020)
are static.

**Build.** In two passes, so that codes can pool every epoch while only
one epoch's downloads are on disk: (1) per source bundle, download,
compute each cell's value, store it as a fine histogram bin (uint16,
temporary) and add it to a fine world histogram weighted by population,
then delete the download; (2) turn the pooled histograms into code
tables and the fine bins into codes, keeping populated cells only.
Classes, regions and countries are written directly. Finished steps are
skipped, so a build resumes.

**Training values.** A home known as a point takes its cell (or the
nearest populated one). A home known only as a zone takes one populated
cell inside the zone, drawn in proportion to its population in the
epoch nearest the survey year, by a hash of `hid`: the same cell on every
run. Training thus sees the same kind of value as a lookup at a
coordinate, rather than zone averages; the zone spreads (`_p10`,
`_p90`) and class shares of the earlier per-zone extracts are gone.

| Column | Source | Resolution |
|---|---|---|
| `lctx_pop_density` | GHSL POP R2023A: people per km² | 30″, per epoch |
| `lctx_built_share` | GHSL BUILT-S: built-up surface per unit land (0–1) | 30″, per epoch |
| `lctx_built_volume` | GHSL BUILT-V: m³ of building per m² of land | 30″, per epoch |
| `lctx_nonres_share` | GHSL BUILT-S NRES: non-residential share of built-up surface (null with none) | 30″, per epoch |
| `lctx_smod`, `lctx_smod_l1` | GHSL SMOD Degree of Urbanisation, level 2 and level 1 (`urban_centre`, `urban_cluster`, `rural`) | 30″, per epoch |
| `lctx_tt_city_1m`, `lctx_tt_city_50k`, `lctx_tt_town_5k` | Nelson et al. (2019), minutes to a city of 1 million+, 50,000+, or urban area of 5,000+ in 2015 (CC BY 4.0); sea cells within 10 cells of land take the nearest land value | 30″ |
| `lctx_koppen`, `lctx_koppen_main` | Köppen-Geiger 1991–2020 (Beck et al. 2023, CC BY 4.0), third letter dropped (12 classes: Af, Am, Aw, BW, BS, Cs, Cw, Cf, Ds, Dw, Df, E), and main group A–E | 2.5′ |
| `lctx_gdp_pc` | GDP per capita, PPP (2017 international $), admin 2, 1990–2024 (Kummu et al. 2025, zenodo 18429133, CC BY 4.0) | 5′ region |
| `lctx_gini` | Gini of disposable income (SWIID-based), admin 1, 1990–2023 (Chrisendo et al. 2025, zenodo 16410778, CC BY 4.0) | 5′ region |

GDP and Gini overlap `wt_gdp_per_capita` and `wt_gini`, and travel time
`wt_travel_time_to_cities` (both kept). They are constant within an admin
unit, so for small countries or single-region surveys they act much like
a region label.

## Street network and places (`foundata/ctx/overture.py`)

Overture Maps release 2026-11-18.0, read per area with DuckDB from its
public S3 bucket; only the results are kept. Off by default, because a
full build takes hours:

```bash
foundata ctx build output/locations.parquet --overture --no-country
```

These are per home zone (the mean over its sample points). The world
grid can hold them too: `foundata ctx grid --overture` computes them at
every populated 30″ cell, a 1° tile at a time (stored in
`overture/grid_tiles/`, resumable), and once every tile is done codes
them into grid layers like the others. A run then takes them from the
household's cell instead. Reading a tile from Overture takes most of the
time (90 s for London's; the metrics for its 14,400 cells take 2 s).
Licences: the street layers (`intersection_density`, `dead_end_share`,
`street_km_*`, `dist_major_road_m`) come from the transportation theme,
OpenStreetMap data under ODbL; the place layers from the places theme
(CDLA Permissive 2.0, Foursquare records Apache 2.0). The grid is kept
internal and rebuilt with this pipeline, not published: models trained
on it and outputs published from them credit "© OpenStreetMap
contributors" and Overture Maps (ODbL's produced-work notice; the
pipeline is the means to recreate the data).

**Sample points.** A point zone is its point. A polygon zone takes up to
50 centres of its populated GHSL 30″ pixels, drawn in proportion to
population. A zone's values are the mean over its points: they describe
the streets and places where its people live, not the whole polygon.

**Tiles.** Points are grouped by 1° tile, and each tile (plus about
5 km) is read once. A dense tile takes about 40 s. Each tile's points
wait in `overture/pending/` until its values are stored, so an
interrupted or failed tile is retried, with the same points, by the next
build; finished zones are skipped.

| Column | Description (within 1 km, straight line) |
|---|---|
| `lctx_poi_density` | Places per km² (open or unknown status, confidence ≥ 0.5) |
| `lctx_poi_share_<class>` | Share in each of 8 classes: shopping, food_drink, education, health, leisure, services, worship, transport |
| `lctx_poi_entropy` | Shannon entropy over the 8 classes / log 8 |
| `lctx_dist_school_m`, `lctx_dist_food_shop_m`, `lctx_dist_clinic_m` | Distance to the nearest, capped at 5 km |
| `lctx_intersection_density` | Connectors where 3+ street ends meet, per km² (motorway to unclassified; not paths or service roads) |
| `lctx_dead_end_share` | Dead ends / (dead ends + intersections) |
| `lctx_street_km_major`, `_minor`, `_local`, `_path` | Km of street per km², by class group |
| `lctx_dist_major_road_m` | Distance to a motorway, trunk or primary road vertex, capped at 5 km |

Not done yet:

- circuity, which needs routing;
- Foursquare OS Places, and deduplicating it against Overture;
- the 500 m and 5 km buffers;
- SNDi.

Licences: places CDLA Permissive 2.0, transportation ODbL.

## Country indicators (`foundata/ctx/country.py`)

Location context by country and year. Small downloads, kept in `~/Data/foundata/cache/ctx/country/raw` and
refetched only when deleted. Matched on the diary's country and survey
year; fuel prices also on the month. For a new coordinate, the world
grid's country layer gives the country (`foundata.ctx.grid.lookup`'s
`iso3`).

| Column | Source | Notes |
|---|---|---|
| `lctx_fuel_affordability` | World Bank Global Fuel Prices (ODbL) + GDP per capita | 40 litres of petrol over monthly GDP per capita |
| `lctx_petrol_price_ppp`, `lctx_diesel_price_ppp` | same + PPP factor, exchange rate | International $ per litre. Petrol is the regular grade where reported, else RON 95 |
| `lctx_fuel_time_res` | | `month` or `year` (the year's mean price) |
| `lctx_vehicles_per_1000` | WHO GHO `RS_194` (CC BY-NC-SA 3.0 IGO) | One report year (about 2016); no split by vehicle type |
| `lctx_female_lfp` | ILO modelled, via the World Bank | % of women 15+ |
| `lctx_weekly_hours` | ILO modelled (`HOW_2EMP_SEX_NB_A`) | Per employed person |
| `lctx_informality` | ILOSTAT `EMP_NIFL_SEX_RT_A` | Survey series: none for Australia or the US |
| `lctx_fuel_imputed`, `lctx_labour_imputed`, `lctx_informality_imputed` | | From the nearest year with data (within 2 years; 5 for informality) |

Limits:

- Fuel prices start in December 2015. The IMF series that would cover
  2000–2014 (Kpodar & Abdallah 2016) is not public, so earlier surveys
  have null fuel values.
- A year up to 2 years outside the series takes the nearest year's
  prices. This is crude across the 2015 oil-price fall (OViN 2014 gets
  2016 prices), and is flagged imputed.
- The WHO licence is non-commercial.

## Daily context (`dctx_`)

At generation time the daily context is given: the user supplies the
day's weather. An auto-fill with rough expected values for the place and
time (a small monthly climatology, shipped with the grid) is planned;
the ERA5-Land 1991–2020 months already cached for the diary homes are a
start.

### Calendar and solar (`foundata/ctx/day.py`)

Computed from the coordinate and date; no downloads. Holidays use the
survey's country for diaries, and the grid's country (ISO alpha-3) for a
coordinate.

| Column | Description |
|---|---|
| `dctx_day_length_h` | Hours from sunrise to sunset |
| `dctx_dark_am_h`, `dctx_dark_pm_h` | Hours of darkness in the 06–09 and 16–20 peaks, local clock time |
| `dctx_daylight_time_res` | `day` (from `date`) or `month` (average over the month) |
| `dctx_solar_offset_h` | UTC offset in force (DST included) minus longitude / 15 |
| `dctx_solar_offset_time_res` | `day`, `month` (offset on most days) or `year` (standard time) |
| `dctx_public_holiday`, `dctx_bridge_day` | National holidays (python-holidays; its country coverage); null without a date |

### Weather: ERA5-Land (`foundata/ctx/era5.py`)

ERA5-Land reanalysis (0.1°, hourly) from the Copernicus Climate Data
Store, licence CC-BY, for the diaries (training). It needs a CDS
account, its key in `~/.cdsapirc` and the ERA5-Land licence accepted on
the CDS website. It is fetched separately, because a full build takes
days:

```bash
foundata ctx build output/locations.parquet --no-country --era5
# a few requests first, to check access and timing
foundata ctx build output/locations.parquet --no-country --era5 --limit 2
```

**Requests.** Each source's home zones are grouped into regions of
touching 1° tiles, and each region gets a bounding box around its zones
(padded 0.2°). Per region:

- **hourly**, per month with dated diaries: only the dated days, plus the
  UTC day before (east of UTC) or after (west) that a home's local day
  overlaps. A padding day in a neighbouring month gets a one-day request
  of its own, because CDS asks for every combination of the listed
  years, months and days.
- **monthly means**, in runs of up to 10 years: the years of undated
  diaries and 1991–2020 for the climatology. From 2022, monthly
  precipitation instead comes from the hourly product's daily totals
  (its 00 UTC values, each the day before's total): CDS's monthly means
  of precipitation are wrong for some months since then (2023 about
  half: the mean of the field accumulated since 00 UTC, not of the daily
  totals, checked against the hourly product in December 2026). New
  monthly items fetch the daily totals with them; `--era5-precip`
  patches existing ones.

Each item is downloaded (`--workers` at a time, default 4), reduced to
per-zone values under `~/Data/foundata/cache/ctx/era5/day` and `/month`,
then deleted. Finished items are skipped, so a build can be stopped and
resumed, and a failed item is retried by the next build. Adding a
source, or new zones that change a region's box, makes new items.

**Zones.** A zone averages the ERA5-Land cells whose centres lie in its
polygon, else takes the nearest land cell within 5 cells (0.5°).

**Values.** A dated diary takes its day's values, or its month's when
the day has no hourly data; an undated one takes its month, else the
mean of its year's months. The local day runs from 00:00 to 24:00 at the
home's UTC offset on that date, rounded to the hour.

| Column | Day (`date`) | Month | Year |
|---|---|---|---|
| `dctx_apparent_c` | mean | monthly mean | mean of months |
| `dctx_precip_mm` | day total | mean daily total | mean daily total |
| `dctx_snow` | mean snow depth ≥ 1 cm | null | null |
| `dctx_weather_time_res` | `day` | `month` | `year` |

Snow is known for dated days only (the monthly rows' snow is left null,
as ERA5-Land's monthly means long had no snow depth). CDS also drops
snow depth from some hourly files (488 of 809 in the December 2026
build: all of NTS, Brazil, Chile, Argentina and CMAP, most of France);
`foundata ctx build ... --era5-snow` re-requests snow depth alone for
those and fills it in, and days still without it have null snow
(unknown), not false. Apparent temperature
is Steadman's (Australian Bureau of Meteorology), from temperature, dew
point and wind. ERA5-Land precipitation is accumulated from 00 UTC and
is de-accumulated to hourly totals. The cache keeps more per day (2 m
temperature mean, max and min, wind, wet peak hours, a 3-hourly profile)
than the columns use.

### Default weather for generation (`foundata/ctx/climate.py`)

Generation takes the weather as given; any value not given comes from
the grid's climate layer (`climate.tif`, 0.25°, 5 MB), built by
`foundata ctx climate` from WorldTensor's annual ERA5 layers for 2025,
already on disk for the `wt_` columns:

- `dctx_apparent_c`: Steadman's apparent temperature from the mean 2 m
  temperature, the wind (magnitude of the mean 10 m components) and a
  dew point estimated as `d2m_min + 1.5 × d2m_std` (WorldTensor has no
  mean dew point);
- `dctx_precip_mm`: mean daily precipitation, `tp_sum / 12` (a sum of 12
  monthly means of daily totals).

With no weather given, the defaults stand for the year:
`dctx_weather_time_res` is `year` and `dctx_snow` null, as in the
training rows with yearly weather (ERA5-Land monthly means averaged
over the year), so the model has seen such inputs. With any value given
the time resolution is `day` and the rest are defaulted. There is no
default by month or day.

Against the ERA5-Land values of the training zones (108,000 zones,
2020–2024), the 2025 defaults have a bias of +0.17 °C (mean error 0.71
°C) in apparent temperature and −0.23 mm/day (mean error 0.49) in
precipitation; one year's weather differs from the next by about this
much. Examples: London 10.4 °C and 1.6 mm/day, Delhi 28.0 °C and 2.3,
Singapore 32.9 °C and 7.3, Ulaanbaatar −4.8 °C and 0.7, Cairo 22.0 °C
and 0.02.

## Binning

`lctx_` and `dctx_` numeric columns are binned like the other
attributes (see [binned_attributes](format.md#binned_attributes)). The
world grid's columns get world ranges from its code weights (pooled over
every year from the first survey year to the last, each taking its
nearest epoch), and the country indicators from countries weighted by
population. The weather and daylight columns have no world sample: their
end bins reach the feasible range in the context schema (apparent
temperature −70 to 60 °C, precipitation 0 to 2,000 mm a day, day length
0 to 24 h).

Categorical columns with world shares (`lctx_koppen`, `lctx_koppen_main`,
`lctx_smod`, `lctx_smod_l1`) get a row per category in `bin_coverage.csv`,
flagged `empty_category` where no diary has a category that holds at
least 1% of the world's population.

## Status (December 2026)

| Block | Module | State |
|---|---|---|
| World grid (GHSL, urban form, travel time, Köppen, GDP, Gini, country) | `grid.py` | built (1.1 GB, 2000–2030; 55 min) |
| Calendar and solar | `day.py` | computed |
| Country indicators | `country.py` | built |
| WorldTensor layers (`wt_`) | `gridjoin/worldtensor.py` | cached 2000–2025 in `worldtensor/` (892 MB; 228 MB exported) |
| Context schema | `schema.py`, `template.yaml` | every attribute column |
| ERA5-Land weather (training) | `era5.py` | built (780 requests); snow depth re-requested for 488 daily files and 2022–2023 monthly precipitation patched (December 2026) |
| Default weather (generation) | `climate.py` | built (WorldTensor 2025, 0.25°, 5 MB) |
| Overture network and places | `overture.py` | on the world grid (14,843 tiles, 36 h; 20 layers, 358 MB) and per home zone |

Next:

- **Terrain (FABDEM)**: the home zones touch 278–1,059 one-degree tiles
  (depending on how large zones are handled), in 30–51 ten-degree zips of
  several GB each. This needs a decision on handling large zones (for
  example only tiles holding the zones' populated pixels) or a switch to
  Geomorpho90m's precomputed 1 km slope.
- **GTFS public-transport access (PTAL)**: feed discovery works (Mobility
  Database). By download date, archives start about 2016 in Great
  Britain, France, the Netherlands, the US and Queensland, but only in
  2022–2025 in Latin America, Korea, India and Mongolia. Under the 3-year
  rule, all or most survey years have a feed for LTDS, QHTS, CMAP, ODiN,
  NTS from 2013, OViN from 2013 and France from 2013. No year has one for
  Brazil, Mexico, Argentina, Uruguay, Chile or MON. Only the latest wave
  has one for KTDB, VISTA, India and Mongolia. So `unknown` would follow
  country closely: the identifiability risk the plan warns about.
- A subnational HDI past 2015: WorldTensor's `wt_hdi` (Kummu et al.
  2018) ends in 2015, and no gridded successor was found (December
  2026). The GDL subnational HDI (regions in 161 countries, not
  gridded) is the fallback the plan names, as a cross-check only.
