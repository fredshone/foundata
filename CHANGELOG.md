# Changelog

Notable changes to foundata, especially fixes and changes that affect the
outputs. Newest first. Add an entry under **Unreleased** with each change,
and give the section a version and date when a release is made.


## Unreleased

### Added

- `bins.json` and `bin_coverage.csv` outputs: the bins behind
  `binned_attributes`, each bin's share of the rows and of the world, and
  `thin`, `single_country` and `wide_end` warnings.
- `--bins` and `--rebin` options for `run` and `batch`, and `--bins` for
  `bin`.
- `date` attribute: the diary date where the survey gives one (see
  docs/format.md, Diary dates). Where it is known, `month` and `day` are
  taken from it, with a warning where they disagreed.
- `hh_scale_m` attribute: how precisely the home location is known.
- Conditional variables in two groups (docs/ctx.md): `lctx_` (location
  context, from a coordinate and year) and `dctx_` (daily context, given
  for a day).
- A world grid of `lctx_` values (`foundata ctx grid`;
  `foundata/ctx/grid.py`): GHSL population density, built-up share,
  building volume, non-residential share and Degree of Urbanisation
  class; travel time to cities by size (Nelson et al. 2019); Köppen-Geiger
  class (Beck et al. 2023); subnational GDP per capita (admin 2, Kummu et
  al. 2025) and Gini (admin 1, Chrisendo et al. 2025), replacing
  `wt_gdp_per_capita` and `wt_gini`; and the country. Populated 30″
  cells as 1-byte world population-weighted codes, compressed. Each
  household trains on its home's cell (or a cell drawn from its home
  zone by population), and `foundata ctx lookup` gives the values at any
  coordinate with no downloads.
- Street network and points of interest `lctx_` attributes from Overture
  Maps per home zone (`foundata ctx build --overture`).
- Country indicator `lctx_` attributes: fuel affordability and prices,
  vehicles per 1,000 people, female labour-force participation, weekly
  hours and informality, with imputed flags.
- `empty_category` rows in `bin_coverage.csv` for categorical `lctx_`
  columns with world shares.
- ERA5-Land weather `dctx_` attributes at the home on the diary day (else
  the month or year): apparent temperature, precipitation and snow on the
  ground (dated days), fetched from the Copernicus CDS by
  `foundata ctx build --era5`.
- Calendar and solar `dctx_` attributes at the home on the diary day: day
  length, darkness in the morning and evening peaks, solar offset, public
  holiday and bridge day (`foundata/ctx/day.py`).

### Changed

- ODiN: diary dates come from the day of the month (`Dag`) instead of ISO
  week arithmetic, which put about 1,000 early-January diaries in the wrong
  year; their weather join now uses the right day.
- QHTS 2022-25: `day` comes from the date. The raw weekday code changed to
  1=Sunday in July 2022, so every diary was labelled a day late.
- VISTA: `year` is the diary's calendar year. It was the first year of the
  July–June survey period, one year early for diaries from January to June
  (about 54% of households).
- ODiN 2024: households reporting more adults than members (2) get null
  `hh_adults` and `hh_children` instead of -1 children.
- NTS: `month` is the diary day's month, not the travel week's start month
  (about 10% of days differ).
- `binned_attributes`: each variable's bin count is set by how much it
  varies within sources (3, 5 or 10; `age` stays at 10), instead of a fixed
  5. The `wt_` columns' end-bin labels show the world's range. A
  non-negative variable with many zeros gets a `0` bin. An edge at a
  variable's maximum is dropped, so no bin is empty. Saved bins are reused
  by later runs, with a warning where the current data would differ.

- `filter attributes`: targets are now optional, so the attributes table can
  be filtered on its own. `-t` is renamed `--targets` (was `--trips`) and is
  repeatable, so several tables with a `pid` column can be filtered at once.
  `-ot` is renamed `--output-targets` (was `--output-trips`) and takes one
  path per target.

## 0.2.0 — 2026-10-29

First tagged release.

### Added

- `hh_adults` and `hh_children` household counts for every source, from the
  survey's own counts where given, else counted from the household roster
  (null when the roster is incomplete or an age is unknown).
- `veh_per_adult` category (`0`, `0-1`, `1+`, `unknown`) from `vehicles` and
  `hh_adults`.
- Metadata output (`metadata.json`).
- Stratified sampler.
- Weighted grid join.
- Survey year in the grid join.
- World tensor join.
- Location documentation.

### Changed

- **NTS diary sample and weight.** NTS now keeps only fully productive
  households (`W1 = 1`). Partially productive households include members who
  returned no diary, whose 7 blank days were loaded as stay-at-home plans
  (18,542 persons). The NTS `weight` is now the diary-sample weight `W2`
  instead of the interview weight `W3`. Persons with no trips all week are
  assumed to be at home every day; some may have been away (see
  `docs/sources.md`).
- `age` is split into 10 quantile bins in `binned_attributes` (other numeric
  columns keep 5).
- Parquet is the default output format (`--csv` for CSV).
- Removed the `_year` columns from the locations table.

### Fixed

- **Trip and activity `seq` numbering.** cmap, odin, qhts, vista and some
  ovin plans numbered trips from 1, and filters that drop single trips
  (e.g. combining consecutive activities) left gaps, so 2.5M plans did not
  start at `seq` 0 and 313k rows skipped a number. Anything that read `seq`
  as a position could show a missing or non-home first activity. Trips are
  now ordered by start time and numbered 0, 1, 2, ... per plan, for each
  source (`fix.enumerate_trips`, in `run.process_source`) and again after
  sources are combined and filtered (in `run.runner`). Plans whose source
  order disagrees with their timings now fail the activity-consistency
  check.
- **Zero-length home activities.** Plans whose first trip leaves at minute 0
  had a 0-minute first home activity, so they looked like they started away
  from home (421 plans, e.g. NHTS and NTS midnight trips). The home-based
  filter (`filter.home_based`) now also removes plans whose first trip
  starts at 0 or whose last trip starts at 1440.
- **`--home-based` help text** described a trip-level filter; it now
  describes the plan-level one actually applied.
- Mexico: `EDAD` code 99 ("no sabe") is now an unknown age, not age 99.
