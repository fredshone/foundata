[![Weekly](https://github.com/fredshone/foundata/actions/workflows/weekly.yml/badge.svg)](https://github.com/fredshone/foundata/actions/workflows/weekly.yml)

Foundata is a pipeline for creating reconciled household travel surveys, aimed at enabling *foundational* or *worldwide* models of human behaviour — but also a useful source of code for those wishing to work with the available datasets. you can read more [here](https://fredshone.github.io/foundata/).

<p align="center">
<img src="assets/source.png" alt="Available countries" width="100%"/>
<br/>
</p>

Run a single source with `foundata run <SOURCE> <SOURCE_DIR>`, pointing at that source's own data folder, e.g.:

```bash
uv run foundata run ltds ~/Data/foundata/LTDS         # writes to output/ltds
```

Or process and combine many sources with `foundata batch <DATA_ROOT>`, e.g. `uv run foundata batch --help`:
```
Usage: foundata batch [OPTIONS] DATA_ROOT

  Run the pipeline end-to-end over many sources and combine them.

Arguments:
  DATA_ROOT  Base data directory containing one folder per source (LTDS/, NTS/, ...), e.g. ~/Data/foundata  [required]

Options:
  -o, --output PATH                                   Directory where tables and PNGs are written.  [default: output]
  -s, --select SOURCE...                              Sources to process (e.g. -s nhts ktdb, or -s nhts,ktdb). Defaults to all.
  -x, --omit SOURCE...                                Sources to omit (e.g. -x nhts ktdb, or -x nhts,ktdb).
  --open                                              Run only the open-data sources (nhts, cmap, vista, qhts, ktdb, mexico, argentina, uruguay, chile). Overrides --select and --omit.
  -hb, --home-based / -ab, --any-based                Whether to only include home-based plans (i.e. those that start and end at home, with some time spent at home before the first trip and after the last).  [default: home-based]
  -fc, --filter-consecutive / -ac, --any-consecutive  Whether to filter out consecutive home, work and education activities.  [default: filter-consecutive]
  -d, --diagnostics                                   Also produce the anomaly-detection reports and supplementary activity heatmaps.
  --keep-ids                                          Also write original_ids, mapping each pid and hid back to the survey's own ids. It re-identifies records, so keep it private.
  --csv                                               Write output tables as CSV instead of Parquet.
  --bins FILE                                         Saved bins (bins.json) to reuse for binned_attributes (default: <output>/bins.json, if it exists).
  --rebin                                             Recompute the bins from this run's data instead of reusing saved bins.
  -l, --log-level [debug|info|warning|error]          Minimum level of log messages to show.  [default: info]
  --help                                              Show this message and exit.
```

By default a run writes the outputs (as Parquet; add `--csv` for CSV), the summary tables and the plots shown in this README. Add `--diagnostics` for the anomaly-detection tables (and their CSVs, which stay CSV so they're easy to read) and the per-attribute activity heatmaps. Add `--keep-ids` to also write `original_ids`, which maps each `pid` and `hid` back to the survey's own ids for debugging; it re-identifies records, so don't share it. Every command takes `-l/--log-level` (default `info`); use `-l debug` for finer-grained detail. The per-source processing notes are logged after the processing log table, each at its own level (e.g. `warning`), so `-l error` shows only the most serious.

`binned_attributes` reuses the bins saved in `bins.json` (by default the one already in the output folder; `--bins` points at another), so a new source doesn't silently move every bin edge. The run warns for each variable the current data would bin differently; add `--rebin` to recompute them. See [binned_attributes](docs/format.md#binned_attributes).

The base data directory needs to hold raw data downloaded from the various sources by the user. The template directory `data_dir_template`, shows the expected folder and files structure.

### Data summary

The latest output using `uv run foundata batch` is as follows:

| Source    | Plans         | Missing attributes | Trips          | Trip kms (millions) |
|-----------|---------------|--------------------|----------------|---------------------|
| nts       | 2,366,394     | 12%                | 4,437,687      | 47.7                |
| ktdb      | 2,225,587     | 20%                | 4,349,582      | 37.4                |
| india     | 875,802       | 33%                | 1,903,711      | 0.0                 |
| nhts      | 634,613       | 17%                | 2,216,616      | 26.4                |
| france    | 581,344       | 17%                | 2,046,694      | 15.3                |
| odin      | 384,210       | 16%                | 887,766        | 9.7                 |
| mexico    | 348,072       | 30%                | 494,953        | 5.3                 |
| ovin      | 291,099       | 20%                | 723,994        | 7.7                 |
| mon       | 158,799       | 25%                | 421,849        | 4.2                 |
| vista     | 89,507        | 18%                | 235,983        | 2.0                 |
| argentina | 85,950        | 21%                | 133,105        | 0.9                 |
| brazil    | 83,894        | 20%                | 150,844        | 0.9                 |
| ltds      | 60,619        | 22%                | 108,566        | 0.9                 |
| chile     | 56,578        | 16%                | 104,757        | 0.8                 |
| qhts      | 48,566        | 20%                | 117,227        | 1.2                 |
| mongolia  | 46,100        | 23%                | 99,267         | 0.0                 |
| cmap      | 25,733        | 4%                 | 76,739         | 0.5                 |
| uruguay   | 5,173         | 24%                | 10,753         | 0.1                 |
| **total** | **8,368,040** | **19%**            | **18,520,093** | **161.0**           |


\* Plans: a sequence of activities and associated trips within a 24hr period starting at midnight.

\*\* missing attributes: attribute data with `unknown`/`null` values.

### Data sources

See the [source docs](https://fredshone.github.io/foundata/sources/) for the full list of sources, how to access them and per-source notes.

### In progress or todo

- Bogotá EM 2023 / 2019
- MTUS harmonised episodes (Korea) https://timeuse.org/
- Tokyo PT 2008 / 2018
- JICA PT surveys via PFLOW
- Hong Kong TCS 2011 / 2022


### Formats

Foundata processes input surveys into *harmonised* "plans" and "attributes". These come in various formats as follows. Refer to the [output format docs](https://fredshone.github.io/foundata/format/) for more detail.

#### Plans

We encode human activity plans as sequences of activities and associated trips. Foundata `batch` or `run` will output both a trips table and an activity_schedules table. Temporal and spatial consistency is enforced, so that sequences should be physically plausible.

#### Trips

The trips output provides both trip information and origin/destination location and activity information:

|   pid | seq | ozone | dzone | oact | dact | mode | tst | tet | distance |
|------:|:----|------:|------:|------|------|------|-----|-----|----------|
|     0 | 0   | rural | urban | home | shop | car  | 600 | 620 | 12       |
|     0 | 1   | urban | rural | shop | home | car  | 660 | 680 | 12       |

Trip start time (tst) and trip end time (tet) are in minutes since midnight. Distance is in km.

We currently map all transport modes to the following types: {car, walk, bike, bus, rail, other}.

#### Activity schedules

The activities output combines activities with their **preceding** trip to create activity-only sequences:

|   pid | seq | act     |   start |   end |
|------:|-----|:--------|--------:|------:|
|     0 | 0   | home    |       0 |   600 |
|     0 | 1   |  shop   |     600 |  660  |
|     0 | 2   |  home   |     660 |  1440 |

Activities also carry `zone` (the urban/rural class of the trip end) and `location`, a `location_id` of `locations.parquet` (see [Household location summary](#household-location-summary)): the location of the trip ending there (the first activity takes the first trip's origin), or, for a home activity the trip gives none for, and for persons with no trips, the household's `hh_location`.

We currently map all activities to the following types: {home, work, education, visit, leisure, shop, escort, other}.


#### Person attributes

Plans are joinable by a unique person id (pid) to attributes. Attributes include household, individual, day and plan information.

|   pid | source   |   year | age   | employment   | hh_income   | hh_zone   | ... |
|------:|:---------|-------:|:------|:-------------|:------------|:----------|-----|
|     0 | xxxx     |   2021 | 51-65 | employed     | ≤21280      | urban     | ... |

Categorical person attributes, **Blank** signifies missing or "unknown" data:

![Categorical person attributes](assets/attributes_categorical.png)

There has been a lot of effort to consolidate categories across the different data sources. You can see the mappings used in `/configs`. Note that (i) we allow unknown categories (null or unknown), and (ii) in some cases we allow "overlapping" categories (for the `race` attribute in particular).

Numeric person attributes:

![Numeric person attributes](assets/attributes_numeric.png)

A sample of some trends:

![Attribute trends](assets/attributes_trends.png)

Data availability (non null or unknown) by source and attribute:


| Attribute                | argentina | brazil | chile | cmap | france | india | ktdb | ltds | mexico | mon  | mongolia | nhts | nts  | odin | ovin | qhts | uruguay | vista | all  |
|--------------------------|-----------|--------|-------|------|--------|-------|------|------|--------|------|----------|------|------|------|------|------|---------|-------|------|
| country                  | 100%      | 100%   | 100%  | 100% | 100%   | 100%  | 100% | 100% | 100%   | 100% | 100%     | 100% | 100% | 100% | 100% | 100% | 100%    | 100%  | 100% |
| continent                | 100%      | 100%   | 100%  | 100% | 100%   | 100%  | 100% | 100% | 100%   | 100% | 100%     | 100% | 100% | 100% | 100% | 100% | 100%    | 100%  | 100% |
| year                     | 100%      | 100%   | 100%  | 100% | 100%   | 100%  | 100% | 100% | 100%   | 100% | 100%     | 100% | 100% | 100% | 100% | 100% | 100%    | 100%  | 100% |
| weight                   | 100%      | 100%   | 100%  | 100% | 100%   | 100%  | 100% | 100% | 100%   | 100% | 100%     | 100% | 100% | 100% | 100% | 100% | 100%    | 100%  | 100% |
| sex                      | 100%      | 100%   | 100%  | 100% | 100%   | 100%  | 100% | 100% | 100%   | 100% | 100%     | 100% | 100% | 100% | 100% | 100% | 100%    | 100%  | 100% |
| hh_zone                  | 100%      | 100%   | 100%  | 100% | 100%   | 100%  | 100% | 100% | 100%   | 100% | 100%     | 100% | 100% | 100% | 100% | 100% | 100%    | 100%  | 100% |
| age                      | 100%      | 100%   | 100%  | 100% | 100%   | 100%  | 100% | 100% | 100%   | 100% | 100%     | 100% | 100% | 100% | 100% | 100% | 100%    | 100%  | 100% |
| hh_location              | 100%      | 100%   | 100%  | 100% | 100%   | 100%  | 100% | 100% | 100%   | 100% | 100%     | 100% | 100% | 100% | 100% | 100% | 100%    | 100%  | 100% |
| wt_ghsl_built_volume     | 100%      | 100%   | 100%  | 100% | 100%   | 100%  | 100% | 100% | 100%   | 100% | 100%     | 100% | 100% | 100% | 100% | 100% | 100%    | 100%  | 100% |
| wt_ntl_harmonized        | 100%      | 100%   | 100%  | 100% | 100%   | 100%  | 100% | 100% | 100%   | 100% | 100%     | 100% | 100% | 100% | 100% | 100% | 100%    | 100%  | 100% |
| wt_tp_sum                | 100%      | 100%   | 100%  | 100% | 100%   | 100%  | 100% | 100% | 100%   | 100% | 100%     | 100% | 100% | 100% | 100% | 100% | 100%    | 100%  | 100% |
| wt_t2m_mean              | 100%      | 100%   | 100%  | 100% | 100%   | 100%  | 100% | 100% | 100%   | 100% | 100%     | 100% | 100% | 100% | 100% | 100% | 100%    | 100%  | 100% |
| wt_skt_max               | 100%      | 100%   | 100%  | 100% | 100%   | 100%  | 100% | 100% | 100%   | 100% | 100%     | 100% | 100% | 100% | 100% | 100% | 100%    | 100%  | 100% |
| wt_elevation_mean        | 100%      | 100%   | 100%  | 100% | 100%   | 100%  | 100% | 100% | 100%   | 100% | 100%     | 100% | 100% | 100% | 100% | 100% | 100%    | 100%  | 100% |
| wt_gini                  | 100%      | 100%   | 100%  | 100% | 100%   | 100%  | 100% | 100% | 100%   | 100% | 100%     | 100% | 100% | 100% | 100% | 100% | 100%    | 100%  | 100% |
| wt_hdi                   | 100%      | 100%   | 100%  | 100% | 100%   | 100%  | 100% | 100% | 100%   | 100% | 100%     | 100% | 100% | 100% | 100% | 100% | 100%    | 100%  | 100% |
| wt_population_density    | 100%      | 100%   | 100%  | 100% | 100%   | 100%  | 100% | 100% | 100%   | 100% | 100%     | 100% | 100% | 100% | 100% | 100% | 100%    | 100%  | 100% |
| wt_travel_time_to_cities | 100%      | 100%   | 100%  | 100% | 100%   | 100%  | 100% | 100% | 100%   | 100% | 100%     | 100% | 100% | 100% | 100% | 100% | 100%    | 100%  | 100% |
| wt_gdp_per_capita        | 100%      | 100%   | 100%  | 100% | 100%   | 100%  | 100% | 100% | 100%   | 100% | 99%      | 100% | 100% | 100% | 100% | 100% | 100%    | 100%  | 100% |
| hh_size                  | 100%      | 100%   | 100%  | 100% | 100%   | 100%  | 99%  | 100% | 100%   | 100% | 100%     | 100% | 100% | 100% | 100% | 100% | 100%    | 100%  | 100% |
| employment               | 100%      | 100%   | 99%   | 100% | 98%    | 99%   | 100% | 100% | 100%   | 98%  | 96%      | 96%  | 100% | 95%  | 98%  | 96%  | 98%     | 90%   | 99%  |
| hh_adults                | 100%      | 100%   | 100%  | 100% | 100%   | 100%  | 84%  | 97%  | 100%   | 100% | 73%      | 100% | 100% | 100% | 100% | 100% | 98%     | 100%  | 96%  |
| hh_children              | 100%      | 100%   | 100%  | 100% | 100%   | 100%  | 84%  | 97%  | 100%   | 100% | 73%      | 100% | 100% | 99%  | 100% | 100% | 98%     | 100%  | 96%  |
| vehicles                 | 100%      | 98%    | 100%  | 100% | 100%   | 0%    | 100% | 100% | 100%   | 100% | 100%     | 100% | 100% | 100% | 100% | 100% | 100%    | 100%  | 90%  |
| veh_per_adult            | 100%      | 98%    | 100%  | 100% | 100%   | 0%    | 87%  | 98%  | 100%   | 100% | 81%      | 100% | 100% | 100% | 100% | 100% | 98%     | 100%  | 86%  |
| hh_income                | 99%       | 100%   | 100%  | 99%  | 1%     | 100%  | 98%  | 45%  | 0%     | 75%  | 0%       | 95%  | 92%  | 98%  | 99%  | 38%  | 0%      | 96%   | 84%  |
| relationship             | 100%      | 100%   | 100%  | 100% | 100%   | 100%  | 95%  | 100% | 100%   | 0%   | 100%     | 100% | 56%  | 84%  | 100% | 100% | 99%     | 100%  | 83%  |
| employed_type            | 59%       | 53%    | 99%   | 45%  | 98%    | 57%   | 82%  | 53%  | 49%    | 98%  | 40%      | 50%  | 100% | 95%  | 98%  | 96%  | 54%     | 90%   | 82%  |
| day                      | 26%       | 100%   | 100%  | 100% | 98%    | 100%  | 39%  | 100% | 50%    | 100% | 100%     | 100% | 100% | 100% | 100% | 100% | 0%      | 100%  | 81%  |
| has_licence              | 95%       | 0%     | 100%  | 100% | 100%   | 0%    | 99%  | 100% | 0%     | 100% | 0%       | 88%  | 80%  | 100% | 100% | 100% | 93%     | 82%   | 77%  |
| ownership                | 0%        | 100%   | 100%  | 100% | 73%    | 50%   | 69%  | 0%   | 0%     | 0%   | 100%     | 100% | 100% | 0%   | 0%   | 0%   | 100%    | 100%  | 68%  |
| avg_speed                | 65%       | 70%    | 76%   | 78%  | 87%    | 0%    | 82%  | 63%  | 64%    | 82%  | 0%       | 81%  | 69%  | 78%  | 79%  | 78%  | 73%     | 74%   | 68%  |
| month                    | 26%       | 100%   | 100%  | 100% | 96%    | 0%    | 31%  | 0%   | 0%     | 100% | 100%     | 100% | 100% | 100% | 100% | 100% | 0%      | 100%  | 65%  |
| education                | 99%       | 100%   | 100%  | 100% | 80%    | 100%  | 4%   | 0%   | 100%   | 83%  | 100%     | 100% | 68%  | 91%  | 80%  | 0%   | 100%    | 0%    | 60%  |
| dwelling                 | 100%      | 0%     | 0%    | 100% | 73%    | 0%    | 99%  | 0%   | 0%     | 0%   | 100%     | 0%   | 89%  | 0%   | 0%   | 84%  | 100%    | 100%  | 60%  |
| occupation               | 59%       | 100%   | 43%   | 100% | 97%    | 0%    | 100% | 100% | 48%    | 0%   | 99%      | 0%   | 65%  | 0%   | 0%   | 48%  | 56%     | 100%  | 59%  |
| race                     | 0%        | 0%     | 0%    | 99%  | 0%     | 0%    | 0%   | 83%  | 0%     | 0%   | 0%       | 99%  | 100% | 84%  | 100% | 0%   | 0%      | 0%    | 44%  |
| access_egress_distance   | 0%        | 29%    | 33%   | 0%   | 11%    | 0%    | 6%   | 24%  | 29%    | 0%   | 0%       | 0%   | 94%  | 0%   | 0%   | 0%   | 27%     | 0%    | 31%  |
| disability               | 98%       | 0%     | 100%  | 100% | 1%     | 0%    | 0%   | 0%   | 0%     | 0%   | 69%      | 91%  | 60%  | 0%   | 0%   | 100% | 0%      | 0%    | 27%  |
| can_wfh                  | 0%        | 0%     | 0%    | 98%  | 63%    | 0%    | 51%  | 100% | 0%     | 0%   | 0%       | 0%   | 14%  | 0%   | 0%   | 0%   | 0%      | 0%    | 23%  |
| max_temp_c               | 0%        | 0%     | 0%    | 100% | 0%     | 0%    | 30%  | 0%   | 0%     | 0%   | 0%       | 0%   | 0%   | 100% | 0%   | 0%   | 0%      | 0%    | 13%  |
| rain                     | 0%        | 0%     | 0%    | 100% | 0%     | 0%    | 30%  | 0%   | 0%     | 0%   | 0%       | 0%   | 0%   | 100% | 0%   | 0%   | 0%      | 0%    | 13%  |


#### Location summary

Attribute data includes home location, and most trips carry their origin and destination:

- `hh_location` in attributes
- `ocode`/`dcode` in trips
- `location` in activity_schedules

To minimise size, all locations are indexes, that refer to geoemtries defined by the output `locations.parquet` (see to the [location docs](https://fredshone.github.io/foundata/locations/) for more information), which gives the zone (or point), its precision, its polygon, centroid, its size and where the geometry came from.

Locations (and survey year) are used to joint hh locations to *worldwide* data from [WorldTensor](https://zenodo.org/records/19047618) datasets. We call this process `gridjoin`, detailed the [gridjoin docs](https://fredshone.github.io/foundata/gridjoin/)

## Usage

### Setup

```bash
uv sync          # install dependencies and register the CLI entry point
foundata --help
```

### Trying it out with toy data

`data_dir_template/` is a small, runnable stand-in for a real `~/Data/foundata/`
tree — same folder/file layout, just a handful of rows per source — so you can
try the pipeline without access to any of the real data:

```bash
foundata batch data_dir_template --output /tmp/out
```

### Adding a new source

1. **Scaffold boilerplate** — generates empty YAML configs and a stub loader:
   ```bash
   python scripts/scaffold_source.py <source>
   ```

2. **Populate YAML configs** in `configs/<source>/`:
   - `hh_dictionary.yaml` — household column mappings and value remappings
   - `person_dictionary.yaml` — person column mappings and value remappings
   - `trip_dictionary.yaml` — trip column mappings and value remappings

3. **Validate YAML configs** against the template schema:
   ```bash
   foundata validate-config <source>
   ```
   Fix any reported ERRORs (value labels not in the template set). WARNs for
   intermediate fields are expected and can be ignored.

4. **Implement `load()`** in `foundata/<source>.py` following the pattern of
   existing loaders (e.g. `nhts.py`). The function should return
   `(attributes_df, trips_df)` normalised to the template schema.

5. **Run the loader, write CSVs, then validate output**:
   ```bash
   foundata validate-table attributes.csv trips.csv
   ```

6. **Add the source to `foundata/run.py`**: write a `_load_<source>(source_dir)` function and register it in `SOURCES`. This makes it available to both `foundata run <source>` and `foundata batch`.

7. **Declare locations and build their lookups**: list the levels and their lookup files in `home_location` in `hh_dictionary.yaml` (and `trip_location` in `trip_dictionary.yaml`); in the loader, write a clean `home_<level>` code column per level and call `location.add` / `location.add_trip_ends`; then add the boundary datasets and a builder for the source to `scripts/build_location_lookups.py` and run it. See the LOCATIONS section of `llm_auto_source.txt`; `tests/test_location.py` and `tests/test_locations_batch.py` check the declarations, lookups and coverage.

### Running specific sources

Use `foundata run` for a single source, or `batch` with `--select` / `-s` to run a subset of sources, or `--omit` / `-x` to exclude sources:

```bash
# Run KTDB only
foundata run ktdb ~/Data/foundata/KTDB --output /tmp/out

# Run KTDB and NTS combined
foundata batch ~/Data/foundata -s ktdb -s nts --output /tmp/out

# Run everything except NTS
foundata batch ~/Data/foundata --omit nts --output /tmp/out
```

Available sources: `ltds`, `vista`, `qhts`, `cmap`, `nhts`, `nts`, `ktdb`, `odin`, `ovin`, `mon`, `india`, `brazil`, `mexico`, `argentina`, `uruguay`, `mongolia`, `chile`, `france`.

### Binning numeric attributes

The `bin` command discretises numeric columns in an attributes table into labelled string bins (quantile or uniform), runnable on any attributes file with full control over bin counts. To bin a file exactly as a run did, pass that run's `bins.json` with `--bins`: its columns use the saved edges and labels, and the command reports the share of rows outside the range the bins were fitted on.

This command and `fill-unknown`, `filter`, `split` and `validate-table` all read `.parquet` or `.csv`, and write their outputs in the same format as their input, unless you give an explicit output path, whose extension (`.parquet` or `.csv`) then sets the format.

```bash
# All numeric columns binned into 5 quantile bins (default)
foundata bin attributes.parquet

# Override the default bin count
foundata bin attributes.parquet --default 8

# Per-column overrides: --COLUMN N takes precedence over --default
foundata bin attributes.parquet --default 5 --age 10 --hh_income 3

# Uniform (equal-width) bins, explicit output path
foundata bin attributes.parquet --default 5 --method uniform --output binned.parquet
```

Options:

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--default N` | `-n` | `5` | Default number of bins for all numeric columns. |
| `--method` | `-m` | `quantile` | `quantile` (equal-frequency) or `uniform` (equal-width). |
| `--output PATH` | `-o` | `<input>_binned` | Output path; `.parquet` or `.csv` sets the format. |
| `--select TEXT` | `-s` | | Columns to bin (repeatable, e.g. `--select age --select hh_income`). |
| `--omit TEXT` | `-x` | | Columns to exclude from binning (repeatable). |
| `--COLUMN N` | | | Per-column bin count override (e.g. `--age 10`). |
| `--bins FILE` | `-b` | | A run's `bins.json`: the columns it has use its bins; others are binned as above. |

### Filling missing values

The `fill-unknown` command fills null/missing values in an attributes table with the string `"unknown"`, and reports the percentage of each column filled. It warns if a column is entirely unknown or looks numeric (filling a numeric column with a string is usually a mistake).

```bash
foundata fill-unknown attributes.parquet --output filled.parquet
```

Options:

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--output PATH` | `-o` | `<input>_filled` | Output path; `.parquet` or `.csv` sets the format. |

### Filtering output tables

The `filter` command group applies post-processing filters to `attributes` / `trips` outputs.
All filter commands except `attributes` accept `-a`/`--attributes` (optional), `-t`/`--trips` (required), and output options `-o` (directory), `-oa` (explicit attributes path), `-ot` (explicit trips path). `attributes` works differently: see below.

```bash
foundata filter --help
```

| Command | Description |
|---------|-------------|
| `homebased` | Keep only plans whose first and last activity is home. |
| `missing-acts-or-modes` | Remove plans with null or `unknown` activities or modes. |
| `consecutive-activities` | Remove plans with consecutive same-type activities (e.g. work→work). Configurable via `-n`/`--non-consecutive-types` (default: `home`, `work`, `education`). |
| `negative-trips` | Remove plans containing trips where `tst > tet`. |
| `negative-activities` | Remove plans with overlapping trip times (negative activity durations). |
| `null-times` | Remove plans with null trip start or end times. |
| `time-consistent` | Apply all time-consistency filters in one step. |
| `attributes` | Filter persons on a column value, and optionally restrict any number of target tables to survivors. |

Example:

```bash
foundata filter consecutive-activities -t trips.parquet -a attributes.parquet -n work -n education -o output/
```

#### Filtering on attributes

`filter attributes` keeps the persons in `-a`/`--attributes` (required) whose `-k`/`--key` column matches one of the `-v`/`--value` values (repeatable). Targets are optional: pass `-t`/`--targets` (repeatable) to also restrict other tables, such as trips or activities, to the surviving persons. Each target must have a `pid` column. With no targets, only the attributes table is filtered.

| Option | Short | Description |
|--------|-------|-------------|
| `--attributes PATH` | `-a` | Attributes table to filter (required). |
| `--key TEXT` | `-k` | Column to filter on (required). |
| `--value TEXT` | `-v` | Value(s) to keep (required, repeatable). |
| `--targets PATH` | `-t` | Target table(s) to restrict to surviving persons (repeatable). |
| `--output PATH` | `-o` | Output directory. |
| `--output-attributes PATH` | `-oa` | Explicit attributes output path (overrides `-o`). |
| `--output-targets PATH` | `-ot` | Explicit output path per target, in the same order as `-t` (repeatable, overrides `-o`). |

```bash
# attributes only
foundata filter attributes -a attributes.parquet -k employment -v employed -v ft-employed -o output/

# attributes plus several targets
foundata filter attributes -a attributes.parquet -k employment -v employed \
  -t trips.parquet -t activities.parquet -o output/
```

### Splitting into train/test sets

The `split` command creates train/test splits of one or more tables, keeping all records for each person entirely in one set (never split across both). Pass any number of files — they must all share the same set of group IDs.

```bash
foundata split attributes.parquet trips.parquet activities.parquet --split 20 --output /tmp/split/
```

Output:

```
Split on 'pid': 800 train / 200 test (20%)
  attributes.parquet             →     800 train /     200 test rows
  trips.parquet                  →    6431 train /    1612 test rows
  activities.parquet             →    9204 train /    2301 test rows
Wrote outputs to /tmp/split/
```

Each input file produces `<stem>_train` and `<stem>_test` files, in its own format, in the output directory.

Options:

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--group COL` | `-g` | `pid` | Column to group by. |
| `--split PCT` | `-s` | `20` | Test set size as a percentage. |
| `--output DIR` | `-o` | parent of first input | Output directory. |
| `--seed N` | | `42` | Random seed for reproducibility. |

### Sampling

The `sample` command randomly samples persons from an activity schedules table, and optionally their attributes and trips.

```bash
# 1000 persons at random
foundata sample activities.parquet -n 1000 -a attributes.parquet -t trips.parquet -o /tmp/sample/

# Stratified: an equal number of persons from each age/sex combination
foundata sample activities.parquet -n 1000 -a attributes.parquet -t trips.parquet -s age,sex -o /tmp/sample/
```

> **Sampling is by person (`pid`), not by household.** Each person is drawn independently, so a sampled person's household members are usually not in the sample, and households are not kept whole. Don't use the output for household-level analysis such as household composition or joint trips.

- With `--strata`, each stratum (combination of the strata values) gets `n // n_strata` persons, sampled without replacement. A stratum with fewer persons than its share is oversampled, with a warning.
- Numeric strata with more than 5 unique values are binned into 5 quantile bins (as by `foundata bin`), with a warning.
- By default, sampled persons get new integer pids `0..n-1`, and their households new integer hids. Sampled persons from the same household share a new hid; repeat draws of a household's persons form a separate household, so no household holds the same person twice.

Options:

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--size N` | `-n` | required | Number of persons to sample. |
| `--attributes PATH` | `-a` | | Attributes table. Required for `--strata`. |
| `--trips PATH` | `-t` | | Trips table. |
| `--strata COLS` | `-s` | | Attribute columns to stratify on, repeatable or comma-separated. |
| `--output DIR` | `-o` | alongside inputs | Output directory. Outputs keep their input names, suffixed `_sample` only to avoid overwriting. |
| `--output-schedules/-attributes/-trips PATH` | `-os/-oa/-ot` | | Explicit output paths (override `-o`). |
| `--keep-index` | | off | Keep original pids and hids. Repeat draws get pids suffixed `_1`, `_2`, ... |
| `--seed N` | | `42` | Random seed for reproducibility. |


### Diagnostics

Departure/arrival time-of-day density, wrapped onto a 0-24h axis. The legend shows each source's share of trips with a raw start/end time greater than 1440 minutes (an uncorrected day-wrap is a common symptom of a source-specific time bug):

![Trip time of day](assets/trip_time_of_day.png)

Minute-within-hour "heaping" per source — self-reported times tend to round to :00/:15/:30/:45, and a source heaping much more than the others usually means less precise raw timestamps:

![Trip time heaping](assets/trip_time_heaping.png)

Trip duration, implied speed (`distance / duration`), and the share of trips with non-positive duration, per source:

![Trip time diagnostics](assets/trip_time_diagnostics.png)

Activity duration distributions, faceted by activity type:

![Activity duration by type](assets/activity_duration_by_type.png)

Activity participations by employment, income and age:

![Activity heatmap by age](assets/activity_counts_grid.png)
