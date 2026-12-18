import json
import zipfile

import numpy as np
import polars as pl
import pytest
import shapely
import xarray as xr
from test_ctx_raster import write_bands, write_tif

from foundata.ctx import (
    access,
    climate,
    context,
    econ,
    ghsl,
    grid,
    koppen,
    urban,
)
from foundata.ctx.era5 import apparent_temperature

# a 1 degree world: 8 columns (lon 0-8) by 6 rows (lat 6-0)
NY, NX = 6, 8


def pop_for(epoch):
    p = np.zeros((NY, NX))
    p[0, 0] = p[0, 1] = 100.0
    p[1, 0] = 10.0
    p[5, 7] = 1.0
    if epoch == 2020:
        p *= 2
        p[3, 3] = 5.0  # people only in 2020
    p *= 1000
    p[2, 6] = 0.3  # too few people to count as populated
    return p


def layers_for(epoch):
    p = pop_for(epoch)
    built = np.where(p > 0, 1e8, 0.0)
    built[0, 1] = 5e7
    nres = built * 0.25
    vol = built * 3
    smod = np.full((NY, NX), 11.0)
    smod[0, :2] = 30
    return {
        "pop": p,
        "built_s": built,
        "built_s_nres": nres,
        "built_v": vol,
        "smod": smod,
    }


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("grid")
    mp = pytest.MonkeyPatch()
    mp.setattr(grid, "BLOCK", 4)
    mp.setattr(grid, "KOPPEN_FACTOR", 2)
    mp.setattr(grid, "WEIGHT_EPOCH", 2020)
    mp.setattr(
        econ,
        "FILES",
        {
            "gdp_pc": econ.FILES["gdp_pc"] | {"years": (2019, 2020)},
            "gini": econ.FILES["gini"] | {"years": (2019, 2019)},
        },
    )
    src = tmp / "src"
    src.mkdir()
    tifs = {}
    for e in (2015, 2020):
        for p, data in layers_for(e).items():
            tifs[urban.PRODUCTS[p].format(e=e)] = write_tif(
                src / f"{p}_{e}.tif", data, y0=6.0
            )
    # travel time: the populated cell (1, 0) has none (filled from (0, 0))
    tt = np.full((NY, NX), 60.0)
    tt[0, 0] = 10.0
    tt[1, 0] = -200.0
    access_tifs = {
        url: write_tif(
            src / f"tt_{k}.tif", tt * k, y0=6.0, nodata=access.NODATA
        )
        for k, url in access.FILES.items()
    }
    # make the nodata cell real nodata for the access layers
    for k, url in access.FILES.items():
        a = tt * k
        a[1, 0] = access.NODATA
        write_tif(access_tifs[url], a, y0=6.0, nodata=access.NODATA)
    kp = np.full((NY, NX), float(koppen.CODES.index("Cfb") + 1))
    kp[1, :2] = koppen.CODES.index("Dfb") + 1
    kp[:, 6:] = 0  # sea
    k_tif = write_tif(src / "koppen.tif", kp, y0=6.0, nodata=255)
    # econ: 2 degree cells (4 x 3); the north-west cell is missing
    gdp = np.array(
        [
            [[np.nan, 2000, 3000, 4000], [5000] * 4, [6000] * 4],
            [[np.nan, 2200, 3300, 4400], [5500] * 4, [6600] * 4],
        ]
    )
    gdp[:, 2, 3] = [7000, 7700]
    gini = np.array([[[np.nan, 0.3, 0.3, 0.3], [0.4] * 4, [0.5] * 4]])
    econ_tifs = {
        "gdp_pc": write_bands(src / "gdp.tif", gdp, y0=6.0, step=2.0),
        "gini": write_bands(src / "gini.tif", gini, y0=6.0, step=2.0),
    }
    countries = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"ISO_A3": "-99", "ISO_A3_EH": "FRA"},
                "geometry": shapely.geometry.mapping(shapely.box(0, 0, 4, 6)),
            },
            {
                "type": "Feature",
                "properties": {"ISO_A3": "NLD"},
                "geometry": shapely.geometry.mapping(shapely.box(4, 0, 6.9, 6)),
            },
        ],
    }

    def fake_download(url, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        if url == grid.COUNTRY_URL:
            dest.write_text(json.dumps(countries))
        elif url == koppen.URL:
            with zipfile.ZipFile(dest, "w") as z:
                z.write(k_tif, koppen.MEMBER)
        elif url in access_tifs:
            dest.write_bytes(access_tifs[url].read_bytes())
        elif any(f["key"] in url for f in econ.FILES.values()):
            var = next(v for v, f in econ.FILES.items() if f["key"] in url)
            dest.write_bytes(econ_tifs[var].read_bytes())
        else:
            stem = next(s for s in tifs if s in url)
            with zipfile.ZipFile(dest, "w") as z:
                z.write(tifs[stem], f"{dest.stem}.tif")
        return dest

    mp.setattr(ghsl, "_download", fake_download)
    cache = tmp / "cache"
    grid.build(cache, epochs=[2015, 2020])
    yield cache
    mp.undo()


def area(row):
    lat = 6.0 - row - 0.5
    return grid.raster.KM_PER_DEG**2 * np.cos(np.radians(lat))


def dens(epoch, row, col):
    return pop_for(epoch)[row, col] / area(row)


def test_code_table():
    edges = np.array([-np.inf, 0, 1, 2, 3, 4])
    hist = np.array([0.0, 10, 0, 1, 1])
    lut, values, lower, upper = grid.code_table(hist, edges, n=4)
    # the heavy bin is a code of its own; codes cover the bins in order
    assert lut.tolist() == sorted(lut.tolist())
    assert lut[1] != lut[3]
    assert len(values) == lut.max()
    assert lower[0] == -np.inf and upper[-1] == 4


def test_build_outputs(built):
    out = built / "grid"
    meta = json.loads((out / "meta.json").read_text())
    assert meta["epochs"] == [2015, 2020]
    assert not list((out / "work").glob("*.tif"))
    assert not (out / "work" / "downloads").exists()
    g = grid.Grid.open(built)
    # populated in either epoch
    lon = np.array([0.5, 1.5, 0.5, 3.5, 7.5, 2.5])
    lat = np.array([5.5, 5.5, 4.5, 2.5, 0.5, 5.5])
    assert g.sample("populated.tif", lon, lat).tolist() == [1, 1, 1, 1, 1, 0]
    assert g.sample("populated.tif", [6.5], [3.5]).tolist() == [0]
    assert g.country(lon, lat).tolist() == ["FRA"] * 4 + ["NLD", "FRA"]


def test_lookup_values(built):
    out = grid.lookup([0.5, 2.6, 7.2], [5.5, 5.4, 0.3], 2020, cache=built)
    # an empty cell takes the nearest populated one
    assert out["cell_lon"].to_list() == [0.5, 1.5, 7.5]
    assert out["cell_lat"].to_list() == [5.5, 5.5, 0.5]
    d = out["lctx_pop_density"].to_numpy()
    assert d[0] == pytest.approx(dens(2020, 0, 0), rel=0.02)
    # codes hold equal shares of the world's people, so a sparse cell
    # shares its code with others (here its 2015 value)
    assert dens(2015, 5, 7) < d[2] < dens(2020, 5, 7)
    assert out["lctx_nonres_share"][0] == pytest.approx(0.25, abs=0.01)
    assert out["lctx_built_volume"][0] == pytest.approx(
        3e8 / (area(0) * 1e6), rel=0.02
    )
    assert out["lctx_smod"].to_list()[:2] == ["urban_centre"] * 2
    assert out["lctx_smod_l1"][2] == "rural"
    assert out["lctx_koppen"][0] == "Cf"
    assert out["lctx_koppen_main"][0] == "C"
    # the sea cell's class comes from land nearby
    assert out["lctx_koppen"][2] is not None
    assert out["lctx_tt_town_5k"][0] == pytest.approx(10 * 12, rel=0.02)
    # 2020 GDP; the missing north-west econ cell is filled from a neighbour
    assert out["lctx_gdp_pc"][0] in (2200.0, 5500.0)
    assert out["lctx_gdp_pc"][2] == pytest.approx(7700)
    assert out["lctx_gini"][2] == pytest.approx(0.5)
    assert out["iso3"].to_list() == ["FRA", "FRA", "NLD"]


def test_lookup_interpolates_epochs(built):
    a = grid.lookup([0.5], [5.5], 2015, cache=built)["lctx_pop_density"][0]
    b = grid.lookup([0.5], [5.5], 2020, cache=built)["lctx_pop_density"][0]
    m = grid.lookup([0.5], [5.5], 2017, cache=built)["lctx_pop_density"][0]
    assert m == pytest.approx(0.6 * a + 0.4 * b, rel=1e-5)
    assert a == pytest.approx(dens(2015, 0, 0), rel=0.02)
    # out of range: the nearest epoch; access is static
    late = grid.lookup([0.5], [5.5], 2030, cache=built)
    assert late["lctx_pop_density"][0] == pytest.approx(b)
    # a cell first populated in 2020 is in the lowest code in 2015
    early = grid.lookup([3.5], [2.5], 2015, cache=built)
    assert early["lctx_pop_density"][0] < dens(2020, 5, 7)


def locations():
    return pl.DataFrame(
        {
            "location_id": pl.Series([0, 1, 2], dtype=pl.Int32),
            "location_key": ["s/zone/a", "s/point/b", "s/x/c"],
            "lon": [1.0, 7.2, None],
            "lat": [5.0, 0.3, None],
            "scale_m": [5000.0, 50.0, 50.0],
            "geometry": shapely.to_wkb(
                np.array(
                    [
                        shapely.box(0, 4, 2, 6),
                        shapely.Point(7.2, 0.3),
                        shapely.Point(0, 0),
                    ]
                )
            ).tolist(),
        }
    )


def test_to_attributes_draws_cells(built):
    n = 3000
    attrs = pl.DataFrame(
        {
            "hid": pl.Series(range(n), dtype=pl.Int32),
            "pid": pl.Series(range(n), dtype=pl.Int32),
            "hh_location": pl.Series([0] * (n - 2) + [1, 2], dtype=pl.Int32),
            "year": pl.Series([2020] * n, dtype=pl.Int32),
        }
    )
    out = grid.to_attributes(attrs, locations(), built)
    assert out["pid"].to_list() == list(range(n))
    assert set(out.columns) >= set(grid.value_columns())
    d = out["lctx_pop_density"].to_numpy()[: n - 2]
    # the zone's cells, by population: 200, 200 and 20 (thousand) people
    low = np.isclose(d, dens(2020, 1, 0), rtol=0.02)
    assert 0.03 < low.mean() < 0.07
    assert np.all(low | np.isclose(d, dens(2020, 0, 0), rtol=0.02))
    # the same household gets the same cell on every run
    again = grid.to_attributes(attrs, locations(), built)
    assert again["lctx_pop_density"].equals(out["lctx_pop_density"])
    assert out["lctx_pop_density"][n - 2] < dens(2020, 5, 7)
    assert out["lctx_pop_density"][n - 1] is None


def test_not_built(tmp_path):
    attrs = pl.DataFrame(
        {
            "hid": pl.Series([1], dtype=pl.Int32),
            "hh_location": pl.Series([0], dtype=pl.Int32),
            "year": pl.Series([2020], dtype=pl.Int32),
        }
    )
    out = grid.to_attributes(attrs, locations(), tmp_path)
    assert out["lctx_pop_density"].to_list() == [None]
    assert out.schema["lctx_smod"] == pl.String


def test_world_samples_and_categories(built):
    world = grid.world_samples(built, [2020])
    values, weights, meta = world["lctx_pop_density"]
    # population-weighted mean density over 2020's cells
    p = pop_for(2020)
    rows = np.nonzero(p)[0]
    dens = p[p > 0] / np.array([area(r) for r in rows])
    expect = np.average(dens, weights=p[p > 0])
    assert np.average(values, weights=weights) == pytest.approx(
        expect, rel=0.03
    )
    assert "lctx_gdp_pc" in world and "lctx_tt_city_1m" in world
    cats = grid.world_categories(built, [2020])
    assert cats["lctx_smod_l1"]["urban_centre"] == pytest.approx(400 / 427)
    assert sum(cats["lctx_koppen"].values()) == pytest.approx(1)


def test_overture_grid_layers(built, tmp_path, monkeypatch):
    import shutil

    from foundata.ctx import overture

    cache = tmp_path / "cache"
    shutil.copytree(built, cache)
    calls = []

    def fake_tile_values(tile, points, release=overture.RELEASE):
        calls.append(tile)
        out = points.select("location_key", "lon", "lat")
        return out.with_columns(
            [
                (pl.col("lon") * 100 if c == "poi_density" else pl.lit(0.5))
                .cast(pl.Float32)
                .alias(c)
                for c in overture.COLUMNS
            ]
        )

    monkeypatch.setattr(overture, "tile_values", fake_tile_values)
    g = grid.Grid.open(cache)
    tiles = overture.grid_tiles(g)
    # one tile per populated cell here (1 degree cells)
    assert tiles["cells"].sum() == 5
    assert overture.tile_cells(g, 5, 0)[1].tolist() == [0]
    overture.build_grid(cache, workers=2, limit=2)
    assert len(calls) == 2
    assert grid.Grid.open(cache).meta["numeric"].get("poi_density") is None
    overture.build_grid(cache, workers=2)
    assert len(calls) == 5
    out = grid.lookup([0.5, 7.5], [5.5, 0.5], 2020, cache=cache)
    assert out["lctx_poi_density"][1] > out["lctx_poi_density"][0] > 0
    assert out["lctx_dead_end_share"][0] == pytest.approx(0.5, abs=0.01)
    assert "lctx_street_km_major" in grid.value_columns(
        grid.Grid.open(cache).meta
    )


def test_context_at(built):
    import datetime as dt

    from foundata.ctx import context

    out = context.at(
        2.6, 5.4, dt.date(2020, 7, 14), apparent_c=21.5, cache=built
    )
    assert out["country"] == "FRA"
    assert (out["cell_lon"], out["cell_lat"]) == (1.5, 5.5)
    assert out["day"] == "tuesday" and out["month"] == 7
    # Bastille Day, from the grid's country
    assert out["dctx_public_holiday"] is True
    assert out["dctx_day_length_h"] > 12
    assert out["dctx_apparent_c"] == 21.5 and out["dctx_snow"] is None
    assert out["dctx_weather_time_res"] == "day"
    assert out["lctx_smod"] == "urban_centre"
    none = context.at(2.6, 5.4, dt.date(2020, 7, 15), cache=built)
    assert none["dctx_weather_time_res"] is None
    assert none["dctx_public_holiday"] is False


def test_export(built, tmp_path):
    dest = grid.export(built, tmp_path / "pkg", epochs=[2020])
    assert not (dest / "pop_density_2015.tif").exists()
    out = grid.lookup([0.5], [5.5], 2015, cache=dest)
    full = grid.lookup([0.5], [5.5], 2020, cache=built)
    # 2015 takes the only kept epoch
    assert out["lctx_pop_density"][0] == full["lctx_pop_density"][0]
    assert out["iso3"][0] == "FRA"
    readme = (dest / "README.md").read_text()
    assert "`pop_density`" in readme and "CC BY 4.0" in readme
    assert "OpenStreetMap contributors" in readme
    assert "- `pop_density_2020.tif`" in readme
    assert (dest / "SCHEMA.md").exists() and (dest / "schema.json").exists()
    assert "SCHEMA.md" in readme
    with pytest.raises(ValueError):
        grid.export(built, tmp_path / "x", epochs=[1990])


def test_export_country_tables(built, tmp_path):
    src = built / "country"
    src.mkdir(exist_ok=True)
    pl.DataFrame({"iso3": ["FRA"], "year": [2020]}).write_parquet(
        src / "annual.parquet"
    )
    dest = grid.export(built, tmp_path / "pkg")
    assert (dest / "country" / "annual.parquet").exists()
    assert "## Country tables" in (dest / "README.md").read_text()
    bare = grid.export(built, tmp_path / "bare", country=False)
    assert not (bare / "country").exists()


def _worldtensor(root):
    """Synthetic WorldTensor annual files (south first, lon 0-360): the
    western hemisphere 10 K warmer, the north wetter."""
    lat = np.arange(-90, 90.01, 0.25)
    lon = np.arange(0, 360, 0.25)
    west = (lon >= 180)[None, :]
    north = (lat > 0)[:, None]
    values = {
        "t2m_mean": np.where(west, 303.15, 293.15) + 0 * north,
        "d2m_min": np.full((lat.size, lon.size), 283.15),
        "d2m_std": np.full((lat.size, lon.size), 2.0),
        "u10_mean": np.full((lat.size, lon.size), 3.0),
        "v10_mean": np.full((lat.size, lon.size), 4.0),
        "tp_sum": np.where(north, 0.036, 0.012) + 0 * west,
    }
    for var, a in values.items():
        folder = root / climate.FOLDER / var
        folder.mkdir(parents=True)
        xr.Dataset(
            {var: (("time", "lat", "lon"), a[None].astype(np.float32))},
            coords={"time": [0], "lat": lat, "lon": lon},
        ).to_netcdf(folder / "2025.nc")
    return root


def test_climate_defaults(built, tmp_path):
    world = _worldtensor(tmp_path / "world")
    assert climate.normal([0.0], [0.0], cache=built) is None
    climate.build(built, world)
    got = climate.normal([-60.0, 60.0], [10.0, -10.0], cache=built)
    dew = 283.15 + 1.5 * 2.0 - 273.15
    assert got["apparent_c"][0] == pytest.approx(
        float(apparent_temperature(30.0, dew, 5.0)), abs=1e-4
    )
    assert got["apparent_c"][1] == pytest.approx(
        float(apparent_temperature(20.0, dew, 5.0)), abs=1e-4
    )
    assert got["precip_mm"].tolist() == pytest.approx([3.0, 1.0])
    # none given: the year's defaults, snow unknown
    w = context.weather(-60.0, 10.0, cache=built)
    assert w["dctx_weather_time_res"] == "year"
    assert w["dctx_precip_mm"] == pytest.approx(3.0)
    assert w["dctx_snow"] is None
    # any given: a day, the rest defaulted
    w = context.weather(-60.0, 10.0, precip_mm=12.0, cache=built)
    assert w["dctx_weather_time_res"] == "day"
    assert w["dctx_precip_mm"] == 12.0
    assert w["dctx_apparent_c"] == pytest.approx(got["apparent_c"][0])
    # the package carries it
    dest = grid.export(built, tmp_path / "pkg", epochs=[2020])
    assert (dest / "climate.tif").exists()
    assert "`climate`" in (dest / "README.md").read_text()
    assert climate.normal([-60.0], [10.0], cache=dest)["precip_mm"][0] == (
        pytest.approx(3.0)
    )
