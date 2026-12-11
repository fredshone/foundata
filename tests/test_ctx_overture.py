import zipfile

import numpy as np
import polars as pl
import pytest
import shapely
from test_ctx_raster import write_tif

from foundata.ctx import ghsl, overture, raster

# about 0.009 degree of latitude per km
KM = 1 / 110.574


def test_poi_metrics():
    places = pl.DataFrame(
        {
            "lon": [0.0, 0.0, 0.0, 0.0, 0.0],
            "lat": [0.1 * KM, 0.2 * KM, 0.3 * KM, 2 * KM, 0.5 * KM],
            "l1": ["shopping", "shopping", "food_and_drink", "education", "x"],
            "l2": [
                "food_and_beverage_store",
                "specialty_store",
                "restaurant",
                "place_of_learning",
                None,
            ],
            "l3": [None, None, None, "elementary_school", None],
        }
    )
    out = overture.poi_metrics(places, np.array([[0.0, 0.0]]), 0.0, 0.0)
    area = np.pi
    # the school (2 km) and the unclassed place are not counted
    assert out["poi_density"][0] == pytest.approx(3 / area)
    assert out["poi_share_shopping"][0] == pytest.approx(2 / 3)
    assert out["poi_share_food_drink"][0] == pytest.approx(1 / 3)
    h = -(2 / 3 * np.log(2 / 3) + 1 / 3 * np.log(1 / 3)) / np.log(8)
    assert out["poi_entropy"][0] == pytest.approx(h)
    assert out["dist_food_shop_m"][0] == pytest.approx(100, rel=1e-3)
    assert out["dist_school_m"][0] == pytest.approx(2000, rel=1e-3)
    assert out["dist_clinic_m"][0] == overture.MAX_DIST_M


def test_poi_metrics_no_places():
    places = pl.DataFrame(
        {"lon": [], "lat": [], "l1": [], "l2": [], "l3": []},
        schema={
            "lon": pl.Float64,
            "lat": pl.Float64,
            "l1": pl.String,
            "l2": pl.String,
            "l3": pl.String,
        },
    )
    out = overture.poi_metrics(places, np.array([[0.0, 0.0]]), 0.0, 0.0)
    assert out["poi_density"][0] == 0
    assert np.isnan(out["poi_entropy"][0])
    assert out["dist_school_m"][0] == overture.MAX_DIST_M


def test_network_metrics():
    ends = pl.DataFrame(
        {
            "degree": [3, 4, 1, 1],
            "lon": [0.0, 0.0, 0.0, 0.0],
            "lat": [0.1 * KM, 0.2 * KM, 0.3 * KM, 3 * KM],
        }
    )
    mids = pl.DataFrame(
        {
            "class": ["residential", "primary", "footway"],
            "lon": [0.0, 0.0, 0.0],
            "lat": [0.5 * KM, 0.5 * KM, 1.5 * KM],
            "len_m": [500.0, 200.0, 100.0],
        }
    )
    vertices = pl.DataFrame({"lon": [0.0], "lat": [0.7 * KM]})
    out = overture.network_metrics(
        mids, ends, vertices, np.array([[0.0, 0.0]]), 0.0, 0.0
    )
    area = np.pi
    assert out["intersection_density"][0] == pytest.approx(2 / area)
    assert out["dead_end_share"][0] == pytest.approx(1 / 3)
    assert out["street_km_local"][0] == pytest.approx(0.5 / area)
    assert out["street_km_major"][0] == pytest.approx(0.2 / area)
    assert out["street_km_path"][0] == 0  # outside 1 km
    assert out["dist_major_road_m"][0] == pytest.approx(700, rel=1e-3)


def test_sample_points(tmp_path):
    pop = raster.Raster.open(
        write_tif(
            tmp_path / "p.tif", np.array([[0.0, 5.0], [0.0, 0.0]]), y0=2.0
        )
    )
    locations = pl.DataFrame(
        {
            "location_key": ["z", "p", "empty"],
            "lon": [1.0, 0.25, 0.5],
            "lat": [1.0, 0.25, 0.5],
            "scale_m": [5000.0, 50.0, 5000.0],
            "geometry": shapely.to_wkb(
                np.array(
                    [
                        shapely.box(0, 0, 2, 2),
                        shapely.Point(0.25, 0.25),
                        shapely.box(0, 0, 1, 1),
                    ]
                )
            ).tolist(),
        }
    )
    pts = overture.sample_points(locations, pop)
    # the zone's only populated pixel, the point, and the empty zone's point
    assert pts.select("location_key", "lon", "lat").rows() == [
        ("z", 1.5, 1.5),
        ("p", 0.25, 0.25),
        ("empty", 0.5, 0.5),
    ]
    assert pts["tile_x"].to_list() == [1, 0, 0]


def test_to_attributes_averages_points(tmp_path):
    folder = tmp_path / "overture" / "points"
    folder.mkdir(parents=True)
    pl.DataFrame(
        {"location_key": ["z", "z", "p"], "lon": [0.0] * 3, "lat": [0.0] * 3}
        | {c: [1.0, 3.0, 5.0] for c in overture.COLUMNS}
    ).with_columns(pl.col(overture.COLUMNS).cast(pl.Float32)).write_parquet(
        folder / "0_0_x.parquet"
    )
    locations = pl.DataFrame(
        {
            "location_id": pl.Series([0, 1, 2], dtype=pl.Int32),
            "location_key": ["z", "p", "none"],
        }
    )
    attrs = pl.DataFrame({"hh_location": pl.Series([1, 0, 2], dtype=pl.Int32)})
    out = overture.to_attributes(attrs, locations, tmp_path)
    assert out["lctx_poi_density"].to_list() == [5.0, 2.0, None]


def test_build_retries_failed_tile(tmp_path, monkeypatch):
    pop_tif = write_tif(
        tmp_path / "p.tif", np.array([[1.0, 1.0], [1.0, 1.0]]), y0=2.0
    )

    def fake_download(url, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest, "w") as z:
            z.write(pop_tif, f"{dest.stem}.tif")
        return dest

    calls = []

    def fake_tile_values(tile, points, release):
        calls.append((tile, points.height))
        if tile == (1, 1) and sum(c[0] == tile for c in calls) <= 2:
            raise OSError("network")
        return points.select("location_key", "lon", "lat").with_columns(
            poi_density=pl.lit(float(tile[1]))
        )

    monkeypatch.setattr(ghsl, "_download", fake_download)
    monkeypatch.setattr(overture, "tile_values", fake_tile_values)
    # one zone over four tiles: a populated pixel in each
    locations = pl.DataFrame(
        {
            "location_key": ["z"],
            "lon": [1.0],
            "lat": [1.0],
            "scale_m": [5000.0],
            "geometry": shapely.to_wkb(
                np.array([shapely.box(0.2, 0.2, 1.8, 1.8)])
            ).tolist(),
        }
    )
    cache = tmp_path / "cache"
    overture.build(locations, cache, workers=1)
    pending = list((cache / "overture" / "pending").glob("*.parquet"))
    assert len(pending) == 1
    first = pl.read_parquet(pending[0])
    overture.build(locations, cache, workers=1)  # retries, fails again
    overture.build(locations, cache, workers=1)
    assert not list((cache / "overture" / "pending").glob("*"))
    retried = [c for c in calls if c[0] == (1, 1)]
    assert len(retried) == 3 and len({c[1] for c in retried}) == 1
    stored = pl.concat(
        pl.read_parquet(f)
        for f in (cache / "overture" / "points").glob("*.parquet")
    )
    again = stored.filter((pl.col("lon") > 1) & (pl.col("lat") > 1))
    assert (
        again.select("lon", "lat").rows() == first.select("lon", "lat").rows()
    )
    overture.build(locations, cache, workers=1)  # up to date
    assert len(calls) == 6
