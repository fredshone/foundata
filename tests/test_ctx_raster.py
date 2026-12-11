import numpy as np
import pyarrow as pa
import pytest
import rasterio
import shapely
from rasterio.transform import from_origin

from foundata.ctx import grid, raster
from foundata.gridjoin import zones as zones_mod


def write_tif(path, data, x0=0.0, y0=4.0, step=1.0, nodata=-200.0):
    """A north-up lon/lat GeoTIFF; data rows run north to south."""
    ny, nx = data.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=nx,
        height=ny,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(x0, y0, step, step),
        nodata=nodata,
    ) as ds:
        ds.write(data.astype(np.float32), 1)
    return path


def write_bands(path, bands, x0=0.0, y0=2.0, step=1.0):
    """A multiband lon/lat GeoTIFF with NaN nodata."""
    bands = np.asarray(bands, dtype="float32")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=bands.shape[2],
        height=bands.shape[1],
        count=bands.shape[0],
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(x0, y0, step, step),
        nodata=np.nan,
    ) as ds:
        ds.write(bands)
    return path


def zones(rows):
    """Zones from (lon, lat, geometry or None for a point)."""
    geoms = [g if g is not None else shapely.Point(x, y) for x, y, g in rows]
    table = pa.table(
        {
            "lon": [r[0] for r in rows],
            "lat": [r[1] for r in rows],
            "scale_m": [50.0] * len(rows),
            "geometry": shapely.to_wkb(np.array(geoms)).tolist(),
        }
    )
    return zones_mod.from_table(table)


@pytest.fixture
def layers(tmp_path):
    # 4x4 one-degree pixels over lon 0-4, lat 0-4
    value = np.arange(16, dtype=float).reshape(4, 4)
    value[0, 0] = -200  # nodata
    weight = np.ones((4, 4))
    weight[1, 1] = 3
    weight[3, :] = 0
    v = raster.Raster.open(write_tif(tmp_path / "v.tif", value))
    w = raster.Raster.open(write_tif(tmp_path / "w.tif", weight))
    return v, w


def test_zone_stats_point_polygon_and_fallbacks(layers):
    v, w = layers
    z = zones(
        [
            (1.5, 2.5, None),  # point in row 1, col 1: value 5
            # polygon covering rows 1-2, cols 1-2: values 5, 6, 9, 10
            # with weights 3, 1, 1, 1
            (2.0, 2.0, shapely.box(1, 1, 3, 3)),
            # tiny polygon holding no pixel centre: its point's pixel
            (3.2, 0.2, shapely.box(3.1, 0.1, 3.3, 0.3)),
            (0.5, 3.5, None),  # nodata pixel
        ]
    )
    stats = raster.zone_stats({"v": v}, w, z)["v"]
    assert stats["mean"][0] == 5
    assert stats["mean"][1] == pytest.approx((3 * 5 + 6 + 9 + 10) / 6)
    assert stats["p10"][1] == 5
    assert stats["p90"][1] == 10
    # row 3 has weight 0: equal weights instead
    assert stats["mean"][2] == 15
    assert np.isnan(stats["mean"][3])


def test_world_histogram(layers):
    v, w = layers
    edges = np.array([-np.inf, 0, 5, 10, np.inf])
    hist = raster.world_histogram(v, edges, weight=w, block_rows=3)
    # weights: rows 0-2 are 1 (row1col1 is 3), row 3 is 0; pixel 0 nodata
    # values 1-4 -> bin [0,5): 1,2,3,4 = 4; 5..9 -> [5,10): 3+1+1+1+1 = 7;
    # 10,11 -> [10,inf): 2
    assert hist.tolist() == [0, 4, 7, 2]


def test_histogram_sample():
    edges = raster.log_edges(1, 100, 3)  # [-inf, 0, 1, 10, 100]
    values, weights = raster.histogram_sample(
        edges, np.array([2.0, 0.0, 3.0, 1.0])
    )
    assert values.tolist() == [0.0, pytest.approx(np.sqrt(10)), 10**1.5]
    assert weights.tolist() == [2.0, 3.0, 1.0]


def test_nearest_epochs():
    epochs = grid.EPOCHS
    assert grid.nearest_epochs(2017, epochs) == (2015, 2020, 0.4)
    assert grid.nearest_epochs(2020, epochs) == (2020, 2020, 0.0)
    assert grid.nearest_epochs(1960, epochs) == (2000, 2000, 0.0)
    assert grid.nearest_epoch(2018, epochs) == 2020


def test_layers_offset_by_whole_pixels(tmp_path):
    # the weight grid starts one pixel further west (as GHSL POP does)
    value = np.arange(16, dtype=float).reshape(4, 4)
    weight = np.ones((4, 5))
    v = raster.Raster.open(write_tif(tmp_path / "v.tif", value))
    w = raster.Raster.open(write_tif(tmp_path / "w.tif", weight, x0=-1.0))
    assert w.offset_to(v) == (-1, 0)
    z = zones([(1.5, 2.5, None), (2.0, 2.0, shapely.box(1, 1, 3, 3))])
    stats = raster.zone_stats({"v": v}, w, z)["v"]
    assert stats["mean"][0] == 5
    assert stats["mean"][1] == pytest.approx((5 + 6 + 9 + 10) / 4)
    hist = raster.world_histogram(
        v, np.array([-np.inf, 8, np.inf]), weight=w, block_rows=3
    )
    assert hist.tolist() == [8, 8]  # the weight's extra column is outside
    # a sub-pixel shift maps to the nearest pixel (GHSL: 0.8 pixel)
    shifted = raster.Raster.open(write_tif(tmp_path / "s.tif", weight, x0=-0.8))
    assert shifted.offset_to(v) == (-1, 0)
    coarse = raster.Raster.open(write_tif(tmp_path / "c.tif", weight, step=2))
    with pytest.raises(ValueError, match="pixel size"):
        coarse.offset_to(v)


def test_nearest_valid(tmp_path):
    data = np.array(
        [[np.nan, np.nan, np.nan], [np.nan, np.nan, 7.0], [np.nan, 5.0, np.nan]]
    )
    layer = raster.Raster.open(write_tif(tmp_path / "n.tif", data, y0=3.0))
    # from the centre pixel: 7 one column east, 5 one row south (rows are
    # longer than columns away from the equator)
    assert raster.nearest_valid(layer, 1.5, 1.5, 1) == 7.0
    assert raster.nearest_valid(layer, 0.5, 2.5, 2) == 7.0
    assert np.isnan(raster.nearest_valid(layer, 0.5, 2.5, 1))  # none in 1 px
    assert (
        raster.nearest_valid(layer, 1.5, 1.5, 1, valid=lambda w: w < 6) == 5.0
    )
