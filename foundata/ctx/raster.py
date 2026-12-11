"""Zone statistics and world histograms from global lon/lat rasters.

A layer is a GeoTIFF on a regular lon/lat grid (EPSG:4326, north up),
read by window with rasterio, so a global 30" layer (43200 x 21600) is never
held in memory whole.

**Zone statistics.** A zone uses the pixels whose centres lie in its
polygon. A point, or a polygon too small to hold a pixel centre, uses the
pixel its point is in. Each zone gets the weighted mean of the pixel
values and the weighted 10th and 90th percentiles. The weight is a second
raster on the same grid (population), falling back to equal weights where
a zone's weights sum to 0. Nodata pixels are left out.

**World histogram.** The layer is streamed by row blocks into a weighted
histogram on fixed bin edges, for the world range and world shares used
by ``foundata.bins``.
"""

from dataclasses import dataclass

import numpy as np
import rasterio
import shapely
from rasterio.windows import Window

from foundata.gridjoin.grid import KM_PER_DEG
from foundata.gridjoin.zones import Zones

STATS = ("mean", "p10", "p90")


@dataclass
class Raster:
    """An open lon/lat GeoTIFF band (rasterio)."""

    path: str
    ds: rasterio.DatasetReader
    x0: float  # west edge
    y0: float  # north edge
    dx: float
    dy: float  # negative: rows run north to south
    nx: int
    ny: int
    nodata: float | None

    @classmethod
    def open(cls, path, nodata: float | None = None) -> "Raster":
        """*nodata* overrides the file's (for files that leave it out)."""
        ds = rasterio.open(str(path))
        t = ds.transform
        if t.b or t.d or t.e >= 0:
            raise ValueError(f"{path}: not a north-up lon/lat grid")
        return cls(
            str(path),
            ds,
            t.c,
            t.f,
            t.a,
            t.e,
            ds.width,
            ds.height,
            ds.nodata if nodata is None else nodata,
        )

    def offset_to(self, other: "Raster") -> tuple[int, int]:
        """(columns, rows) to add to this raster's pixel indices to get
        *other*'s pixel nearest the same place. They must share their
        pixel size; a sub-pixel shift (GHSL's POP and BUILT-S grids are
        0.8 pixel apart) maps to the nearest pixel, at most half a pixel
        off."""
        if not np.allclose([self.dx, self.dy], [other.dx, other.dy]):
            raise ValueError(f"{other.path}: another pixel size")
        dc = (self.x0 - other.x0) / self.dx
        dr = (self.y0 - other.y0) / self.dy
        return int(np.floor(dc + 0.5)), int(np.floor(dr + 0.5))

    def col(self, lon: np.ndarray) -> np.ndarray:
        return np.floor((np.asarray(lon) - self.x0) / self.dx).astype(np.int64)

    def row(self, lat: np.ndarray) -> np.ndarray:
        return np.floor((np.asarray(lat) - self.y0) / self.dy).astype(np.int64)

    def read(self, c0: int, r0: int, nc: int, nr: int) -> np.ndarray:
        """Window values as float64, NaN for nodata (and outside)."""
        out = np.full((nr, nc), np.nan)
        a0, b0 = max(c0, 0), max(r0, 0)
        a1, b1 = min(c0 + nc, self.nx), min(r0 + nr, self.ny)
        if a1 <= a0 or b1 <= b0:
            return out
        a = self.ds.read(1, window=Window(a0, b0, a1 - a0, b1 - b0))
        a = a.astype(float)
        if self.nodata is not None:
            a[a == self.nodata] = np.nan
        out[b0 - r0 : b1 - r0, a0 - c0 : a1 - c0] = a
        return out

    def pixel_area_km2(self, rows: np.ndarray) -> np.ndarray:
        """Area of a pixel in each row, km^2."""
        lat = self.y0 + (np.asarray(rows) + 0.5) * self.dy
        return abs(self.dx * self.dy) * KM_PER_DEG**2 * np.cos(np.radians(lat))


def weighted_quantile(
    values: np.ndarray, weights: np.ndarray, q: float
) -> float:
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cw = np.cumsum(w)
    return float(v[np.searchsorted(cw, q * cw[-1], side="left")])


def zone_pixels(r: Raster, zones: Zones, i: int):
    """Rows and columns of zone *i*'s pixels (see the module docstring)."""
    lon, lat = zones.lon[i], zones.lat[i]
    own = (np.array([r.row(lat)]), np.array([r.col(lon)]))
    if zones.is_point[i]:
        return own
    c0, c1 = int(r.col(zones.xmin[i])), int(r.col(zones.xmax[i]))
    r0, r1 = int(r.row(zones.ymax[i])), int(r.row(zones.ymin[i]))
    if c0 == c1 and r0 == r1:
        return own
    rows, cols = np.mgrid[r0 : r1 + 1, c0 : c1 + 1]
    xs = r.x0 + (cols + 0.5) * r.dx
    ys = r.y0 + (rows + 0.5) * r.dy
    geom = zones.geometry[i]
    inside = shapely.contains_xy(geom, xs.ravel(), ys.ravel())
    if not inside.any():
        return own
    return rows.ravel()[inside], np.mod(cols.ravel()[inside], r.nx)


def zone_values(
    layers: dict[str, Raster],
    weight: Raster | None,
    zones: Zones,
    transform: dict | None = None,
):
    """For each located zone: ``(i, weights, {name: values})`` over its
    pixels on the *weight* raster's grid. The layers must have its pixel
    size; each pixel takes the layer's pixel nearest its centre.
    *transform* maps a layer name to a function ``(values, rows) ->
    values`` applied first (for example people per pixel to people per
    km^2), *rows* being the weight grid's rows."""
    transform = transform or {}
    base = weight if weight is not None else next(iter(layers.values()))
    offsets = {name: base.offset_to(layer) for name, layer in layers.items()}
    for i in np.flatnonzero(zones.located):
        rows, cols = zone_pixels(base, zones, i)
        r0, c0 = rows.min(), cols.min()
        nr, nc = rows.max() - r0 + 1, cols.max() - c0 + 1
        local = (rows - r0, cols - c0)
        w = (
            np.nan_to_num(weight.read(c0, r0, nc, nr)[local])
            if weight is not None
            else np.ones(rows.size)
        )
        values = {}
        for name, layer in layers.items():
            dc, dr = offsets[name]
            v = layer.read(c0 + dc, r0 + dr, nc, nr)[local]
            if name in transform:
                v = transform[name](v, rows)
            values[name] = v
        yield i, w, values


def zone_stats(
    layers: dict[str, Raster],
    weight: Raster | None,
    zones: Zones,
    transform: dict | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Per layer and statistic (``STATS``), an array over *zones* (NaN for
    an unlocated zone or one with no valid pixels), weighted by *weight*
    (equal weights where a zone's pixels have none). See
    ``zone_values``."""
    n = len(zones)
    out = {name: {s: np.full(n, np.nan) for s in STATS} for name in layers}
    for i, w, values in zone_values(layers, weight, zones, transform):
        for name, v in values.items():
            ok = ~np.isnan(v)
            if not ok.any():
                continue
            vv, ww = v[ok], w[ok]
            if ww.sum() <= 0:
                ww = np.ones(vv.size)
            out[name]["mean"][i] = float(np.average(vv, weights=ww))
            out[name]["p10"][i] = weighted_quantile(vv, ww, 0.1)
            out[name]["p90"][i] = weighted_quantile(vv, ww, 0.9)
    return out


def nearest_valid(
    layer: Raster, lon: float, lat: float, max_px: int, valid=None
) -> float:
    """The value of the valid pixel nearest (*lon*, *lat*) within *max_px*
    pixels (by distance in pixels, rows scaled by latitude), else NaN.
    *valid* maps a window to a mask; default: not NaN. For zones on a
    coast whose own pixels are sea."""
    c, r = int(layer.col(lon)), int(layer.row(lat))
    w = layer.read(c - max_px, r - max_px, 2 * max_px + 1, 2 * max_px + 1)
    ok = ~np.isnan(w) if valid is None else (~np.isnan(w) & valid(w))
    if not ok.any():
        return float("nan")
    dr, dc = np.mgrid[-max_px : max_px + 1, -max_px : max_px + 1]
    d = (dc * np.cos(np.radians(lat))) ** 2 + dr**2
    d = np.where(ok, d, np.inf)
    return float(w.flat[int(np.argmin(d))])


def zone_shares(
    layer: Raster, weight: Raster | None, zones: Zones, n_classes: int
) -> np.ndarray:
    """(zones, n_classes + 1): the weighted share of each class code
    0..n_classes among a zone's valid pixels (equal weights where they
    have none); NaN rows for zones with none. See ``zone_values``."""
    out = np.full((len(zones), n_classes + 1), np.nan)
    for i, w, values in zone_values({"v": layer}, weight, zones):
        v = values["v"]
        ok = ~np.isnan(v) & (v >= 0) & (v <= n_classes)
        if not ok.any():
            continue
        ww = w[ok] if w[ok].sum() > 0 else np.ones(ok.sum())
        counts = np.bincount(
            v[ok].astype(np.int64), ww, minlength=n_classes + 1
        )
        out[i] = counts / counts.sum()
    return out


def world_histogram(
    layer: "Raster | list[Raster]",
    edges: np.ndarray,
    weight: Raster | None = None,
    transform=None,
    block_rows: int = 512,
    combine=None,
) -> np.ndarray:
    """Weights summed per bin of *edges* (values outside go to the end
    bins) over every valid pixel with a positive weight; with no *weight*
    raster, by pixel area. With a list of layers, *combine* maps their
    blocks to one (for example ``np.fmin.reduce``)."""
    hist = np.zeros(len(edges) - 1)
    layers = layer if isinstance(layer, list) else [layer]
    layer = layers[0]
    base = weight if weight is not None else layer
    offsets = [base.offset_to(x) for x in layers]
    for r0 in range(0, base.ny, block_rows):
        nr = min(block_rows, base.ny - r0)
        vs = [
            x.read(dc, r0 + dr, base.nx, nr)
            for x, (dc, dr) in zip(layers, offsets)
        ]
        v = vs[0] if combine is None else combine(vs)
        rows = np.repeat(np.arange(r0, r0 + nr)[:, None], base.nx, axis=1)
        if transform is not None:
            v = transform(v, rows)
        if weight is not None:
            w = np.nan_to_num(weight.read(0, r0, base.nx, nr))
        else:
            w = layer.pixel_area_km2(rows)
        ok = ~np.isnan(v) & (w > 0)
        if not ok.any():
            continue
        idx = np.clip(
            np.searchsorted(edges, v[ok], side="right") - 1, 0, len(hist) - 1
        )
        hist += np.bincount(idx, w[ok], minlength=len(hist))
    return hist


def log_edges(lo: float, hi: float, n: int = 2000) -> np.ndarray:
    """*n* bins: one for exactly 0 (and below), then log-spaced to *hi*."""
    return np.concatenate([[-np.inf, 0.0], np.geomspace(lo, hi, n)])


def histogram_sample(edges: np.ndarray, hist: np.ndarray):
    """A world histogram as (values, weights) for ``foundata.bins``: the
    centre of each bin with weight, 0 for the zero bin."""
    lo, hi = edges[:-1], edges[1:]
    with np.errstate(invalid="ignore"):
        centre = np.where(
            np.isinf(lo),
            0.0,
            np.where(lo > 0, np.sqrt(lo * hi), (lo + hi) / 2),
        )
    keep = hist > 0
    return centre[keep], hist[keep]
