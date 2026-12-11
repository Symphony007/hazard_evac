"""Terrain providers: synthetic elevation and real DEM (SRTM/NASADEM).

The terrain assigns an elevation (metres) to every node in the road graph.
Task 2a uses :func:`generate_terrain` (random Gaussian bumps); Task 2b adds
:func:`make_dem_provider` and :func:`fetch_terrarium_elevations` using real
USGS/NASA SRTM & NASADEM elevation data distributed as AWS Terrain Tiles
(Mapzen/Tilezen Terrarium RGB PNGs at zoom 14, ~9.5 m spatial resolution at
22.5° N and 1/256 m ≈ 3.9 mm vertical precision).

Both implement the :class:`ElevationProvider` protocol.
"""

from __future__ import annotations

import io
import json
import math
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Protocol, runtime_checkable

import networkx as nx
import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from src.config import HazardConfig

TERRARIUM_URL_TEMPLATE = (
    "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
)
TILE_SIZE_PX = 256
_MAX_LAT_MERCATOR = 85.05112878
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


@runtime_checkable
class ElevationProvider(Protocol):
    """Callable that assigns an elevation (m) to every graph node.

    Any callable ``(G: nx.MultiDiGraph) -> dict[int, float]`` satisfies
    this protocol.
    """

    def __call__(self, G: nx.MultiDiGraph) -> dict[int, float]: ...


# ---------------------------------------------------------------------------
# Synthetic terrain
# ---------------------------------------------------------------------------

def generate_terrain(
    G: nx.MultiDiGraph,
    seed: int,
    n_bumps: int,
    range_m: float,
) -> dict[int, float]:
    """Generate a synthetic elevation field over the graph nodes.

    Uses *n_bumps* random 2-D Gaussian bumps in normalised
    ``[0, 1]²`` coordinate space (derived from node lat/lon).
    The result is min-max scaled to ``[0, range_m]``.

    Parameters
    ----------
    G : nx.MultiDiGraph
        Road graph whose nodes carry ``'x'`` (lon) and ``'y'`` (lat).
    seed : int
        RNG seed – same seed produces identical terrain.
    n_bumps : int
        Number of Gaussian bumps to superimpose.
    range_m : float
        Elevation range in metres (output spans ``[0, range_m]``).

    Returns
    -------
    dict[int, float]
        Mapping ``node_id -> elevation_m``.
    """
    rng = np.random.default_rng(seed)

    nodes = list(G.nodes)
    xs = np.array([G.nodes[n]["x"] for n in nodes], dtype=np.float64)
    ys = np.array([G.nodes[n]["y"] for n in nodes], dtype=np.float64)

    # Normalise to [0, 1]
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()
    xn = (xs - x_min) / (x_max - x_min) if x_max != x_min else np.zeros_like(xs)
    yn = (ys - y_min) / (y_max - y_min) if y_max != y_min else np.zeros_like(ys)

    elevation = np.zeros(len(nodes), dtype=np.float64)
    for _ in range(n_bumps):
        cx = rng.uniform(0, 1)
        cy = rng.uniform(0, 1)
        width = rng.uniform(0.15, 0.4)
        amplitude = rng.uniform(-1.0, 1.0)
        dist_sq = (xn - cx) ** 2 + (yn - cy) ** 2
        elevation += amplitude * np.exp(-dist_sq / (2.0 * width ** 2))

    # Min-max scale to [0, range_m]
    e_min, e_max = elevation.min(), elevation.max()
    if e_max > e_min:
        elevation = (elevation - e_min) / (e_max - e_min) * range_m
    else:
        elevation[:] = range_m / 2.0

    return {n: float(elevation[i]) for i, n in enumerate(nodes)}


def make_synthetic_provider(
    seed: int, n_bumps: int, range_m: float
) -> ElevationProvider:
    """Create a synthetic :class:`ElevationProvider` with fixed parameters.

    This is a convenience wrapper so that external code can pass an
    ``ElevationProvider`` without knowing the synthetic function's
    signature.
    """

    def _provider(G: nx.MultiDiGraph) -> dict[int, float]:
        return generate_terrain(G, seed, n_bumps, range_m)

    return _provider  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Real DEM (AWS Terrarium SRTM / NASADEM + optional GeoTIFF)
# ---------------------------------------------------------------------------

def decode_terrarium_rgb(
    r: float | np.ndarray,
    g: float | np.ndarray,
    b: float | np.ndarray,
) -> float | np.ndarray:
    """Decode Mapzen/Tilezen Terrarium RGB values into elevation (metres).

    Formula: ``elev_m = (R * 256 + G + B / 256) - 32768``.
    """
    return (r * 256.0 + g + b / 256.0) - 32768.0


def latlon_to_tile_xy_frac(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    """Convert WGS84 ``(lat, lon)`` to fractional Web-Mercator tile coords."""
    n = float(1 << zoom)
    lat_clamped = max(-_MAX_LAT_MERCATOR, min(_MAX_LAT_MERCATOR, float(lat)))
    lat_rad = math.radians(lat_clamped)
    fx = ((float(lon) + 180.0) / 360.0) * n
    fy = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    fx = max(0.0, min(n - 1e-9, fx))
    fy = max(0.0, min(n - 1e-9, fy))
    return fx, fy


def _resolve_repo_path(path: str | Path) -> Path:
    p = Path(path)
    if p.exists() or p.is_absolute():
        return p
    alt = _PROJECT_ROOT / p
    return alt if alt.exists() else p


def _default_tile_fetcher(z: int, x: int, y: int, timeout_s: float = 30.0) -> bytes:
    url = TERRARIUM_URL_TEMPLATE.format(z=z, x=x, y=y)
    req = urllib.request.Request(url, headers={"User-Agent": "hazard-evac-dem/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read()


def _bilinear_sample(grid: np.ndarray, px: float, py: float) -> float:
    h, w = grid.shape
    x = max(0.0, min(float(w - 1), px))
    y = max(0.0, min(float(h - 1), py))
    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    x1 = min(x0 + 1, w - 1)
    y1 = min(y0 + 1, h - 1)
    dx = x - x0
    dy = y - y0
    v00 = float(grid[y0, x0])
    v10 = float(grid[y0, x1])
    v01 = float(grid[y1, x0])
    v11 = float(grid[y1, x1])
    return (
        v00 * (1.0 - dx) * (1.0 - dy)
        + v10 * dx * (1.0 - dy)
        + v01 * (1.0 - dx) * dy
        + v11 * dx * dy
    )


def fetch_terrarium_elevations(
    G: nx.MultiDiGraph,
    zoom: int = 14,
    tile_dir: str | Path | None = "data/dem_tiles",
    cache_path: str | Path | None = "data/dem_elevation.json",
    tile_fetcher: Callable[[int, int, int], bytes] | None = None,
    force: bool = False,
) -> tuple[dict[int, float], dict[str, Any]]:
    """Sample real SRTM/NASADEM elevations for every node of ``G``.

    Uses AWS Elevation Tiles (Terrarium PNGs) over ``G``'s bounding box with
    bilinear sub-pixel interpolation.  Caches both PNG tiles and the final
    ``node_id -> elev_m`` JSON so offline and repeated runs are instant and
    deterministic.
    """
    nodes = list(G.nodes)
    if not nodes:
        return {}, {"source": "aws_terrarium_srtm_nasadem", "zoom": zoom, "n_nodes": 0}

    if cache_path is not None and not force:
        cp = _resolve_repo_path(cache_path)
        if cp.exists():
            with open(cp, "r", encoding="utf-8") as f:
                cached = json.load(f)
            raw_elev = cached.get("elevations", {})
            elev = {int(k): float(v) for k, v in raw_elev.items()}
            if all(int(n) in elev for n in nodes):
                return (
                    {n: elev[int(n)] for n in nodes},
                    dict(cached.get("metadata", {})),
                )

    fracs = {
        n: latlon_to_tile_xy_frac(float(G.nodes[n]["y"]), float(G.nodes[n]["x"]), zoom)
        for n in nodes
    }
    txs = [int(fx) for fx, _ in fracs.values()]
    tys = [int(fy) for _, fy in fracs.values()]
    tx_min, tx_max = min(txs), max(txs)
    ty_min, ty_max = min(tys), max(tys)

    nx_tiles = tx_max - tx_min + 1
    ny_tiles = ty_max - ty_min + 1
    mosaic = np.zeros((ny_tiles * TILE_SIZE_PX, nx_tiles * TILE_SIZE_PX), dtype=np.float64)

    tdir: Path | None = None
    if tile_dir is not None:
        tdir = _resolve_repo_path(tile_dir)
        tdir.mkdir(parents=True, exist_ok=True)

    fetcher = tile_fetcher or _default_tile_fetcher
    tiles_used: list[str] = []

    for ty in range(ty_min, ty_max + 1):
        for tx in range(tx_min, tx_max + 1):
            tiles_used.append(f"{zoom}/{tx}/{ty}")
            tile_file = tdir / f"terrarium_{zoom}_{tx}_{ty}.png" if tdir is not None else None
            if tile_file is not None and tile_file.exists() and not force:
                png_bytes = tile_file.read_bytes()
            else:
                png_bytes = fetcher(zoom, tx, ty)
                if tile_file is not None:
                    tile_file.write_bytes(png_bytes)

            img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
            arr = np.asarray(img, dtype=np.float64)
            decoded = decode_terrarium_rgb(arr[..., 0], arr[..., 1], arr[..., 2])

            y0 = (ty - ty_min) * TILE_SIZE_PX
            x0 = (tx - tx_min) * TILE_SIZE_PX
            mosaic[y0 : y0 + TILE_SIZE_PX, x0 : x0 + TILE_SIZE_PX] = decoded

    elevations: dict[int, float] = {}
    for n in nodes:
        fx, fy = fracs[n]
        px = (fx - tx_min) * TILE_SIZE_PX - 0.5
        py = (fy - ty_min) * TILE_SIZE_PX - 0.5
        elevations[n] = round(_bilinear_sample(mosaic, px, py), 4)

    vals = np.array(list(elevations.values()), dtype=np.float64)
    meta: dict[str, Any] = {
        "source": "aws_terrarium_srtm_nasadem",
        "url_template": TERRARIUM_URL_TEMPLATE,
        "zoom": int(zoom),
        "tiles": tiles_used,
        "n_nodes": len(elevations),
        "min_m": round(float(vals.min()), 4),
        "max_m": round(float(vals.max()), 4),
        "mean_m": round(float(vals.mean()), 4),
        "std_m": round(float(vals.std()), 4),
        "p05_m": round(float(np.percentile(vals, 5)), 4),
        "p95_m": round(float(np.percentile(vals, 95)), 4),
    }

    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metadata": meta,
            "elevations": {str(int(k)): float(v) for k, v in elevations.items()},
        }
        with open(cp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    return elevations, meta


def load_geotiff_elevation(G: nx.MultiDiGraph, tif_path: str | Path) -> dict[int, float]:
    """Optional loader for a local GeoTIFF DEM (requires ``rasterio``)."""
    try:
        import rasterio  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Loading local GeoTIFF DEMs requires 'rasterio'. "
            "Use fetch_terrarium_elevations / make_dem_provider for zero-dependency SRTM/NASADEM tiles."
        ) from exc

    path = _resolve_repo_path(tif_path)
    nodes = list(G.nodes)
    coords = [(float(G.nodes[n]["x"]), float(G.nodes[n]["y"])) for n in nodes]
    with rasterio.open(path) as ds:
        samples = list(ds.sample(coords))
        nodata = ds.nodata
    out: dict[int, float] = {}
    valid_vals = [float(s[0]) for s in samples if nodata is None or float(s[0]) != float(nodata)]
    fallback = float(np.median(valid_vals)) if valid_vals else 0.0
    for n, s in zip(nodes, samples):
        v = float(s[0])
        out[n] = fallback if (nodata is not None and v == float(nodata)) else v
    return out


def make_dem_provider(
    cache_path: str | Path | None = "data/dem_elevation.json",
    zoom: int = 14,
    tile_dir: str | Path | None = "data/dem_tiles",
    tile_fetcher: Callable[[int, int, int], bytes] | None = None,
    force: bool = False,
) -> ElevationProvider:
    """Return an :class:`ElevationProvider` backed by real SRTM/NASADEM tiles."""

    def _provider(G: nx.MultiDiGraph) -> dict[int, float]:
        elev, _ = fetch_terrarium_elevations(
            G,
            zoom=zoom,
            tile_dir=tile_dir,
            cache_path=cache_path,
            tile_fetcher=tile_fetcher,
            force=force,
        )
        return elev

    return _provider  # type: ignore[return-value]


def resolve_elevation(
    G: nx.MultiDiGraph,
    cfg: "HazardConfig",
) -> dict[int, float]:
    """Resolve node elevations according to ``cfg.elevation_source``."""
    source = str(getattr(cfg, "elevation_source", "synthetic")).lower()
    if source == "dem":
        provider = make_dem_provider(
            cache_path=getattr(cfg, "dem_cache_path", "data/dem_elevation.json"),
            zoom=int(getattr(cfg, "dem_zoom", 14)),
            tile_dir=getattr(cfg, "dem_tile_dir", "data/dem_tiles"),
        )
        return provider(G)
    if source == "synthetic":
        return generate_terrain(
            G, cfg.terrain_seed, cfg.terrain_n_bumps, cfg.terrain_range_m
        )
    raise ValueError(f"Unknown elevation_source {source!r}; expected 'synthetic' or 'dem'.")

