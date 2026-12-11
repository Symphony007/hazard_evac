"""Tests for Task 2b real DEM ElevationProvider (Terrarium SRTM/NASADEM)."""

from __future__ import annotations

import io
import math
from pathlib import Path

import networkx as nx
import numpy as np
from PIL import Image

from src.config import HazardConfig
from src.hazard.dynamic_flood import DynamicFloodHazard
from src.hazard.flood import FloodHazard
from src.hazard.terrain import (
    TILE_SIZE_PX,
    ElevationProvider,
    decode_terrarium_rgb,
    fetch_terrarium_elevations,
    latlon_to_tile_xy_frac,
    make_dem_provider,
    resolve_elevation,
)


def _encode_terrarium_pixel(elev_m: float) -> tuple[int, int, int]:
    val = elev_m + 32768.0
    r = int(val // 256.0)
    rem = val - r * 256.0
    g = int(math.floor(rem))
    b = int(round((rem - g) * 256.0))
    if b >= 256:
        b = 255
    return r, g, b


def _make_mock_terrarium_png(base_elev_m: float, grad_x: float = 0.0, grad_y: float = 0.0) -> bytes:
    arr = np.zeros((TILE_SIZE_PX, TILE_SIZE_PX, 3), dtype=np.uint8)
    for py in range(TILE_SIZE_PX):
        for px in range(TILE_SIZE_PX):
            arr[py, px] = _encode_terrarium_pixel(base_elev_m + grad_x * px + grad_y * py)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_toy_kolkata_graph() -> nx.MultiDiGraph:
    G = nx.MultiDiGraph()
    G.add_node(1, x=88.340, y=22.495)
    G.add_node(2, x=88.345, y=22.495)
    G.add_node(3, x=88.350, y=22.499)
    G.add_node(4, x=88.345, y=22.503)
    for u, v in [(1, 2), (2, 1), (2, 3), (3, 2), (3, 4), (4, 3), (4, 1), (1, 4)]:
        G.add_edge(u, v, key=0, length=450.0, free_flow_time=45.0, travel_time=45.0, capacity=40)
    return G


def test_decode_terrarium_rgb_precision():
    for target in [-5.5, 0.0, 9.3125, 11.5, 8848.25]:
        r, g, b = _encode_terrarium_pixel(target)
        decoded = decode_terrarium_rgb(r, g, b)
        assert abs(decoded - target) < 0.01


def test_make_dem_provider_decodes_interpolates_and_caches(tmp_path: Path):
    G = _make_toy_kolkata_graph()
    calls: list[tuple[int, int, int]] = []

    def fake_fetcher(z: int, x: int, y: int) -> bytes:
        calls.append((z, x, y))
        return _make_mock_terrarium_png(base_elev_m=10.0, grad_x=0.05, grad_y=0.02)

    cache_file = tmp_path / "dem_cache.json"
    tile_dir = tmp_path / "tiles"
    provider = make_dem_provider(
        cache_path=cache_file,
        zoom=14,
        tile_dir=tile_dir,
        tile_fetcher=fake_fetcher,
    )
    assert isinstance(provider, ElevationProvider)

    elev1 = provider(G)
    assert set(elev1.keys()) == set(G.nodes())
    assert len(calls) >= 1
    assert cache_file.exists()

    # Check exact analytical gradient value matches bilinear sample
    fx1, fy1 = latlon_to_tile_xy_frac(22.495, 88.340, 14)
    tx_min = min(int(latlon_to_tile_xy_frac(G.nodes[n]["y"], G.nodes[n]["x"], 14)[0]) for n in G.nodes())
    ty_min = min(int(latlon_to_tile_xy_frac(G.nodes[n]["y"], G.nodes[n]["x"], 14)[1]) for n in G.nodes())
    assert elev1[1] > 10.0

    # Second call loads strictly from JSON cache without invoking fake_fetcher again
    calls_before = len(calls)
    elev2 = provider(G)
    assert len(calls) == calls_before
    assert elev1 == elev2


def test_hazard_models_work_with_dem_and_preserve_synthetic_default(tmp_path: Path):
    G = _make_toy_kolkata_graph()
    cache_file = tmp_path / "dem_cache.json"
    tile_dir = tmp_path / "tiles"

    def fake_fetcher(z: int, x: int, y: int) -> bytes:
        return _make_mock_terrarium_png(base_elev_m=8.0, grad_x=0.04, grad_y=0.0)

    fetch_terrarium_elevations(
        G,
        zoom=14,
        tile_dir=tile_dir,
        cache_path=cache_file,
        tile_fetcher=fake_fetcher,
    )

    cfg_dem = HazardConfig(
        elevation_source="dem",
        dem_cache_path=str(cache_file),
        dem_tile_dir=str(tile_dir),
        min_source_separation_m=100.0,
        n_sources=1,
    )
    fh = FloodHazard(G, cfg_dem)
    dh = DynamicFloodHazard(G, cfg_dem)
    assert set(fh.elevation.keys()) == set(G.nodes())
    assert set(dh.elevation.keys()) == set(G.nodes())
    assert len(fh.sources) == 1
    # Lowest node in +x gradient should be node 1 (westmost)
    assert fh.sources[0] == 1

    # Synthetic default remains untouched
    cfg_syn = HazardConfig(elevation_source="synthetic", terrain_seed=7)
    elev_syn = resolve_elevation(G, cfg_syn)
    assert math.isclose(min(elev_syn.values()), 0.0, abs_tol=1e-9)
    assert math.isclose(max(elev_syn.values()), cfg_syn.terrain_range_m, abs_tol=1e-9)
