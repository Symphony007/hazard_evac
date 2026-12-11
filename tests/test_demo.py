"""Tests for SUMO demo visualization, HUD, stitching, seed picker, and dry mode (Task 9a).

No GUI / display is required:
 (a) flood polygon builder returns closed shapes with expected colour & layer on a toy net
 (b) HUD statistics computed from a mocked step stream
 (c) frame stitching with dummy images produces expected dimensions and title pixels
 (d) auto seed picking on mocked per-run JSON records
 (e) dry mode on the toy net runs end-to-end without errors (marked 'sumo')
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
import traci.constants as tc
from PIL import Image

from scripts.demo_sumo import run_demo
from src.scenario import Evacuee
from src.sumo.demo import (
    DEFAULT_FLOOD_LAYER,
    FLOOD_COLOR_RGBA,
    HEADER_HEIGHT,
    HUD_HEIGHT,
    PANE_GAP,
    RAMP_COLOR_RGBA,
    TITLE_HEIGHT,
    DemoHudTracker,
    HudSnapshot,
    build_edge_flood_polygons,
    compose_side_by_side_frame,
    pick_best_seed,
)
from src.sumo.network import export_network_to_sumo, find_sumo_binary
from src.sumo.routes import SumoNetCache

HAS_SUMO = False
try:
    find_sumo_binary("sumo")
    find_sumo_binary("netconvert")
    HAS_SUMO = True
except Exception:
    HAS_SUMO = False

requires_sumo = pytest.mark.skipif(
    not HAS_SUMO,
    reason="SUMO binaries (sumo, netconvert) not found in PATH or SUMO_HOME",
)


def _build_toy_network(tmp_path: Path) -> tuple[nx.MultiDiGraph, dict]:
    """Create a minimal 3-node straight corridor toy net for tests."""
    G = nx.MultiDiGraph()
    G.add_node(0, x=0.0, y=0.0)
    G.add_node(1, x=100.0, y=0.0)
    G.add_node(2, x=200.0, y=0.0)
    for u, v in [(0, 1), (1, 2)]:
        G.add_edge(
            u, v, key=0,
            length=100.0,
            speed_kph=36.0,
            lanes_n=1,
            highway="secondary",
            free_flow_time=10.0,
            travel_time=10.0,
            flow_capacity=12.0,
        )
    res = export_network_to_sumo(G, tmp_path, vehicle_speed_scale=1.0, run_netconvert=True)
    SumoNetCache.clear()
    return G, res


# ---------------------------------------------------------------------------
# Test (a): Flood polygon builder returns closed shapes with right colour/layer
# ---------------------------------------------------------------------------

@requires_sumo
def test_flood_polygon_builder_closed_shapes_color_layer(tmp_path: Path):
    _, res = _build_toy_network(tmp_path)
    flood_times = {"e0_1_0": 240.0, "e1_2_0": math.inf}

    polys, total_len = build_edge_flood_polygons(
        net_path=res["net_path"],
        flood_times_by_sumo_edge=flood_times,
        ramp_s=180.0,
    )

    assert abs(total_len - 200.0) < 1.0
    assert len(polys) == 1
    p = polys[0]
    assert p.edge_id == "e0_1_0"
    assert p.flood_time_s == 240.0
    assert p.ramp_start_s == 60.0
    assert p.flood_color == FLOOD_COLOR_RGBA
    assert p.ramp_color == RAMP_COLOR_RGBA
    assert p.layer == DEFAULT_FLOOD_LAYER
    assert p.layer > 0  # above roads (layer 0)

    # Closed polygon ring: first == last vertex, >= 5 points, spans both sides of edge
    assert len(p.shape) >= 5
    assert p.shape[0] == p.shape[-1]
    ys = [pt[1] for pt in p.shape]
    assert min(ys) < 0.0 and max(ys) > 0.0


# ---------------------------------------------------------------------------
# Test (b): HUD statistics from mocked step stream
# ---------------------------------------------------------------------------

def test_hud_statistics_from_mocked_step_stream():
    _, res_polys = [], []
    from src.sumo.demo import FloodEdgePolygon

    polys = [
        FloodEdgePolygon(
            edge_id="e0_1_0",
            length_m=100.0,
            flood_time_s=20.0,
            ramp_start_s=0.0,
            shape=[(0.0, -4.0), (100.0, -4.0), (100.0, 4.0), (0.0, 4.0), (0.0, -4.0)],
        ),
        FloodEdgePolygon(
            edge_id="e1_2_0",
            length_m=300.0,
            flood_time_s=60.0,
            ramp_start_s=0.0,
            shape=[(100.0, -4.0), (400.0, -4.0), (400.0, 4.0), (100.0, 4.0), (100.0, -4.0)],
        ),
    ]
    tracker = DemoHudTracker(
        router_name="static",
        total_agents=5,
        at_exit_count=1,
        flood_polygons=polys,
        total_network_length_m=400.0,
        step_length_s=5.0,
    )

    # Step 1 (t=10): veh_0 moving, veh_1 stopped (<0.1 m/s -> +5s wait)
    s1 = tracker.update(
        t_now=10.0,
        departed_ids=["veh_0", "veh_1"],
        arrived_ids=[],
        trapped_count_step=0,
        sub_results={
            "veh_0": {tc.VAR_SPEED: 4.5},
            "veh_1": {tc.VAR_SPEED: 0.0},
        },
    )
    assert s1.time_str == "00:10"
    assert s1.router_name == "static"
    assert s1.moving == 2
    assert s1.arrived == 1  # includes 1 at_exit
    assert s1.trapped == 0
    assert abs(s1.pct_road_flooded - 0.0) < 1e-6
    assert abs(s1.mean_waiting_s - 2.5) < 1e-6  # (0 + 5) / 2

    # Step 2 (t=25): e0_1_0 (100/400 = 25%) flooded; veh_0 arrived, veh_1 trapped
    s2 = tracker.update(
        t_now=25.0,
        departed_ids=[],
        arrived_ids=["veh_0"],
        trapped_count_step=1,
        sub_results={},
    )
    assert s2.time_str == "00:25"
    assert s2.moving == 0
    assert s2.arrived == 2
    assert s2.trapped == 1
    assert abs(s2.pct_road_flooded - 25.0) < 1e-6
    assert abs(s2.mean_waiting_s - 2.5) < 1e-6


# ---------------------------------------------------------------------------
# Test (c): Frame stitching size and title text
# ---------------------------------------------------------------------------

def test_frame_stitching_size_and_title_text():
    pane_w, pane_h = 320, 240
    left_img = Image.new("RGB", (pane_w, pane_h), (230, 230, 230))
    right_img = Image.new("RGB", (pane_w, pane_h), (210, 225, 210))

    hud_l = HudSnapshot(
        t_now_s=65.0, time_str="01:05", router_name="static",
        moving=12, arrived=40, trapped=5, pct_road_flooded=10.5, mean_waiting_s=18.2,
    )
    hud_r = HudSnapshot(
        t_now_s=65.0, time_str="01:05", router_name="coordinated_online",
        moving=10, arrived=45, trapped=1, pct_road_flooded=10.5, mean_waiting_s=7.4,
    )

    stitched = compose_side_by_side_frame(left_img, hud_l, right_img, hud_r, t_now_s=65.0)

    expected_w = 2 * pane_w + PANE_GAP
    expected_h = HEADER_HEIGHT + TITLE_HEIGHT + pane_h + HUD_HEIGHT
    assert stitched.size == (expected_w, expected_h)

    # Verify non-uniform pixels (drawn title text) exist in both header & router title strips
    arr = np.asarray(stitched)
    header_patch = arr[10:HEADER_HEIGHT - 10, :, :]
    assert header_patch.std() > 5.0  # text rendered on dark header background

    left_title_patch = arr[HEADER_HEIGHT + 5:HEADER_HEIGHT + TITLE_HEIGHT - 5, :pane_w, :]
    right_title_patch = arr[HEADER_HEIGHT + 5:HEADER_HEIGHT + TITLE_HEIGHT - 5, pane_w + PANE_GAP:, :]
    assert left_title_patch.std() > 5.0
    assert right_title_patch.std() > 5.0


# ---------------------------------------------------------------------------
# Test (d): Auto seed picking on mocked records
# ---------------------------------------------------------------------------

def test_auto_seed_picking_on_mocked_records(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    # Seed 0: diff = |20 - 15| = 5
    # Seed 1: diff = |32 - 4| = 28  <-- best
    # Seed 2: diff = |18 - 10| = 8
    mock_data = [
        (0, "static", 20.0, 80.0),
        (0, "coordinated_online", 15.0, 85.0),
        (1, "static", 32.0, 68.0),
        (1, "coordinated_online", 4.0, 96.0),
        (2, "static", 18.0, 82.0),
        (2, "coordinated_online", 10.0, 90.0),
    ]
    for s_idx, router, trapped, safe in mock_data:
        p = raw_dir / f"result_demand1500_seed{s_idx}_{router}.json"
        p.write_text(
            json.dumps({
                "demand": 1500,
                "seed_index": s_idx,
                "router_name": router,
                "sumo_trapped_pct": trapped,
                "sumo_safe_pct": safe,
            }),
            encoding="utf-8",
        )

    best_seed, info = pick_best_seed(raw_dir, demand=1500, router_a="static", router_b="coordinated_online")
    assert best_seed == 1
    assert abs(info["best"]["abs_diff_trapped_pp"] - 28.0) < 1e-6


# ---------------------------------------------------------------------------
# Test (e): Dry mode on toy net runs without errors
# ---------------------------------------------------------------------------

@pytest.mark.sumo
@requires_sumo
def test_demo_dry_mode_on_toy_net(tmp_path: Path):
    net_dir = tmp_path / "net"
    _, res = _build_toy_network(net_dir)

    vtype_path = net_dir / "vtype.add.xml"
    vtype_path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<additional>\n'
        '    <vType id="calib_vtype" length="5.0" minGap="2.5" '
        'accel="2.6" decel="4.5" sigma="0.0" tau="1.0"/>\n'
        '</additional>\n',
        encoding="utf-8",
    )

    agents = [
        Evacuee(id=1, origin=0, depart_time_s=0.0),
        Evacuee(id=2, origin=0, depart_time_s=5.0),
    ]
    routes_by_router = {
        "static": {
            1: [(0, 1, 0), (1, 2, 0)],
            2: [(0, 1, 0), (1, 2, 0)],
        },
        "coordinated_online": {
            1: [(0, 1, 0), (1, 2, 0)],
            2: [(0, 1, 0), (1, 2, 0)],
        },
    }
    # Edge e1_2_0 floods at t=12s so agent 2 (depart 5s) gets trapped while agent 1 (depart 0s) arrives?
    #Wait: at 10 m/s over 200m, free-flow takes ~20s, so flooding e1_2_0 at 15s traps both or flooding at 22s traps #2!
    flood_times = {"e0_1_0": math.inf, "e1_2_0": 23.0}

    out_dir = tmp_path / "demo_out"
    result = run_demo(
        net_path=res["net_path"],
        vtype_path=vtype_path,
        edge_map_g2s=res["edge_map"]["graph_to_sumo"],
        flood_times_by_sumo_edge=flood_times,
        exits=[2],
        agents=agents,
        routes_by_router=routes_by_router,
        routers=["static", "coordinated_online"],
        demand=2,
        seed_index=0,
        out_dir=out_dir,
        mode="dry",
        step_length_s=1.0,
        horizon_s=120,
        ramp_s=10.0,
    )

    assert result["mode"] == "dry"
    assert len(result["final_hud"]) == 2
    assert result["outcomes"]["static"][1].status == "ARRIVED"
    assert result["outcomes"]["static"][2].status == "TRAPPED"
    assert result["final_hud"][0].arrived == 1
    assert result["final_hud"][0].trapped == 1
    assert abs(result["final_hud"][0].pct_road_flooded - 50.0) < 1.0
    assert result["mp4_path"] is None
    assert result["gif_path"] is None
