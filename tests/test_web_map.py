"""Tests for trajectory recording and interactive web-map visualizer."""

from __future__ import annotations

import math
from pathlib import Path

import networkx as nx

from src.config import HazardConfig
from src.hazard.base import HazardModel
from src.hazard.dynamic_flood import DynamicFloodHazard
from src.routing.base import Evacuee, RoutingParams
from src.routing.planners import StaticRouter, TimeDependentRouter
from src.sim.multi_agent import simulate_population
from src.viz.web_map import (
    build_web_demo_payload,
    compute_flood_grid,
    render_web_demo_html,
)


class _StubHazard(HazardModel):
    def __init__(self, node_times: dict[int, float], edge_times: dict[tuple[int, int, int], float]):
        self._nt = node_times
        self._et = edge_times

    def node_arrival_time(self, n: int) -> float:
        return self._nt.get(n, math.inf)

    def edge_arrival_time(self, u: int, v: int, k: int) -> float:
        return self._et.get((u, v, k), math.inf)

    def is_edge_closed(self, u: int, v: int, k: int, t: float) -> bool:
        return t >= self.edge_arrival_time(u, v, k)

    def edge_speed_factor(self, u: int, v: int, k: int, t: float) -> float:
        a = self.edge_arrival_time(u, v, k)
        if t >= a:
            return 0.0
        if math.isfinite(a) and t > a - 180.0:
            return max(0.2, 1.0 - 0.8 * (t - (a - 180.0)) / 180.0)
        return 1.0

    def is_node_flooded(self, n: int, t: float) -> bool:
        return t >= self.node_arrival_time(n)

    def closed_edges(self, t: float) -> set[tuple[int, int, int]]:
        return {e for e, a in self._et.items() if t >= a}

    def closure_schedule(self) -> list[tuple[float, tuple[int, int, int]]]:
        return sorted((a, e) for e, a in self._et.items() if math.isfinite(a))


def _make_toy_graph() -> nx.MultiDiGraph:
    G = nx.MultiDiGraph()
    G.add_node(0, x=88.340, y=22.495)
    G.add_node(1, x=88.345, y=22.495)
    G.add_node(2, x=88.350, y=22.495)
    for u, v in [(0, 1), (1, 2)]:
        G.add_edge(
            u, v, key=0,
            length=500.0,
            free_flow_time=50.0,
            travel_time=50.0,
            flow_capacity=12.0,
            lanes_n=1,
            capacity=60,
            highway="secondary",
        )
    return G


def test_trajectory_sink_preserves_simulation_results():
    G = _make_toy_graph()
    hazard = _StubHazard(
        node_times={0: 400.0, 1: 400.0, 2: math.inf},
        edge_times={(0, 1, 0): 400.0, (1, 2, 0): 400.0},
    )
    agents = [
        Evacuee(id=1, origin=0, depart_time_s=0.0),
        Evacuee(id=2, origin=0, depart_time_s=350.0),
    ]
    params = RoutingParams(vehicle_speed_scale=1.0, sf_floor=0.05)

    res_plain = simulate_population(G, hazard, StaticRouter(), agents, {2}, params)
    traj: dict[int, list[tuple]] = {}
    res_traj = simulate_population(G, hazard, StaticRouter(), agents, {2}, params, trajectory_sink=traj)

    assert [r.safe for r in res_plain.agent_results] == [r.safe for r in res_traj.agent_results]
    assert res_traj.agent_results[0].safe is True
    assert res_traj.agent_results[1].safe is False
    assert len(traj[1]) == 2
    assert traj[1][-1][6] == "ok"
    assert len(traj[2]) >= 1
    assert traj[2][-1][6] == "trapped"


def test_flood_grid_and_html_export(tmp_path: Path):
    G = _make_toy_graph()
    hazard = _StubHazard(
        node_times={0: 10.0, 1: 200.0, 2: math.inf},
        edge_times={(0, 1, 0): 10.0, (1, 2, 0): 200.0},
    )

    fg = compute_flood_grid(G, hazard, grid_size=32)
    assert fg["size"] == 32
    assert len(fg["values_ds"]) == 32 * 32
    assert any(v >= 0 for v in fg["values_ds"])

    agents = [
        Evacuee(id=1, origin=0, depart_time_s=0.0),
        Evacuee(id=2, origin=0, depart_time_s=150.0),
    ]
    params = RoutingParams(vehicle_speed_scale=1.0, sf_floor=0.05)
    traj: dict[int, list[tuple]] = {}
    pop = simulate_population(G, hazard, StaticRouter(), agents, {2}, params, trajectory_sink=traj)

    payload = build_web_demo_payload(
        G=G,
        hazard=hazard,
        exits=[2],
        agents=agents,
        results_by_router={"static": (pop.agent_results, traj)},
        demand=2,
        seed_index=0,
    )
    out_html = render_web_demo_html(payload, tmp_path / "map.html", default_left="static", default_right="static")
    text = out_html.read_text(encoding="utf-8")

    assert out_html.exists()
    assert "__PAYLOAD_JSON__" not in text
    assert "__DEFAULT_LEFT__" not in text
    assert '"static"' in text
    assert "flood_grid" in text
    assert "reopen_ds" in text
    assert "cartocdn" not in text
    assert "arcgisonline.com" in text
    assert 'id="btnRecord"' in text
    assert "captureStream" in text
    assert "MediaRecorder" in text
    assert 'crossOrigin: "anonymous"' in text


def test_dynamic_flood_grows_shifts_recedes_and_reopens():
    # Build a 5x5 grid with coordinates around Kolkata so DynamicFloodHazard spans nodes cleanly
    G = nx.MultiDiGraph()
    for r in range(5):
        for c in range(5):
            nid = r * 5 + c
            G.add_node(nid, x=88.335 + c * 0.004, y=22.490 + r * 0.004)
    for r in range(5):
        for c in range(5):
            u = r * 5 + c
            for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < 5 and 0 <= nc < 5:
                    v = nr * 5 + nc
                    G.add_edge(
                        u, v, key=0,
                        length=400.0,
                        free_flow_time=40.0,
                        travel_time=40.0,
                        flow_capacity=12.0,
                        lanes_n=1,
                        capacity=60,
                        highway="secondary",
                    )

    h_cfg = HazardConfig(seed=3000, terrain_seed=7, ramp_min=3, horizon_min=60)
    dh = DynamicFloodHazard(G, h_cfg, recede_end_s=2280.0)

    closed_0 = len(dh.closed_edges(0.0))
    closed_peak = max(len(dh.closed_edges(m * 60.0)) for m in range(5, 30, 5))
    closed_end = len(dh.closed_edges(2400.0))

    assert closed_0 == 0
    assert 0 < closed_peak < G.number_of_edges()
    assert closed_end == 0

    fg = compute_flood_grid(G, dh, grid_size=24)
    assert "reopen_ds" in fg
    assert any(v >= 0 for v in fg["reopen_ds"])

    # Agent departing near t=2300s (after flood receded) safely evacuates via TimeDependentRouter
    agents = [Evacuee(id=1, origin=0, depart_time_s=2300.0)]
    params = RoutingParams(vehicle_speed_scale=1.0, sf_floor=0.05)
    pop = simulate_population(G, dh, TimeDependentRouter(), agents, {24}, params)
    assert pop.agent_results[0].safe is True


def test_build_presentation_html(tmp_path: Path):
    from src.viz.presentation import build_presentation_html

    G = _make_toy_graph()
    hazard = _StubHazard(
        node_times={0: 200.0, 1: 200.0, 2: math.inf},
        edge_times={(0, 1, 0): 200.0, (1, 2, 0): 200.0},
    )
    agents = [
        Evacuee(id=1, origin=0, depart_time_s=0.0),
        Evacuee(id=2, origin=0, depart_time_s=250.0),
    ]
    params = RoutingParams(vehicle_speed_scale=1.0, sf_floor=0.05)

    res_by_router = {}
    for name in ("static", "coordinated_online"):
        traj: dict[int, list[tuple]] = {}
        pop = simulate_population(G, hazard, StaticRouter(), agents, {2}, params, trajectory_sink=traj)
        res_by_router[name] = (pop.agent_results, traj)

    payload = build_web_demo_payload(
        G=G,
        hazard=hazard,
        exits=[2],
        agents=agents,
        results_by_router=res_by_router,
        demand=2,
        seed_index=0,
    )
    bench_html = render_web_demo_html(payload, tmp_path / "bench.html")
    pres_html, stats = build_presentation_html(bench_html, tmp_path / "pres.html")
    text = pres_html.read_text(encoding="utf-8")

    assert pres_html.exists()
    assert "Flood Evacuation: Tollygunge, 2,000 vehicles" in text
    assert "Without coordination (fixed routes)" in text
    assert "Our router" in text
    assert "<select" not in text
    assert 'type="checkbox"' not in text
    assert "Flooded road" in text
    assert "Traffic jam" in text
    assert "Got out" in text
    assert "Did not get out" in text
    assert "Average wait in queue" in text
    assert 'id="btnRecord"' in text
    assert "captureStream" in text
    assert "MediaRecorder" in text
    assert 'crossOrigin: "anonymous"' in text
    assert stats["static"]["n_safe"] == 1
    assert stats["static"]["n_no_route"] == 1

