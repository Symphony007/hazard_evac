#!/usr/bin/env python
"""Generate an interactive real-world web-map evacuation visualizer (HTML5 + Leaflet).

Simulates the selected routers in our continuous-time point-queue simulator,
captures smooth edge-by-edge trajectories and queue times, interpolates a smooth
real-time flood hazard zone grid, and exports a standalone browser application
with synchronized side-by-side maps, 60 fps directional arrows, and live charts.

Usage
-----
  python scripts/build_web_demo.py
  python scripts/build_web_demo.py --demand 1500 --seed-index 0 --open
  python scripts/build_web_demo.py --left time_dependent --right coordinated_online --open
"""

from __future__ import annotations

import argparse
import sys
import time
import webbrowser
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CoordinatedConfig,
    HazardConfig,
    ScenarioConfig,
    StudyAreaConfig,
    SumoExperimentConfig,
    TrafficConfig,
    load_config,
)
from src.experiment.ladder_runner import instantiate_router
from src.graph.loader import get_or_build_graph
from src.hazard.dynamic_flood import DynamicFloodHazard
from src.hazard.flood import FloodHazard
from src.routing.base import make_routing_params
from src.scenario import build_exits, generate_agents
from src.sim.multi_agent import simulate_population
from src.sumo.demo import pick_best_seed
from src.viz.web_map import build_web_demo_payload, render_web_demo_html


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build interactive HTML5 + Leaflet evacuation map visualizer."
    )
    parser.add_argument("--graph-config", default="configs/study_area.yaml")
    parser.add_argument("--hazard-config", default="configs/hazard.yaml")
    parser.add_argument("--scenario-config", default="configs/scenario.yaml")
    parser.add_argument("--traffic-config", default="configs/traffic.yaml")
    parser.add_argument("--coord-config", default="configs/coordinated.yaml")
    parser.add_argument("--exp-config", default="configs/sumo_experiment.yaml")
    parser.add_argument("--demand", type=int, default=1500)
    parser.add_argument("--seed-index", default="0", help="Seed index or 'auto'")
    parser.add_argument(
        "--routers",
        nargs="+",
        default=[
            "static",
            "time_dependent",
            "selfish",
            "selfish_forecast",
            "coordinated_online",
        ],
    )
    parser.add_argument("--left", default="static", help="Default left-pane router")
    parser.add_argument("--right", default="coordinated_online", help="Default right-pane router")
    parser.add_argument(
        "--hazard-mode",
        choices=["dynamic", "monotonic"],
        default="dynamic",
        help="dynamic: shifting/receding surge wave; monotonic: original benchmark flood",
    )
    parser.add_argument(
        "--elevation",
        choices=["dem", "synthetic"],
        default="dem",
        help="dem: real SRTM/NASADEM elevation for Kolkata; synthetic: Task 2a Gaussian terrain",
    )
    parser.add_argument("--out", default="outputs/demo/evacuation_map.html")
    parser.add_argument("--open", action="store_true", help="Open HTML file in default browser")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    graph_cfg = load_config(PROJECT_ROOT / args.graph_config, StudyAreaConfig)
    hazard_cfg = load_config(PROJECT_ROOT / args.hazard_config, HazardConfig)
    scenario_cfg = load_config(PROJECT_ROOT / args.scenario_config, ScenarioConfig)
    traffic_cfg = load_config(PROJECT_ROOT / args.traffic_config, TrafficConfig)
    exp_cfg = load_config(PROJECT_ROOT / args.exp_config, SumoExperimentConfig)

    coord_path = PROJECT_ROOT / args.coord_config
    coord_cfg = load_config(coord_path, CoordinatedConfig) if coord_path.exists() else CoordinatedConfig()

    if str(args.seed_index).lower() == "auto":
        raw_dir = PROJECT_ROOT / exp_cfg.output_dir / "raw"
        seed_index, _ = pick_best_seed(raw_dir, args.demand, args.left, args.right)
    else:
        seed_index = int(args.seed_index)

    t0 = time.perf_counter()
    G = get_or_build_graph(graph_cfg)

    hazard_seed = exp_cfg.base_hazard_seed + seed_index
    scenario_seed = exp_cfg.base_scenario_seed + seed_index

    h_cfg = replace(
        hazard_cfg,
        spread_speed_m_per_min=float(exp_cfg.flood_speed_m_per_min),
        seed=int(hazard_seed),
        terrain_seed=int(hazard_cfg.terrain_seed),
        elevation_source=args.elevation,
    )
    if args.hazard_mode == "dynamic":
        hazard = DynamicFloodHazard(G, h_cfg)
    else:
        hazard = FloodHazard(G, h_cfg)

    elev_vals = np.array(list(hazard.elevation.values()), dtype=np.float64)
    print(
        f"[web_demo] Elevation ({args.elevation}): min={elev_vals.min():.2f}m, "
        f"max={elev_vals.max():.2f}m, mean={elev_vals.mean():.2f}m"
    )

    exits, _ = build_exits(
        G=G,
        hazard=hazard,
        scenario_cfg=scenario_cfg,
        center_lat=graph_cfg.center_lat,
        center_lon=graph_cfg.center_lon,
        horizon_min=h_cfg.horizon_min,
    )

    rng = np.random.default_rng(scenario_seed)
    max_sample = max(max(exp_cfg.demand_levels), int(args.demand))
    full_sample = generate_agents(
        G=G,
        hazard=hazard,
        exits=exits,
        scenario_cfg=replace(scenario_cfg, n_evacuees=max_sample),
        rng=rng,
    )
    agents = full_sample[: int(args.demand)]
    params = make_routing_params(scenario_cfg)

    results_by_router: dict[str, tuple[Any, dict[int, list[tuple]]]] = {}
    for r_name in args.routers:
        router = instantiate_router(r_name, traffic_cfg, coord_cfg)
        traj_sink: dict[int, list[tuple]] = {}
        pop_res = simulate_population(
            G=G,
            hazard=hazard,
            router=router,
            agents=agents,
            exits=exits,
            params=params,
            traffic_cfg=traffic_cfg,
            trajectory_sink=traj_sink,
        )
        n_safe = sum(1 for r in pop_res.agent_results if r.safe)
        mean_q = float(np.mean([r.queue_delay_s for r in pop_res.agent_results]))
        print(
            f"  [{r_name:<18}] safe={100.0 * n_safe / len(agents):5.1f}% "
            f"({n_safe}/{len(agents)}) | mean_queue={mean_q:5.1f}s"
        )
        results_by_router[r_name] = (pop_res.agent_results, traj_sink)

    payload = build_web_demo_payload(
        G=G,
        hazard=hazard,
        exits=exits,
        agents=agents,
        results_by_router=results_by_router,
        ramp_s=float(h_cfg.ramp_min) * 60.0,
        demand=args.demand,
        seed_index=seed_index,
        flood_speed_m_per_min=float(exp_cfg.flood_speed_m_per_min),
    )

    out_path = PROJECT_ROOT / args.out
    render_web_demo_html(
        payload,
        out_path=out_path,
        default_left=args.left,
        default_right=args.right,
    )
    dt = time.perf_counter() - t0
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(f"\n[web_demo] Wrote {out_path} ({size_mb:.2f} MB) in {dt:.1f}s")

    if args.open:
        webbrowser.open(out_path.resolve().as_uri())


if __name__ == "__main__":
    main()
