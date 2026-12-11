"""Configuration loader for YAML config files."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class StudyAreaConfig:
    """Configuration for the study area road network."""

    name: str = "tollygunge_test"
    center_lat: float = 22.4985
    center_lon: float = 88.3450
    dist_m: int = 1500
    network_type: str = "drive"
    default_lanes: int = 1
    lanes_by_highway: dict[str, int] = field(
        default_factory=lambda: {
            "motorway": 3,
            "trunk": 3,
            "primary": 2,
            "secondary": 2,
            "tertiary": 1,
            "unclassified": 1,
            "residential": 1,
            "living_street": 1,
            "service": 1,
        }
    )
    capacity_per_lane_veh_per_km: int = 120
    min_edge_capacity: int = 2
    flow_rate_veh_per_min_per_lane: int = 12
    cache_path: str = "data/graph.graphml"


@dataclass
class HazardConfig:
    """Configuration for the flood hazard simulator."""

    terrain_seed: int = 7
    terrain_n_bumps: int = 6
    terrain_range_m: float = 3.0
    seed: int = 42
    n_sources: int = 2
    source_selection: str = "lowest_elevation"
    explicit_sources: list[list[float]] = field(default_factory=list)
    min_source_separation_m: float = 600.0
    spread_speed_m_per_min: float = 30.0
    terrain_gamma: float = 1.0
    noise_sigma: float = 0.15
    ramp_min: float = 3.0
    min_speed_factor: float = 0.2
    horizon_min: float = 60.0
    elevation_source: str = "synthetic"   # "synthetic" | "dem"
    dem_cache_path: str = "data/dem_elevation.json"
    dem_tile_dir: str = "data/dem_tiles"
    dem_zoom: int = 14


@dataclass
class ScenarioConfig:
    """Configuration for evacuation scenario generation and experiment sweep."""

    scenario_seed: int = 11
    n_exits: int = 6
    exit_min_dist_from_center_m: float = 1200.0
    exit_mode: str = "sector"
    exit_safe_margin_min: float = 15.0
    min_exits_required: int = 3
    n_evacuees: int = 300
    depart_window_min: float = 20.0
    vehicle_speed_scale: float = 0.5
    sf_floor: float = 0.05
    flood_speed_sweep_m_per_min: list[float] = field(
        default_factory=lambda: [30.0, 60.0, 120.0, 240.0]
    )
    example_flood_speed_m_per_min: float = 120.0


@dataclass
class ExperimentConfig:
    """Configuration for multi-seed experiments and statistical evaluation."""

    n_seeds: int = 30
    n_seeds_stress: int = 10
    base_hazard_seed: int = 1000
    base_scenario_seed: int = 2000
    main_speeds_m_per_min: list[float] = field(
        default_factory=lambda: [30.0, 40.0, 50.0, 60.0, 75.0, 90.0]
    )
    stress_speeds_m_per_min: list[float] = field(
        default_factory=lambda: [120.0, 240.0]
    )
    example_speed_m_per_min: float = 60.0
    example_seed_index: int = 0
    workers: int = 4
    ci_level: float = 0.95
    output_dir: str = "outputs/task4"
    vary_terrain: bool = False


@dataclass
class TrafficConfig:
    """Configuration for point-queue traffic dynamics."""

    replan_interval_s: float = 60.0


@dataclass
class CoordinatedConfig:
    """Configuration for coordinated capacity reservation router."""

    planning_mode: str = "online"
    flood_safety_margin_s: float = 0.0
    replan_interval_s: float | None = None
    fallback_on_infeasible: bool = True


@dataclass
class CongestionConfig:
    """Configuration for multi-agent demand sweep experiments."""

    flood_speed_m_per_min: float = 60.0
    demand_levels: list[int] = field(
        default_factory=lambda: [100, 300, 600, 1000, 1500]
    )
    n_seeds: int = 10
    base_hazard_seed: int = 3000
    base_scenario_seed: int = 4000
    routers: list[str] = field(
        default_factory=lambda: ["static", "reactive", "time_dependent", "selfish"]
    )
    workers: int = 4
    output_dir: str = "outputs/task5"
    example_demand: int = 1000
    example_seed_index: int = 0
    ci_level: float = 0.95


@dataclass
class ExactConfig:
    """Configuration for exact time-expanded min-cost flow benchmark."""

    dt_s: int = 5
    horizon_s: int = 2400
    big_m_factor: int = 10
    max_arcs: int = 6000000
    max_solve_s: int = 1800
    rounding: str = "ceil"


@dataclass
class GapConfig:
    """Configuration for Task 7b optimality-gap experiment."""

    flood_speed_m_per_min: float = 60.0
    demand_levels: list[int] = field(default_factory=lambda: [1500, 2000, 2500])
    n_seeds: int = 5
    base_hazard_seed: int = 3000
    base_scenario_seed: int = 4000
    heuristics: list[str] = field(
        default_factory=lambda: ["time_dependent", "selfish", "selfish_forecast", "coordinated_online"]
    )
    workers: int = 2
    output_dir: str = "outputs/task7"
    ci_level: float = 0.95


@dataclass
class SumoConfig:
    """Configuration for SUMO microscopic traffic simulation."""

    sumo_dir: str = "sumo"
    step_length_s: float = 1.0
    time_to_teleport: int = -1
    vehicle_length: float = 5.0
    min_gap: float = 3.3
    accel: float = 2.6
    decel: float = 4.5
    sigma: float = 0.0
    tau: float = 3.12
    # speed_multiplier: global edge-speed multiplier applied on top of vehicle_speed_scale.
    # Iterated by calibrate_sumo_speed.py so that SUMO free-flow travel times match the
    # point-queue baseline (target ratio 1.0 ± 5%).  Default 1.0 = no extra scaling.
    speed_multiplier: float = 1.0



@dataclass
class SumoExperimentConfig:
    """Configuration for the SUMO validation experiment (Task 8b)."""

    routers: list[str] = field(
        default_factory=lambda: [
            "static",
            "time_dependent",
            "selfish",
            "selfish_forecast",
            "coordinated_online",
        ]
    )
    demand_levels: list[int] = field(default_factory=lambda: [1000, 2000])
    n_seeds: int = 3
    base_hazard_seed: int = 3000
    base_scenario_seed: int = 4000
    flood_speed_m_per_min: float = 60.0
    workers: int = 3
    output_dir: str = "outputs/task8"
    ci_level: float = 0.95
    horizon_s: int = 3600
    dispatch_all: bool = False


def load_config(path: str | Path, config_cls: type = StudyAreaConfig):
    """Load a YAML config file into a dataclass.

    Parameters
    ----------
    path : str or Path
        Path to the YAML configuration file.
    config_cls : type
        Dataclass to instantiate (default: StudyAreaConfig).

    Returns
    -------
    dataclass instance
        Parsed configuration.
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    fields = {f.name for f in getattr(config_cls, "__dataclass_fields__", {}).values()}
    filtered = {k: v for k, v in raw.items() if k in fields} if fields else raw
    return config_cls(**filtered)
