#!/usr/bin/env python
"""Fetch and cache real SRTM/NASADEM DEM elevation for the study-area graph (Task 2b).

Usage
-----
    python scripts/fetch_dem.py
    python scripts/fetch_dem.py --force
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import HazardConfig, StudyAreaConfig, load_config  # noqa: E402
from src.graph.loader import get_or_build_graph  # noqa: E402
from src.hazard.terrain import fetch_terrarium_elevations  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch real DEM elevation for graph nodes.")
    parser.add_argument("--graph-config", default="configs/study_area.yaml")
    parser.add_argument("--hazard-config", default="configs/hazard.yaml")
    parser.add_argument("--force", action="store_true", help="Re-download tiles and overwrite cache")
    args = parser.parse_args()

    graph_cfg = load_config(PROJECT_ROOT / args.graph_config, StudyAreaConfig)
    hazard_cfg = load_config(PROJECT_ROOT / args.hazard_config, HazardConfig)
    G = get_or_build_graph(graph_cfg)

    elevations, meta = fetch_terrarium_elevations(
        G,
        zoom=int(hazard_cfg.dem_zoom),
        tile_dir=PROJECT_ROOT / hazard_cfg.dem_tile_dir,
        cache_path=PROJECT_ROOT / hazard_cfg.dem_cache_path,
        force=args.force,
    )

    vals = np.array([elevations[n] for n in G.nodes()], dtype=np.float64)
    sorted_nodes = sorted(G.nodes(), key=lambda n: elevations[n])

    print("=" * 60)
    print("REAL DEM ELEVATION SUMMARY (Task 2b)")
    print("=" * 60)
    print(f"Source     : {meta.get('source')}")
    print(f"Zoom       : {meta.get('zoom')}")
    print(f"Tiles      : {', '.join(meta.get('tiles', []))}")
    print(f"Nodes      : {len(vals)}")
    print(f"Min / Max  : {vals.min():.2f} m  /  {vals.max():.2f} m")
    print(f"P05 / P95  : {np.percentile(vals, 5):.2f} m  /  {np.percentile(vals, 95):.2f} m")
    print(f"Mean ± Std : {vals.mean():.2f} m  ±  {vals.std():.2f} m")
    print(f"Cache JSON : {PROJECT_ROOT / hazard_cfg.dem_cache_path}")
    print("\nLowest 5 intersection nodes (flood nucleation candidates):")
    for n in sorted_nodes[:5]:
        print(
            f"  Node {n:<12d} lat={G.nodes[n]['y']:.5f} lon={G.nodes[n]['x']:.5f} "
            f"elev={elevations[n]:.2f} m"
        )
    print("=" * 60)


if __name__ == "__main__":
    main()
