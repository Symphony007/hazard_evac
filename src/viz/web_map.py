"""Self-contained interactive web-map evacuation visualizer (HTML5 + Leaflet/Canvas).

Generates a single standalone HTML file showing:
- Real-world interactive map of the Kolkata road network (nodes/curved edges,
  zoom/pan, basemap switcher with automatic offline vector fallback).
- Smoothly shifting real-time flood hazard zone (160x160 spatially interpolated
  flood arrival & 3-minute slowdown ramp field rendered at 60 fps via ImageData).
- Smooth continuous-time vehicle trajectories rendered as crisp directional
  arrows (or car capsules/dots) following exact edge geometries, colored by
  free-flow / flood-slowdown / queued status, plus intersection congestion glow
  and temporary trapped markers.
- Synchronized side-by-side comparison of two routers with live HUD cards and
  an interactive timeline scrubber + diverging survival chart.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from src.hazard.base import HazardModel
from src.sim.multi_agent import AgentResult


def _highway_tier(highway: Any) -> int:
    if isinstance(highway, list):
        highway = highway[0] if highway else ""
    hw = str(highway).lower()
    if any(k in hw for k in ("motorway", "trunk", "primary", "secondary")):
        return 2
    if "tertiary" in hw:
        return 1
    return 0


def compute_flood_grid(
    G: nx.MultiDiGraph,
    hazard: HazardModel,
    grid_size: int = 160,
    pad_deg: float = 0.0036,
    max_influence_deg: float = 0.0020,
) -> dict[str, Any]:
    """Interpolate node flood arrival times onto a regular lat/lon grid using IDW.

    Returns compact quantized grid data (tenths of a second; -1 where never flooded
    or outside ``max_influence_deg`` of the road network).
    """
    nodes = list(G.nodes())
    coords = np.array([[float(G.nodes[n]["y"]), float(G.nodes[n]["x"])] for n in nodes], dtype=np.float64)
    node_times = np.array([float(hazard.node_arrival_time(n)) for n in nodes], dtype=np.float64)
    if hasattr(hazard, "node_reopen_time"):
        node_reopens = np.array([float(hazard.node_reopen_time(n)) for n in nodes], dtype=np.float64)
    else:
        node_reopens = np.full(len(nodes), np.inf, dtype=np.float64)

    lat_min = float(coords[:, 0].min()) - pad_deg
    lat_max = float(coords[:, 0].max()) + pad_deg
    lon_min = float(coords[:, 1].min()) - pad_deg
    lon_max = float(coords[:, 1].max()) + pad_deg

    lats = np.linspace(lat_max, lat_min, grid_size)  # top-to-bottom image order
    lons = np.linspace(lon_min, lon_max, grid_size)
    lon_g, lat_g = np.meshgrid(lons, lats)
    query_pts = np.column_stack([lat_g.ravel(), lon_g.ravel()])

    tree = cKDTree(coords)
    k = min(4, len(nodes))
    dists, idxs = tree.query(query_pts, k=k)
    if k == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    nearest_times = node_times[idxs]
    nearest_reopens = node_reopens[idxs]
    min_dist = dists[:, 0]

    # Inverse-distance weighting over finite-arrival neighbors; if all k neighbors
    # never flood (or pixel is beyond road footprint), mark -1.
    finite_mask = np.isfinite(nearest_times)
    any_finite = finite_mask.any(axis=1) & (min_dist <= max_influence_deg)

    weights = np.where(finite_mask, 1.0 / (dists ** 2 + 1e-11), 0.0)
    w_sum = weights.sum(axis=1)
    safe_times = np.where(finite_mask, nearest_times, 0.0)
    interp = np.where(
        any_finite & (w_sum > 0),
        (weights * safe_times).sum(axis=1) / np.where(w_sum > 0, w_sum, 1.0),
        np.inf,
    )

    reopen_finite = finite_mask & np.isfinite(nearest_reopens)
    w_reopen = np.where(reopen_finite, weights, 0.0)
    wr_sum = w_reopen.sum(axis=1)
    safe_reopens = np.where(reopen_finite, nearest_reopens, 0.0)
    interp_reopen = np.where(
        any_finite & (wr_sum > 0),
        (w_reopen * safe_reopens).sum(axis=1) / np.where(wr_sum > 0, wr_sum, 1.0),
        np.inf,
    )
    interp_reopen = np.where(
        np.isfinite(interp) & np.isfinite(interp_reopen),
        np.maximum(interp + 10.0, interp_reopen),
        np.inf,
    )

    # Quantize to tenths of a second (-1 = never floods / never reopens)
    quantized = [
        int(round(val * 10.0)) if math.isfinite(val) else -1
        for val in interp
    ]
    quantized_reopen = [
        int(round(val * 10.0)) if math.isfinite(val) else -1
        for val in interp_reopen
    ]

    return {
        "size": int(grid_size),
        "lat_min": round(lat_min, 6),
        "lat_max": round(lat_max, 6),
        "lon_min": round(lon_min, 6),
        "lon_max": round(lon_max, 6),
        "values_ds": quantized,
        "reopen_ds": quantized_reopen,
    }


def _compute_series(
    agent_summaries: Sequence[dict[str, Any]],
    trajectories: Sequence[list[list[Any]]],
    edge_flood_times: Sequence[float],
    edge_reopen_times: Sequence[float],
    edge_lengths: Sequence[float],
    horizon_s: float,
    step_s: float = 5.0,
) -> list[dict[str, Any]]:
    """Compute timeline summary statistics every ``step_s`` seconds."""
    n_agents = max(1, len(agent_summaries))
    total_len_m = sum(edge_lengths) if edge_lengths else 1.0
    flood_windows = [
        (ft, rt, ln)
        for ft, rt, ln in zip(edge_flood_times, edge_reopen_times, edge_lengths)
        if math.isfinite(ft)
    ]

    series: list[dict[str, Any]] = []
    t = 0.0
    while t <= horizon_s + 1e-6:
        safe = 0
        trapped = 0
        no_route = 0
        moving = 0
        queued = 0
        cum_wait = 0.0
        departed = 0

        for ag, segs in zip(agent_summaries, trajectories):
            t_dep = ag["depart_s"]
            if ag["status"] == "at_exit":
                if t >= t_dep:
                    safe += 1
                    departed += 1
                continue
            if ag["status"] == "no_route":
                if t >= t_dep:
                    no_route += 1
                    trapped += 1
                    departed += 1
                continue

            if t < t_dep:
                continue
            departed += 1

            t_end = ag["end_s"]
            if t >= t_end:
                if ag["status"] == "safe":
                    safe += 1
                else:
                    trapped += 1
                cum_wait += ag["total_wait_s"]
                continue

            moving += 1
            for seg in segs:
                _, t_ent, t_arr, t_ex, _ = seg
                if t_ent <= t < t_ex:
                    if t >= t_arr:
                        queued += 1
                        cum_wait += (t - t_arr)
                    break
                if t >= t_ex:
                    cum_wait += max(0.0, t_ex - t_arr)

        flooded_len = sum(ln for ft, rt, ln in flood_windows if ft <= t < rt)
        series.append({
            "t": round(t, 1),
            "safe": safe,
            "trapped": trapped,
            "moving": moving,
            "queued": queued,
            "pct_safe": round(100.0 * safe / n_agents, 2),
            "pct_trapped": round(100.0 * trapped / n_agents, 2),
            "pct_flooded": round(100.0 * flooded_len / total_len_m, 1),
            "mean_wait_s": round(cum_wait / max(1, departed), 1),
        })
        t += step_s
    return series


def build_web_demo_payload(
    G: nx.MultiDiGraph,
    hazard: HazardModel,
    exits: Sequence[int],
    agents: Sequence[Any],
    results_by_router: dict[str, tuple[Sequence[AgentResult], dict[int, list[tuple]]]],
    ramp_s: float = 180.0,
    demand: int = 1500,
    seed_index: int = 0,
    flood_speed_m_per_min: float = 60.0,
) -> dict[str, Any]:
    """Package graph geometry, interpolated flood field, and router trajectories into JSON."""
    edge_key_to_idx: dict[tuple[int, int, int], int] = {}
    edges_payload: list[dict[str, Any]] = []
    edge_flood_times: list[float] = []
    edge_reopen_times: list[float] = []
    edge_lengths: list[float] = []

    for idx, (u, v, k, data) in enumerate(G.edges(keys=True, data=True)):
        edge_key_to_idx[(u, v, k)] = idx
        if "geometry" in data and data["geometry"] is not None:
            pts = [[round(float(lat), 5), round(float(lon), 5)] for lon, lat in data["geometry"].coords]
        else:
            pts = [
                [round(float(G.nodes[u]["y"]), 5), round(float(G.nodes[u]["x"]), 5)],
                [round(float(G.nodes[v]["y"]), 5), round(float(G.nodes[v]["x"]), 5)],
            ]

        ft = float(hazard.edge_arrival_time(u, v, k))
        rt = float(hazard.edge_reopen_time(u, v, k))
        length_m = float(data.get("length", 10.0))
        edge_flood_times.append(ft)
        edge_reopen_times.append(rt)
        edge_lengths.append(length_m)
        edges_payload.append({
            "pts": pts,
            "ft": round(ft, 1) if math.isfinite(ft) else -1,
            "rt": round(rt, 1) if math.isfinite(rt) else -1,
            "tier": _highway_tier(data.get("highway", "")),
            "len": round(length_m, 1),
        })

    exits_payload = [
        {
            "id": int(ex),
            "lat": round(float(G.nodes[ex]["y"]), 5),
            "lon": round(float(G.nodes[ex]["x"]), 5),
        }
        for ex in exits
        if ex in G
    ]

    flood_grid = compute_flood_grid(G, hazard, grid_size=160)
    exits_set = {int(e) for e in exits}

    max_end_time = 1800.0
    routers_payload: dict[str, Any] = {}
    temp_router_data: dict[str, tuple[list[dict[str, Any]], list[list[list[Any]]]]] = {}

    for r_name, (agent_results, traj_dict) in results_by_router.items():
        res_map = {int(r.agent_id): r for r in agent_results}
        ag_summaries: list[dict[str, Any]] = []
        ag_trajs: list[list[list[Any]]] = []

        for ag in agents:
            aid = int(ag.id)
            r = res_map[aid]
            raw_segs = traj_dict.get(aid, [])
            compact_segs: list[list[Any]] = []
            tot_wait = 0.0
            for u, v, k, t_ent, t_arr, t_ex, flag in raw_segs:
                e_idx = edge_key_to_idx[(u, v, k)]
                is_trap = 1 if flag == "trapped" else 0
                compact_segs.append([
                    e_idx,
                    round(float(t_ent), 1),
                    round(float(t_arr), 1),
                    round(float(t_ex), 1),
                    is_trap,
                ])
                if not is_trap:
                    tot_wait += max(0.0, float(t_ex) - float(t_arr))

            if r.safe:
                status = "at_exit" if (not compact_segs and int(ag.origin) in exits_set) else "safe"
                end_s = float(r.finish_time_s) if r.finish_time_s is not None else float(ag.depart_time_s)
            elif r.trapped_reason == "no_route" and not compact_segs:
                status = "no_route"
                end_s = float(r.trap_time_s) if (r.trap_time_s is not None and math.isfinite(r.trap_time_s)) else float(ag.depart_time_s)
            else:
                status = "trapped"
                if compact_segs:
                    end_s = float(compact_segs[-1][3])
                elif r.trap_time_s is not None and math.isfinite(r.trap_time_s):
                    end_s = float(r.trap_time_s)
                else:
                    end_s = float(ag.depart_time_s)

            if status in ("safe", "trapped"):
                max_end_time = max(max_end_time, end_s)

            ag_summaries.append({
                "id": aid,
                "depart_s": round(float(ag.depart_time_s), 1),
                "end_s": round(end_s, 1),
                "status": status,
                "lat0": round(float(G.nodes[ag.origin]["y"]), 5),
                "lon0": round(float(G.nodes[ag.origin]["x"]), 5),
                "total_wait_s": round(tot_wait, 1),
            })
            ag_trajs.append(compact_segs)

        temp_router_data[r_name] = (ag_summaries, ag_trajs)

    horizon_s = float(math.ceil(max_end_time / 60.0) * 60.0)
    for r_name, (ag_summaries, ag_trajs) in temp_router_data.items():
        series = _compute_series(
            ag_summaries,
            ag_trajs,
            edge_flood_times,
            edge_reopen_times,
            edge_lengths,
            horizon_s=horizon_s,
            step_s=5.0,
        )
        routers_payload[r_name] = {
            "agents": ag_summaries,
            "trajs": ag_trajs,
            "series": series,
            "final": series[-1] if series else {},
        }

    lats = [float(G.nodes[n]["y"]) for n in G.nodes()]
    lons = [float(G.nodes[n]["x"]) for n in G.nodes()]
    center = [round(0.5 * (min(lats) + max(lats)), 5), round(0.5 * (min(lons) + max(lons)), 5)]

    return {
        "meta": {
            "title": "Kolkata Flood Evacuation — Live Network & Hazard Replay",
            "demand": int(demand),
            "seed_index": int(seed_index),
            "flood_speed_m_per_min": float(flood_speed_m_per_min),
            "ramp_s": float(ramp_s),
            "horizon_s": horizon_s,
            "center": center,
            "bounds": [[round(min(lats), 5), round(min(lons), 5)], [round(max(lats), 5), round(max(lons), 5)]],
            "total_road_km": round(sum(edge_lengths) / 1000.0, 2),
        },
        "edges": edges_payload,
        "exits": exits_payload,
        "flood_grid": flood_grid,
        "routers": routers_payload,
    }


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>__TITLE__</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #10b981;
    --amber: #f59e0b;
    --red: #ef4444;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    user-select: none;
  }
  /* Top control bar */
  .topbar {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 8px 14px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    flex-wrap: wrap;
    z-index: 1000;
  }
  .brand {
    font-weight: 700;
    font-size: 14px;
    letter-spacing: 0.2px;
    color: #fff;
    white-space: nowrap;
  }
  .brand span { color: var(--accent); font-weight: 500; font-size: 12px; margin-left: 6px; }
  .controls { display: flex; align-items: center; gap: 8px; flex: 1; min-width: 280px; }
  button, select {
    background: #0f172a;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 12px;
    cursor: pointer;
    transition: border-color 0.15s, background 0.15s;
  }
  button:hover, select:hover { border-color: var(--accent); }
  button.primary {
    background: #0284c7;
    border-color: #0ea5e9;
    font-weight: 600;
    min-width: 74px;
  }
  button.primary:hover { background: #0369a1; }
  button.active { background: #1d4ed8; border-color: #60a5fa; }
  button.rec-btn {
    background: #0f172a;
    border-color: #f43f5e;
    color: #fda4af;
    font-weight: 600;
  }
  button.rec-btn:hover { background: #881337; color: #fff; }
  button.rec-btn.recording {
    background: #dc2626;
    border-color: #fca5a5;
    color: #fff;
    animation: recPulse 1.1s infinite;
  }
  @keyframes recPulse {
    0%, 100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.55); }
    50% { box-shadow: 0 0 0 6px rgba(239, 68, 68, 0); }
  }
  .time-display {
    font-variant-numeric: tabular-nums;
    font-weight: 700;
    font-size: 15px;
    color: var(--accent);
    min-width: 68px;
    text-align: center;
  }
  .slider-wrap { flex: 1; display: flex; align-items: center; gap: 8px; }
  input[type="range"] {
    width: 100%;
    accent-color: var(--accent);
    cursor: pointer;
  }
  .toggles { display: flex; align-items: center; gap: 8px; font-size: 12px; color: var(--muted); }
  .toggles label { display: flex; align-items: center; gap: 4px; cursor: pointer; white-space: nowrap; }

  /* Main split maps */
  .maps-row {
    flex: 1;
    display: flex;
    position: relative;
    min-height: 0;
  }
  .pane {
    flex: 1;
    position: relative;
    border-right: 1px solid var(--border);
    min-width: 0;
  }
  .pane:last-child { border-right: none; }
  .pane.hidden { display: none; }
  .map-div { width: 100%; height: 100%; background: #eef2f6; }
  .map-div.dark-tiles .leaflet-tile-pane {
    filter: invert(100%) hue-rotate(180deg) brightness(92%) contrast(90%);
  }
  .overlay-canvas {
    position: absolute;
    top: 0; left: 0;
    width: 100%; height: 100%;
    pointer-events: none;
    z-index: 450;
  }
  /* Floating HUD card */
  .hud-card {
    position: absolute;
    top: 10px;
    right: 10px;
    z-index: 600;
    background: rgba(15, 23, 42, 0.90);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 10px;
    padding: 10px 12px;
    width: 245px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.35);
    font-size: 12px;
  }
  .hud-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
    padding-bottom: 6px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.2);
  }
  .hud-header select {
    font-weight: 700;
    font-size: 13px;
    background: #1e293b;
    padding: 3px 6px;
    width: 100%;
  }
  .hud-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px 10px;
  }
  .metric-label { color: var(--muted); font-size: 10px; text-transform: uppercase; letter-spacing: 0.4px; }
  .metric-val { font-size: 15px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .c-green { color: #34d399; }
  .c-red { color: #f87171; }
  .c-amber { color: #fbbf24; }
  .c-blue { color: #38bdf8; }

  /* Legend pill */
  .legend {
    position: absolute;
    bottom: 12px;
    left: 12px;
    z-index: 600;
    background: rgba(15, 23, 42, 0.88);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 8px;
    padding: 7px 11px;
    font-size: 11px;
    display: flex;
    gap: 12px;
    align-items: center;
    flex-wrap: wrap;
  }
  .leg-item { display: flex; align-items: center; gap: 5px; }
  .swatch { width: 11px; height: 11px; border-radius: 3px; display: inline-block; }

  /* Bottom live chart strip */
  .chart-bar {
    height: 116px;
    background: var(--panel);
    border-top: 1px solid var(--border);
    padding: 6px 14px;
    display: flex;
    align-items: center;
    gap: 14px;
  }
  .chart-meta {
    width: 220px;
    font-size: 11px;
    color: var(--muted);
    line-height: 1.45;
  }
  .chart-meta strong { color: #fff; font-size: 12px; }
  .chart-canvas-wrap { flex: 1; height: 100%; position: relative; }
  #timelineChart { width: 100%; height: 100%; cursor: pointer; display: block; }
</style>
</head>
<body>

<div class="topbar">
  <div class="brand">Kolkata Flood Evacuation <span>__SUBTITLE__</span></div>
  <div class="controls">
    <button id="btnPlay" class="primary">Pause</button>
    <button id="btnRestart" title="Restart (R)">Reset</button>
    <div class="time-display" id="timeLabel">00:00</div>
    <div class="slider-wrap">
      <input type="range" id="timeSlider" min="0" max="1000" step="0.5" value="0" />
    </div>
    <select id="speedSel" title="Playback speed">
      <option value="5">5x</option>
      <option value="15">15x</option>
      <option value="30" selected>30x</option>
      <option value="60">60x</option>
      <option value="120">120x</option>
    </select>
  </div>
  <div class="toggles">
    <select id="basemapSel" title="Map style">
      <option value="esri_gray" selected>Street Map (Light)</option>
      <option value="osm">OpenStreetMap</option>
      <option value="dark">Dark Map</option>
      <option value="vector">Clean Vector Only</option>
    </select>
    <select id="shapeSel" title="Vehicle symbol">
      <option value="arrow" selected>Arrows</option>
      <option value="dot">Dots</option>
    </select>
    <button id="btnSplit" class="active" title="Toggle side-by-side vs single map">Split View</button>
    <button id="btnRecord" class="rec-btn" title="Record playback and download video (.mp4/.webm)">Record Video</button>
    <label><input type="checkbox" id="chkFlood" checked /> Flood Zone</label>
    <label><input type="checkbox" id="chkQueue" checked /> Queue Heat</label>
    <label><input type="checkbox" id="chkExits" checked /> Exits</label>
  </div>
</div>

<div class="maps-row">
  <div class="pane" id="paneLeft">
    <div class="map-div" id="mapLeft"></div>
    <canvas class="overlay-canvas" id="canvasLeft"></canvas>
    <div class="hud-card">
      <div class="hud-header"><select id="routerLeft"></select></div>
      <div class="hud-grid" id="hudLeft"></div>
    </div>
    <div class="legend">
      <div class="leg-item"><span class="swatch" style="background:#10b981"></span> Moving</div>
      <div class="leg-item"><span class="swatch" style="background:#f59e0b"></span> Slow / Ramp</div>
      <div class="leg-item"><span class="swatch" style="background:#ef4444"></span> Queued / Jam</div>
      <div class="leg-item"><span class="swatch" style="background:rgba(245,158,11,0.65)"></span> Warning (3m)</div>
      <div class="leg-item"><span class="swatch" style="background:rgba(220,38,38,0.68)"></span> Flooded</div>
      <div class="leg-item"><span class="swatch" style="background:#059669;border-radius:50%"></span> EXIT</div>
    </div>
  </div>
  <div class="pane" id="paneRight">
    <div class="map-div" id="mapRight"></div>
    <canvas class="overlay-canvas" id="canvasRight"></canvas>
    <div class="hud-card">
      <div class="hud-header"><select id="routerRight"></select></div>
      <div class="hud-grid" id="hudRight"></div>
    </div>
  </div>
</div>

<div class="chart-bar">
  <div class="chart-meta">
    <strong>Live Evacuation Progress</strong><br />
    <span style="color:#38bdf8">&#9644;</span> Left &nbsp;
    <span style="color:#34d399">&#9644;</span> Right (% Safe solid, % Trapped dashed)<br />
    Click anywhere on chart to scrub time. Press <b>Space</b> to Play/Pause.
  </div>
  <div class="chart-canvas-wrap">
    <canvas id="timelineChart"></canvas>
  </div>
</div>

<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
const DATA = __PAYLOAD_JSON__;
const DEFAULT_LEFT = __DEFAULT_LEFT__;
const DEFAULT_RIGHT = __DEFAULT_RIGHT__;

(function () {
  const meta = DATA.meta;
  const edges = DATA.edges;
  const exits = DATA.exits;
  const fGrid = DATA.flood_grid;
  const routers = DATA.routers;
  const routerNames = Object.keys(routers);

  // Precompute cumulative fractional lengths along each curved street edge
  const edgeCumFrac = new Array(edges.length);
  for (let i = 0; i < edges.length; i++) {
    const pts = edges[i].pts;
    if (pts.length <= 2) {
      edgeCumFrac[i] = [0, 1];
      continue;
    }
    const lens = new Array(pts.length);
    lens[0] = 0;
    let tot = 0;
    for (let j = 1; j < pts.length; j++) {
      const dlat = pts[j][0] - pts[j - 1][0];
      const dlon = (pts[j][1] - pts[j - 1][1]) * 0.92;
      tot += Math.hypot(dlat, dlon);
      lens[j] = tot;
    }
    if (tot <= 1e-9) {
      edgeCumFrac[i] = pts.map((_, idx) => idx / (pts.length - 1));
    } else {
      edgeCumFrac[i] = lens.map(v => v / tot);
    }
  }

  function evalEdgeLatLon(eIdx, frac) {
    const pts = edges[eIdx].pts;
    if (pts.length === 2) {
      const p0 = pts[0], p1 = pts[1];
      return [
        p0[0] + (p1[0] - p0[0]) * frac,
        p0[1] + (p1[1] - p0[1]) * frac,
        p1[0] - p0[0],
        p1[1] - p0[1],
      ];
    }
    const cf = edgeCumFrac[eIdx];
    for (let j = 1; j < cf.length; j++) {
      if (frac <= cf[j] || j === cf.length - 1) {
        const span = Math.max(1e-9, cf[j] - cf[j - 1]);
        const local = Math.max(0, Math.min(1, (frac - cf[j - 1]) / span));
        const p0 = pts[j - 1], p1 = pts[j];
        return [
          p0[0] + (p1[0] - p0[0]) * local,
          p0[1] + (p1[1] - p0[1]) * local,
          p1[0] - p0[0],
          p1[1] - p0[1],
        ];
      }
    }
    return [pts[0][0], pts[0][1], 0, 0];
  }

  // Fallback offline pan-zoom controller when Leaflet CDN is unavailable
  function createMapController(divId, initCenter, initBounds) {
    const el = document.getElementById(divId);
    if (typeof L !== "undefined") {
      const map = L.map(divId, {
        center: initCenter,
        zoom: 14,
        zoomControl: true,
        attributionControl: false,
        preferCanvas: true,
      });
      map.fitBounds(initBounds, { padding: [18, 18] });

      const tileLayers = {
        esri_gray: L.layerGroup([
          L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}", { maxZoom: 19, crossOrigin: "anonymous" }),
          L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}", { maxZoom: 19, crossOrigin: "anonymous" }),
        ]),
        osm: L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 19, crossOrigin: "anonymous" }),
        dark: L.layerGroup([
          L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}", { maxZoom: 19, crossOrigin: "anonymous" }),
          L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}", { maxZoom: 19, crossOrigin: "anonymous" }),
        ]),
      };
      let activeLayer = tileLayers.esri_gray.addTo(map);
      return {
        isLeaflet: true,
        map,
        setBasemap(name) {
          if (activeLayer) { map.removeLayer(activeLayer); activeLayer = null; }
          el.classList.toggle("dark-tiles", name === "dark");
          if (name === "dark") el.style.background = "#0f172a";
          else if (name === "vector") el.style.background = "#f8fafc";
          else el.style.background = "#eef2f6";
          if (tileLayers[name]) activeLayer = tileLayers[name].addTo(map);
        },
        project(lat, lon) {
          const pt = map.latLngToContainerPoint([lat, lon]);
          return [pt.x, pt.y];
        },
        getZoom() { return map.getZoom(); },
        getCenter() { return map.getCenter(); },
        setView(c, z) { map.setView(c, z, { animate: false }); },
        onViewChange(cb) { map.on("move zoom viewreset resize", cb); },
        invalidate() { map.invalidateSize(false); },
      };
    }

    // Pure offline fallback projection
    let zoom = 14.0;
    let centerLat = initCenter[0];
    let centerLon = initCenter[1];
    const cosLat = Math.cos(centerLat * Math.PI / 180.0);
    const callbacks = [];
    const notify = () => callbacks.forEach(fn => fn());

    let dragging = false, lastX = 0, lastY = 0;
    el.addEventListener("mousedown", e => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
    window.addEventListener("mouseup", () => { dragging = false; });
    window.addEventListener("mousemove", e => {
      if (!dragging) return;
      const scale = 256 * Math.pow(2, zoom) / 360.0;
      const dx = e.clientX - lastX, dy = e.clientY - lastY;
      lastX = e.clientX; lastY = e.clientY;
      centerLon -= dx / (scale * cosLat);
      centerLat += dy / scale;
      notify();
    });
    el.addEventListener("wheel", e => {
      e.preventDefault();
      zoom = Math.max(11, Math.min(18, zoom + (e.deltaY < 0 ? 0.35 : -0.35)));
      notify();
    }, { passive: false });

    return {
      isLeaflet: false,
      setBasemap(name) { el.style.background = name === "dark" ? "#0f172a" : "#f8fafc"; },
      project(lat, lon) {
        const w = el.clientWidth || 600, h = el.clientHeight || 600;
        const scale = (256 * Math.pow(2, zoom)) / 360.0;
        const x = w * 0.5 + (lon - centerLon) * cosLat * scale;
        const y = h * 0.5 - (lat - centerLat) * scale;
        return [x, y];
      },
      getZoom() { return zoom; },
      getCenter() { return { lat: centerLat, lng: centerLon }; },
      setView(c, z) { centerLat = c.lat; centerLon = c.lng; zoom = z; notify(); },
      onViewChange(cb) { callbacks.push(cb); window.addEventListener("resize", cb); },
      invalidate() { notify(); },
    };
  }

  const ctrlLeft = createMapController("mapLeft", meta.center, meta.bounds);
  const ctrlRight = createMapController("mapRight", meta.center, meta.bounds);

  // Sync pan/zoom across both maps
  let isSyncing = false;
  ctrlLeft.onViewChange(() => {
    if (isSyncing) return;
    isSyncing = true;
    ctrlRight.setView(ctrlLeft.getCenter(), ctrlLeft.getZoom());
    isSyncing = false;
  });
  ctrlRight.onViewChange(() => {
    if (isSyncing) return;
    isSyncing = true;
    ctrlLeft.setView(ctrlRight.getCenter(), ctrlRight.getZoom());
    isSyncing = false;
  });

  // Offscreen flood texture canvas (160x160 ImageData updated at 60fps in < 0.3ms)
  const gSize = fGrid.size;
  const gVals = fGrid.values_ds;
  const gReopen = fGrid.reopen_ds || [];
  const floodCanvas = document.createElement("canvas");
  floodCanvas.width = gSize;
  floodCanvas.height = gSize;
  const floodCtx = floodCanvas.getContext("2d");
  const floodImg = floodCtx.createImageData(gSize, gSize);
  let lastFloodT = -999;

  function updateFloodTexture(tSim) {
    if (Math.abs(tSim - lastFloodT) < 0.25) return;
    lastFloodT = tSim;
    const tDs = tSim * 10.0;
    const rampDs = meta.ramp_s * 10.0;
    const recRampDs = 0.5 * rampDs;
    const data = floodImg.data;
    for (let i = 0; i < gVals.length; i++) {
      const val = gVals[i];
      const rval = i < gReopen.length ? gReopen[i] : -1;
      const o = i * 4;
      if (val < 0 || tDs < val - rampDs) {
        data[o + 3] = 0;
        continue;
      }
      if (tDs < val) {
        // Onset warning ramp: smooth amber wash
        const p = (tDs - (val - rampDs)) / Math.max(1, rampDs);
        data[o] = 245;
        data[o + 1] = 158;
        data[o + 2] = 11;
        data[o + 3] = Math.round(125 * p);
      } else if (rval < 0 || tDs < rval) {
        const sinceS = (tDs - val) * 0.1;
        const untilS = rval >= 0 ? (rval - tDs) * 0.1 : 9999.0;
        if (sinceS < 45.0) {
          // Active advancing flood front glow
          data[o] = 239;
          data[o + 1] = 68;
          data[o + 2] = 68;
          data[o + 3] = 165;
        } else if (untilS < 45.0) {
          // Thinning edge as flood recedes
          data[o] = 220;
          data[o + 1] = 60;
          data[o + 2] = 50;
          data[o + 3] = 110;
        } else {
          // Deep flooded zone
          data[o] = 200;
          data[o + 1] = 30;
          data[o + 2] = 30;
          data[o + 3] = 135;
        }
      } else if (tDs < rval + recRampDs) {
        // Draining / receding recovery ramp
        const p = 1.0 - (tDs - rval) / Math.max(1, recRampDs);
        data[o] = 245;
        data[o + 1] = 158;
        data[o + 2] = 11;
        data[o + 3] = Math.round(95 * Math.max(0, p));
      } else {
        data[o + 3] = 0;
      }
    }
    floodCtx.putImageData(floodImg, 0, 0);
  }

  // Per-pane renderer with viewport coordinate cache
  function createPaneRenderer(ctrl, canvasId) {
    const canvas = document.getElementById(canvasId);
    const ctx = canvas.getContext("2d");
    let projectedEdges = null;
    let projectedExits = null;
    let cachedW = 0, cachedH = 0;
    let needsReproject = true;
    const queueCounts = new Uint16Array(edges.length);

    ctrl.onViewChange(() => { needsReproject = true; });

    function ensureProjection() {
      const rect = canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const w = Math.max(1, Math.round(rect.width));
      const h = Math.max(1, Math.round(rect.height));
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
        needsReproject = true;
      }
      cachedW = w;
      cachedH = h;
      if (!needsReproject && projectedEdges) return;

      projectedEdges = new Array(edges.length);
      for (let i = 0; i < edges.length; i++) {
        const pts = edges[i].pts;
        const arr = new Float32Array(pts.length * 2);
        for (let j = 0; j < pts.length; j++) {
          const p = ctrl.project(pts[j][0], pts[j][1]);
          arr[j * 2] = p[0];
          arr[j * 2 + 1] = p[1];
        }
        projectedEdges[i] = arr;
      }
      projectedExits = exits.map(ex => ({
        pt: ctrl.project(ex.lat, ex.lon),
      }));
      needsReproject = false;
    }

    function strokeEdge(arr) {
      ctx.moveTo(arr[0], arr[1]);
      for (let j = 2; j < arr.length; j += 2) {
        ctx.lineTo(arr[j], arr[j + 1]);
      }
    }

    return function render(routerName, tSim, opts) {
      ensureProjection();
      const dpr = window.devicePixelRatio || 1;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cachedW, cachedH);

      const zoom = ctrl.getZoom();
      const darkMode = opts.basemap === "dark";
      const vectorOnly = opts.basemap === "vector" || !ctrl.isLeaflet;

      // 1. Flood zone smoothed canvas overlay
      if (opts.showFlood) {
        updateFloodTexture(tSim);
        const tl = ctrl.project(fGrid.lat_max, fGrid.lon_min);
        const br = ctrl.project(fGrid.lat_min, fGrid.lon_max);
        ctx.save();
        ctx.imageSmoothingEnabled = true;
        ctx.filter = "blur(5px)";
        ctx.drawImage(floodCanvas, tl[0], tl[1], br[0] - tl[0], br[1] - tl[1]);
        ctx.filter = "none";
        ctx.restore();
      }

      // 2. Base street network (drawn clearly in vector mode or subtle overlay on tiles)
      const baseAlpha = vectorOnly ? 0.95 : (darkMode ? 0.40 : 0.45);
      const roadColor = darkMode ? `rgba(148,163,184,${baseAlpha})` : `rgba(100,116,139,${baseAlpha})`;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.strokeStyle = roadColor;
      ctx.lineWidth = Math.max(1.0, (zoom - 12.2) * 0.85);
      ctx.beginPath();
      for (let i = 0; i < edges.length; i++) {
        if (edges[i].tier === 0) strokeEdge(projectedEdges[i]);
      }
      ctx.stroke();

      ctx.lineWidth = Math.max(1.8, (zoom - 12.0) * 1.35);
      ctx.beginPath();
      for (let i = 0; i < edges.length; i++) {
        if (edges[i].tier >= 1) strokeEdge(projectedEdges[i]);
      }
      ctx.stroke();

      // 3. Flooded closed & ramp/recovery edges
      if (opts.showFlood) {
        const rampS = meta.ramp_s;
        const recRampS = 0.5 * rampS;
        ctx.strokeStyle = "rgba(245, 158, 11, 0.78)";
        ctx.lineWidth = Math.max(2.0, (zoom - 12.0) * 1.4);
        ctx.beginPath();
        for (let i = 0; i < edges.length; i++) {
          const ft = edges[i].ft;
          const rt = edges[i].rt;
          const inOnset = (ft >= 0 && tSim >= ft - rampS && tSim < ft);
          const inDrain = (rt >= 0 && tSim >= rt && tSim < rt + recRampS);
          if (inOnset || inDrain) strokeEdge(projectedEdges[i]);
        }
        ctx.stroke();

        ctx.strokeStyle = "rgba(185, 28, 28, 0.85)";
        ctx.lineWidth = Math.max(2.2, (zoom - 12.0) * 1.5);
        ctx.beginPath();
        for (let i = 0; i < edges.length; i++) {
          const ft = edges[i].ft;
          const rt = edges[i].rt;
          if (ft >= 0 && tSim >= ft && (rt < 0 || tSim < rt)) strokeEdge(projectedEdges[i]);
        }
        ctx.stroke();
      }

      // 4. Scan vehicles & compute active positions + edge queue counts
      queueCounts.fill(0);
      const rData = routers[routerName];
      const ags = rData.agents;
      const trajs = rData.trajs;

      const drawVehicles = [];
      const drawTrapped = [];
      let nMoving = 0, nQueued = 0, nSafe = 0, nTrapped = 0, cumWait = 0, nDep = 0;

      for (let i = 0; i < ags.length; i++) {
        const ag = ags[i];
        if (tSim < ag.depart_s) continue;
        nDep++;

        if (ag.status === "at_exit") { nSafe++; continue; }
        if (ag.status === "no_route") {
          nTrapped++;
          if (tSim - ag.end_s < 25.0) drawTrapped.push([ag.lat0, ag.lon0, (tSim - ag.end_s) / 25.0]);
          continue;
        }

        const segs = trajs[i];
        if (tSim >= ag.end_s) {
          if (ag.status === "safe") nSafe++;
          else {
            nTrapped++;
            if (tSim - ag.end_s < 25.0 && segs.length > 0) {
              const last = segs[segs.length - 1];
              const pos = evalEdgeLatLon(last[0], 0.5);
              drawTrapped.push([pos[0], pos[1], (tSim - ag.end_s) / 25.0]);
            }
          }
          cumWait += ag.total_wait_s;
          continue;
        }

        nMoving++;
        // Find active segment
        for (let s = 0; s < segs.length; s++) {
          const seg = segs[s];
          const eIdx = seg[0], tEnt = seg[1], tArr = seg[2], tEx = seg[3];
          if (tSim >= tEx) {
            cumWait += Math.max(0.0, tEx - tArr);
            continue;
          }
          if (tSim >= tEnt) {
            let frac, state;
            if (tSim < tArr) {
              const dur = Math.max(0.05, tArr - tEnt);
              frac = 0.88 * ((tSim - tEnt) / dur);
              const ft = edges[eIdx].ft;
              const rt = edges[eIdx].rt;
              const inRamp = (ft >= 0 && tSim >= ft - meta.ramp_s && tSim < ft) || (rt >= 0 && tSim >= rt && tSim < rt + 0.5 * meta.ramp_s);
              state = inRamp ? 1 : 0; // 1=amber ramp, 0=green
            } else {
              const qSlot = queueCounts[eIdx]++;
              frac = Math.min(0.98, 0.88 + (qSlot % 6) * 0.018);
              state = 2; // red queued
              nQueued++;
              cumWait += (tSim - tArr);
            }
            const ev = evalEdgeLatLon(eIdx, frac);
            drawVehicles.push(ev[0], ev[1], ev[2], ev[3], state);
            break;
          }
        }
      }

      // 5. Road congestion glow halo
      if (opts.showQueue) {
        for (let i = 0; i < edges.length; i++) {
          const qc = queueCounts[i];
          if (qc <= 0) continue;
          const intensity = Math.min(1.0, qc / 12.0);
          ctx.strokeStyle = qc >= 5
            ? `rgba(239, 68, 68, ${0.40 + 0.45 * intensity})`
            : `rgba(245, 158, 11, ${0.35 + 0.40 * intensity})`;
          ctx.lineWidth = Math.max(4.0, (zoom - 12.0) * 2.2) + intensity * 4.5;
          ctx.beginPath();
          strokeEdge(projectedEdges[i]);
          ctx.stroke();
        }
      }

      // 6. Exits
      if (opts.showExits) {
        ctx.font = "bold 11px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        for (let i = 0; i < projectedExits.length; i++) {
          const [ex, ey] = projectedExits[i].pt;
          ctx.beginPath();
          ctx.arc(ex, ey, 8, 0, Math.PI * 2);
          ctx.fillStyle = "#059669";
          ctx.fill();
          ctx.lineWidth = 2;
          ctx.strokeStyle = "#ffffff";
          ctx.stroke();

          ctx.fillStyle = "rgba(5, 150, 105, 0.92)";
          ctx.fillRect(ex - 16, ey - 22, 32, 13);
          ctx.fillStyle = "#ffffff";
          ctx.fillText("EXIT", ex, ey - 15);
        }
      }

      // 7. Vehicles (directional arrows or crisp dots)
      const arrowSize = Math.max(4.2, Math.min(9.5, 4.5 + (zoom - 13.0) * 1.2));
      const colors = ["#10b981", "#f59e0b", "#ef4444"];
      const strokeCol = darkMode ? "#0f172a" : "#ffffff";

      for (let i = 0; i < drawVehicles.length; i += 5) {
        const lat = drawVehicles[i], lon = drawVehicles[i + 1];
        const dlat = drawVehicles[i + 2], dlon = drawVehicles[i + 3];
        const st = drawVehicles[i + 4];
        const [px, py] = ctrl.project(lat, lon);

        ctx.fillStyle = colors[st];
        if (opts.shape === "dot") {
          ctx.beginPath();
          ctx.arc(px, py, arrowSize * 0.55, 0, Math.PI * 2);
          ctx.fill();
          ctx.lineWidth = 1;
          ctx.strokeStyle = strokeCol;
          ctx.stroke();
        } else {
          // Crisp chevron/arrow heading along road
          const ang = Math.atan2(-dlat, dlon * 0.92);
          const cosA = Math.cos(ang), sinA = Math.sin(ang);
          const L = arrowSize * 1.15;
          const W = arrowSize * 0.72;
          const x1 = px + cosA * L, y1 = py + sinA * L;
          const x2 = px - cosA * L * 0.65 - sinA * W, y2 = py - sinA * L * 0.65 + cosA * W;
          const x3 = px - cosA * L * 0.25, y3 = py - sinA * L * 0.25;
          const x4 = px - cosA * L * 0.65 + sinA * W, y4 = py - sinA * L * 0.65 - cosA * W;

          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.lineTo(x3, y3);
          ctx.lineTo(x4, y4);
          ctx.closePath();
          ctx.fill();
          ctx.lineWidth = 0.85;
          ctx.strokeStyle = strokeCol;
          ctx.stroke();
        }
      }

      // 8. Temporary trapped X markers
      for (let i = 0; i < drawTrapped.length; i++) {
        const [lat, lon, fade] = drawTrapped[i];
        const [px, py] = ctrl.project(lat, lon);
        const alpha = Math.max(0.1, 1.0 - fade);
        const r = 5.5;
        ctx.strokeStyle = `rgba(220, 38, 38, ${alpha})`;
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.moveTo(px - r, py - r); ctx.lineTo(px + r, py + r);
        ctx.moveTo(px + r, py - r); ctx.lineTo(px - r, py + r);
        ctx.stroke();
      }

      // Compute % flooded road length at tSim
      let floodedLen = 0;
      for (let i = 0; i < edges.length; i++) {
        const ft = edges[i].ft;
        const rt = edges[i].rt;
        if (ft >= 0 && tSim >= ft && (rt < 0 || tSim < rt)) floodedLen += edges[i].len;
      }
      return {
        moving: nMoving,
        queued: nQueued,
        safe: nSafe,
        trapped: nTrapped,
        pctSafe: (100.0 * nSafe / ags.length).toFixed(1),
        pctTrapped: (100.0 * nTrapped / ags.length).toFixed(1),
        meanWait: (cumWait / Math.max(1, nDep)).toFixed(1),
        pctFlooded: (100.0 * floodedLen / (meta.total_road_km * 1000.0)).toFixed(1),
      };
    };
  }

  const renderLeft = createPaneRenderer(ctrlLeft, "canvasLeft");
  const renderRight = createPaneRenderer(ctrlRight, "canvasRight");

  // Populate router dropdowns
  const selLeft = document.getElementById("routerLeft");
  const selRight = document.getElementById("routerRight");
  routerNames.forEach(name => {
    selLeft.add(new Option(name, name, false, name === DEFAULT_LEFT));
    selRight.add(new Option(name, name, false, name === DEFAULT_RIGHT));
  });

  // UI elements
  const slider = document.getElementById("timeSlider");
  slider.max = String(meta.horizon_s);
  const timeLabel = document.getElementById("timeLabel");
  const btnPlay = document.getElementById("btnPlay");
  const btnRestart = document.getElementById("btnRestart");
  const btnSplit = document.getElementById("btnSplit");
  const btnRecord = document.getElementById("btnRecord");
  const paneLeft = document.getElementById("paneLeft");
  const speedSel = document.getElementById("speedSel");
  const basemapSel = document.getElementById("basemapSel");
  const shapeSel = document.getElementById("shapeSel");
  const chkFlood = document.getElementById("chkFlood");
  const chkQueue = document.getElementById("chkQueue");
  const chkExits = document.getElementById("chkExits");
  const hudLeftEl = document.getElementById("hudLeft");
  const hudRightEl = document.getElementById("hudRight");
  const paneRight = document.getElementById("paneRight");

  let tSim = 0.0;
  let playing = true;
  let splitMode = true;
  let lastFrameMs = performance.now();

  function fmtTime(s) {
    const tot = Math.max(0, Math.round(s));
    const m = Math.floor(tot / 60), sec = tot % 60;
    return `${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}`;
  }

  function updateHud(el, st) {
    el.innerHTML = `
      <div><div class="metric-label">Safe</div><div class="metric-val c-green">${st.pctSafe}% <small>(${st.safe})</small></div></div>
      <div><div class="metric-label">Trapped</div><div class="metric-val c-red">${st.pctTrapped}% <small>(${st.trapped})</small></div></div>
      <div><div class="metric-label">Moving / Jam</div><div class="metric-val c-blue">${st.moving} <small class="c-amber">(${st.queued})</small></div></div>
      <div><div class="metric-label">Mean Queue</div><div class="metric-val">${st.meanWait}s</div></div>
      <div><div class="metric-label">Road Flooded</div><div class="metric-val c-amber">${st.pctFlooded}%</div></div>
      <div><div class="metric-label">Evacuees</div><div class="metric-val">${meta.demand}</div></div>
    `;
  }

  // Timeline chart renderer
  const chartCanvas = document.getElementById("timelineChart");
  const chartCtx = chartCanvas.getContext("2d");

  function drawChart(rL, rR, currentT) {
    const rect = chartCanvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(100, Math.round(rect.width));
    const h = Math.max(50, Math.round(rect.height));
    if (chartCanvas.width !== Math.round(w * dpr) || chartCanvas.height !== Math.round(h * dpr)) {
      chartCanvas.width = Math.round(w * dpr);
      chartCanvas.height = Math.round(h * dpr);
    }
    chartCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    chartCtx.clearRect(0, 0, w, h);

    const padL = 36, padR = 14, padT = 8, padB = 18;
    const cw = w - padL - padR, ch = h - padT - padB;
    const horizon = meta.horizon_s;

    // Grid lines
    chartCtx.strokeStyle = "rgba(148,163,184,0.18)";
    chartCtx.lineWidth = 1;
    chartCtx.fillStyle = "#94a3b8";
    chartCtx.font = "10px sans-serif";
    chartCtx.textAlign = "right";
    chartCtx.textBaseline = "middle";
    for (let pct = 0; pct <= 100; pct += 50) {
      const y = padT + ch * (1 - pct / 100);
      chartCtx.beginPath();
      chartCtx.moveTo(padL, y);
      chartCtx.lineTo(padL + cw, y);
      chartCtx.stroke();
      chartCtx.fillText(pct + "%", padL - 5, y);
    }

    function plotSeries(series, key, color, dashed) {
      chartCtx.save();
      chartCtx.strokeStyle = color;
      chartCtx.lineWidth = 2;
      if (dashed) chartCtx.setLineDash([5, 4]);
      chartCtx.beginPath();
      for (let i = 0; i < series.length; i++) {
        const x = padL + (series[i].t / horizon) * cw;
        const y = padT + ch * (1 - series[i][key] / 100);
        if (i === 0) chartCtx.moveTo(x, y);
        else chartCtx.lineTo(x, y);
      }
      chartCtx.stroke();
      chartCtx.restore();
    }

    plotSeries(routers[rL].series, "pct_safe", "#38bdf8", false);
    plotSeries(routers[rL].series, "pct_trapped", "#38bdf8", true);
    if (splitMode) {
      plotSeries(routers[rR].series, "pct_safe", "#34d399", false);
      plotSeries(routers[rR].series, "pct_trapped", "#34d399", true);
    }

    // Playhead
    const px = padL + Math.max(0, Math.min(1, currentT / horizon)) * cw;
    chartCtx.strokeStyle = "#f8fafc";
    chartCtx.lineWidth = 1.5;
    chartCtx.beginPath();
    chartCtx.moveTo(px, padT);
    chartCtx.lineTo(px, padT + ch);
    chartCtx.stroke();

    // Time ticks
    chartCtx.fillStyle = "#94a3b8";
    chartCtx.textAlign = "center";
    chartCtx.textBaseline = "top";
    for (let m = 0; m <= horizon / 60; m += 10) {
      const x = padL + ((m * 60) / horizon) * cw;
      chartCtx.fillText(m + "m", x, padT + ch + 4);
    }
  }

  chartCanvas.addEventListener("click", e => {
    const rect = chartCanvas.getBoundingClientRect();
    const padL = 36, padR = 14;
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left - padL) / (rect.width - padL - padR)));
    tSim = frac * meta.horizon_s;
    slider.value = String(tSim);
  });

  // Event listeners
  btnPlay.addEventListener("click", () => {
    playing = !playing;
    btnPlay.textContent = playing ? "Pause" : "Play";
  });
  btnRestart.addEventListener("click", () => {
    tSim = 0;
    playing = true;
    btnPlay.textContent = "Pause";
  });
  slider.addEventListener("input", () => {
    tSim = parseFloat(slider.value);
  });
  basemapSel.addEventListener("change", () => {
    ctrlLeft.setBasemap(basemapSel.value);
    ctrlRight.setBasemap(basemapSel.value);
  });
  btnSplit.addEventListener("click", () => {
    splitMode = !splitMode;
    btnSplit.classList.toggle("active", splitMode);
    paneRight.classList.toggle("hidden", !splitMode);
    ctrlLeft.invalidate();
    ctrlRight.invalidate();
  });
  function pickVideoMime() {
    if (typeof MediaRecorder === "undefined") return null;
    const candidates = [
      "video/mp4;codecs=avc1.42E01E",
      "video/mp4;codecs=h264",
      "video/mp4",
      "video/webm;codecs=vp9",
      "video/webm;codecs=vp8",
      "video/webm",
    ];
    for (const m of candidates) {
      if (MediaRecorder.isTypeSupported(m)) return m;
    }
    return "";
  }

  let recState = null;

  function drawHudOnCanvas(ctx, x, y, routerName, st) {
    const w = 236, h = 138;
    ctx.save();
    ctx.fillStyle = "rgba(15, 23, 42, 0.90)";
    ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(x, y, w, h, 8);
    else ctx.rect(x, y, w, h);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#f8fafc";
    ctx.font = "bold 13px Inter, Segoe UI, sans-serif";
    ctx.fillText(routerName, x + 12, y + 21);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
    ctx.beginPath();
    ctx.moveTo(x + 10, y + 30);
    ctx.lineTo(x + w - 10, y + 30);
    ctx.stroke();

    const rows = [
      ["SAFE", `${st.pctSafe}% (${st.safe})`, "#34d399", "TRAPPED", `${st.pctTrapped}% (${st.trapped})`, "#f87171"],
      ["MOVING / JAM", `${st.moving} (${st.queued})`, "#38bdf8", "MEAN QUEUE", `${st.meanWait}s`, "#e2e8f0"],
      ["ROAD FLOODED", `${st.pctFlooded}%`, "#fbbf24", "EVACUEES", `${meta.demand}`, "#e2e8f0"],
    ];
    let ry = y + 46;
    for (const [l1, v1, c1, l2, v2, c2] of rows) {
      ctx.font = "10px Inter, Segoe UI, sans-serif";
      ctx.fillStyle = "#94a3b8";
      ctx.fillText(l1, x + 12, ry);
      ctx.fillText(l2, x + 124, ry);
      ctx.font = "bold 13px Inter, Segoe UI, sans-serif";
      ctx.fillStyle = c1;
      ctx.fillText(v1, x + 12, ry + 15);
      ctx.fillStyle = c2;
      ctx.fillText(v2, x + 124, ry + 15);
      ry += 32;
    }
    ctx.restore();
  }

  function drawPaneComposite(ctx, paneEl, overlayId, mapId, routerName, st, dx, dy, dw, dh, basemap) {
    const rect = paneEl.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const sx = dw / rect.width;
    const sy = dh / rect.height;

    ctx.save();
    ctx.beginPath();
    ctx.rect(dx, dy, dw, dh);
    ctx.clip();
    ctx.fillStyle = basemap === "dark" ? "#0f172a" : (basemap === "vector" ? "#f8fafc" : "#eef2f6");
    ctx.fillRect(dx, dy, dw, dh);

    if (basemap !== "vector") {
      const mapEl = document.getElementById(mapId);
      const imgs = mapEl ? mapEl.querySelectorAll(".leaflet-tile") : [];
      if (basemap === "dark") {
        ctx.filter = "invert(100%) hue-rotate(180deg) brightness(92%) contrast(90%)";
      }
      for (const img of imgs) {
        if (!img.complete || img.naturalWidth === 0) continue;
        const ir = img.getBoundingClientRect();
        if (ir.width <= 0 || ir.height <= 0) continue;
        try {
          ctx.drawImage(
            img,
            dx + (ir.left - rect.left) * sx,
            dy + (ir.top - rect.top) * sy,
            ir.width * sx,
            ir.height * sy
          );
        } catch (_) {}
      }
      ctx.filter = "none";
    }

    const ov = document.getElementById(overlayId);
    if (ov && ov.width > 0 && ov.height > 0) {
      try {
        ctx.drawImage(ov, dx, dy, dw, dh);
      } catch (_) {}
    }

    if (st) {
      drawHudOnCanvas(ctx, dx + dw - 246, dy + 10, routerName, st);
    }
    ctx.restore();
  }

  function renderRecordingFrame(stL, stR, basemap) {
    if (!recState) return;
    const { canvas, ctx, width, height, startedMs } = recState;
    const topH = 42, chartH = 96, mapH = Math.max(200, height - topH - chartH);

    // Header bar
    ctx.fillStyle = "#1e293b";
    ctx.fillRect(0, 0, width, topH);
    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 14px Inter, Segoe UI, sans-serif";
    ctx.fillText(`Kolkata Flood Evacuation  (${meta.demand} evacuees | Seed ${meta.seed_index} | Flood ${meta.flood_speed_m_per_min.toFixed(0)} m/min)`, 14, 26);
    ctx.fillStyle = "#38bdf8";
    ctx.font = "bold 15px Inter, Segoe UI, sans-serif";
    ctx.fillText(`Sim Time: ${fmtTime(tSim)}   (${speedSel.value}x)`, width - 210, 26);

    // Map panes
    if (splitMode) {
      const halfW = Math.floor(width / 2);
      drawPaneComposite(ctx, paneLeft, "canvasLeft", "mapLeft", selLeft.value, stL, 0, topH, halfW, mapH, basemap);
      drawPaneComposite(ctx, paneRight, "canvasRight", "mapRight", selRight.value, stR, halfW, topH, width - halfW, mapH, basemap);
      ctx.fillStyle = "#334155";
      ctx.fillRect(halfW - 1, topH, 2, mapH);
    } else {
      drawPaneComposite(ctx, paneLeft, "canvasLeft", "mapLeft", selLeft.value, stL, 0, topH, width, mapH, basemap);
    }

    // Bottom live chart
    ctx.fillStyle = "#1e293b";
    ctx.fillRect(0, topH + mapH, width, chartH);
    ctx.strokeStyle = "#334155";
    ctx.beginPath();
    ctx.moveTo(0, topH + mapH);
    ctx.lineTo(width, topH + mapH);
    ctx.stroke();
    try {
      ctx.drawImage(chartCanvas, 180, topH + mapH + 4, width - 196, chartH - 8);
    } catch (_) {}
    ctx.fillStyle = "#e2e8f0";
    ctx.font = "bold 12px Inter, Segoe UI, sans-serif";
    ctx.fillText("Live Evacuation Progress", 14, topH + mapH + 26);
    ctx.fillStyle = "#38bdf8";
    ctx.font = "11px Inter, Segoe UI, sans-serif";
    ctx.fillText(`Left: ${selLeft.value}`, 14, topH + mapH + 48);
    if (splitMode) {
      ctx.fillStyle = "#34d399";
      ctx.fillText(`Right: ${selRight.value}`, 14, topH + mapH + 66);
    }

    const recSec = Math.floor((performance.now() - startedMs) / 1000);
    btnRecord.textContent = `Stop & Save (${Math.floor(recSec / 60)}:${String(recSec % 60).padStart(2, "0")})`;
  }

  function stopRecording() {
    if (!recState) return;
    const state = recState;
    recState = null;
    btnRecord.classList.remove("recording");
    btnRecord.textContent = "Record Video";
    try {
      if (state.recorder && state.recorder.state !== "inactive") {
        state.recorder.stop();
      }
    } catch (_) {}
  }

  function startRecording() {
    const mime = pickVideoMime();
    const recCanvas = document.createElement("canvas");
    if (typeof recCanvas.captureStream !== "function" || mime === null) {
      alert("This browser does not support in-page Canvas MediaRecorder capture. Please open in Chrome or Edge.");
      return;
    }

    const vw = window.innerWidth || 1280;
    const vh = window.innerHeight || 720;
    const scale = Math.min(1.0, 1600.0 / Math.max(1, vw));
    recCanvas.width = Math.max(640, Math.round(vw * scale / 2) * 2);
    recCanvas.height = Math.max(360, Math.round(vh * scale / 2) * 2);

    const stream = recCanvas.captureStream(30);
    const opts = mime ? { mimeType: mime, videoBitsPerSecond: 5_000_000 } : { videoBitsPerSecond: 5_000_000 };
    const recorder = new MediaRecorder(stream, opts);
    const chunks = [];
    recorder.ondataavailable = e => {
      if (e.data && e.data.size > 0) chunks.push(e.data);
    };
    recorder.onstop = () => {
      const actualMime = recorder.mimeType || mime || "video/webm";
      const ext = actualMime.includes("mp4") ? "mp4" : "webm";
      const blob = new Blob(chunks, { type: actualMime });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      const rName = splitMode ? `${selLeft.value}_vs_${selRight.value}` : selLeft.value;
      a.download = `kolkata_evac_d${meta.demand}_s${meta.seed_index}_${rName}.${ext}`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
    };

    if (tSim >= meta.horizon_s - 1.0) {
      tSim = 0;
    }
    playing = true;
    btnPlay.textContent = "Pause";

    recState = {
      canvas: recCanvas,
      ctx: recCanvas.getContext("2d"),
      width: recCanvas.width,
      height: recCanvas.height,
      recorder,
      startedMs: performance.now(),
    };
    btnRecord.classList.add("recording");
    recorder.start(500);
  }

  btnRecord.addEventListener("click", () => {
    if (recState) stopRecording();
    else startRecording();
  });

  window.addEventListener("keydown", e => {
    if (e.code === "Space" && e.target.tagName !== "SELECT") {
      e.preventDefault();
      btnPlay.click();
    } else if (e.key === "r" || e.key === "R") {
      btnRestart.click();
    }
  });

  function tick(nowMs) {
    const dtReal = Math.min(0.1, Math.max(0.0, (nowMs - lastFrameMs) / 1000.0));
    lastFrameMs = nowMs;

    if (playing) {
      tSim += dtReal * parseFloat(speedSel.value);
      if (tSim >= meta.horizon_s) {
        tSim = meta.horizon_s;
        playing = false;
        btnPlay.textContent = "Play";
      }
      slider.value = String(tSim);
    }

    timeLabel.textContent = fmtTime(tSim);
    const opts = {
      basemap: basemapSel.value,
      shape: shapeSel.value,
      showFlood: chkFlood.checked,
      showQueue: chkQueue.checked,
      showExits: chkExits.checked,
    };

    const stL = renderLeft(selLeft.value, tSim, opts);
    updateHud(hudLeftEl, stL);
    let stR = null;
    if (splitMode) {
      stR = renderRight(selRight.value, tSim, opts);
      updateHud(hudRightEl, stR);
    }
    drawChart(selLeft.value, selRight.value, tSim);
    if (recState) {
      renderRecordingFrame(stL, stR, opts.basemap);
      if (!playing && tSim >= meta.horizon_s) {
        stopRecording();
      }
    }
    requestAnimationFrame(tick);
  }

  requestAnimationFrame(tick);
})();
</script>
</body>
</html>
"""


def render_web_demo_html(
    payload: dict[str, Any],
    out_path: str | Path,
    default_left: str = "static",
    default_right: str = "coordinated_online",
) -> Path:
    """Write standalone HTML interactive evacuation map visualizer."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    available = list(payload["routers"].keys())
    if default_left not in available and available:
        default_left = available[0]
    if default_right not in available and available:
        default_right = available[-1]

    meta = payload["meta"]
    subtitle = (
        f"Demand: {meta['demand']} | Seed: {meta['seed_index']} | "
        f"Flood: {meta['flood_speed_m_per_min']:.0f} m/min | {meta['total_road_km']:.1f} km"
    )

    payload_json = json.dumps(payload, separators=(",", ":"))
    html = (
        _HTML_TEMPLATE
        .replace("__TITLE__", meta["title"])
        .replace("__SUBTITLE__", subtitle)
        .replace("__PAYLOAD_JSON__", payload_json)
        .replace("__DEFAULT_LEFT__", json.dumps(default_left))
        .replace("__DEFAULT_RIGHT__", json.dumps(default_right))
    )
    out.write_text(html, encoding="utf-8")
    return out
