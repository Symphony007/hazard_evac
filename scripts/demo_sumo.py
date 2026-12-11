#!/usr/bin/env python
"""SUMO GUI live demo and side-by-side video recorder (Task 9a).

Shows the SAME flood hazard and the SAME evacuee population under one or two
routers side by side (default: ``static`` vs ``coordinated_online``), with
spread/closure polygons, EXIT POIs, temporary red-X trapped-vehicle markers,
and per-frame HUD telemetry.

Open-loop replay reuses ``SumoReplaySession`` from ``src/sumo/replay.py``
(same route sanitizer, flood closure rule, and calibrated vehicle type).

Usage
-----
  python scripts/demo_sumo.py --mode dry --demand 1500
  python scripts/demo_sumo.py --mode live --demand 1500
  python scripts/demo_sumo.py --mode video --demand 1500
  python scripts/demo_sumo.py --mode both --demand 1500 --routers static coordinated_online
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import traci.constants as tc
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    HazardConfig,
    ScenarioConfig,
    StudyAreaConfig,
    SumoConfig,
    SumoExperimentConfig,
    load_config,
)
from src.graph.loader import get_or_build_graph
from src.hazard.flood import FloodHazard
from src.scenario import build_exits, generate_agents
from src.sumo.demo import (
    DemoHudTracker,
    DemoOverlayManager,
    HudSnapshot,
    Mp4StreamWriter,
    build_edge_flood_polygons,
    compose_side_by_side_frame,
    compose_summary_image,
    create_red_x_icon,
    export_gif,
    format_hud_line,
    pick_best_seed,
    write_gui_settings_file,
)
from src.sumo.replay import SumoReplaySession, build_flood_time_map

KEYFRAME_MINUTES = (5, 10, 15, 20, 30)


def _prepare_router_inputs(
    agents: Sequence[Any],
    exits_set: set[int],
    routes_data: dict[int, list[Any]],
) -> tuple[list[tuple[Any, list[Any]]], int]:
    """Return ``(agents_with_routes, at_exit_count)`` matching ``run_sumo_experiment.py``."""
    agents_with_routes: list[tuple[Any, list[Any]]] = []
    at_exit_count = 0
    for a in agents:
        route = routes_data.get(int(a.id), [])
        if route:
            agents_with_routes.append((a, route))
        elif int(a.origin) in exits_set or int(a.id) in exits_set:
            at_exit_count += 1
    return agents_with_routes, at_exit_count


def _wait_for_file(path: Path, timeout_s: float = 5.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if path.exists() and path.stat().st_size > 0:
            return True
        time.sleep(0.01)
    return path.exists() and path.stat().st_size > 0


def run_demo(
    net_path: str | Path,
    vtype_path: str | Path,
    edge_map_g2s: dict[str, str],
    flood_times_by_sumo_edge: dict[str, float],
    exits: Sequence[int | str],
    agents: Sequence[Any],
    routes_by_router: dict[str, dict[int, list[Any]]],
    routers: Sequence[str],
    demand: int,
    seed_index: int,
    out_dir: str | Path,
    mode: str = "both",
    step_length_s: float = 1.0,
    time_to_teleport: int = -1,
    horizon_s: int = 3600,
    ramp_s: float = 180.0,
    delay_ms: int = 40,
    frame_interval_s: float = 5.0,
    fps: int = 12,
    vtype_id: str = "calib_vtype",
) -> dict[str, Any]:
    """Run lock-step SUMO demo in ``live``, ``video``, ``both``, or ``dry`` mode."""
    if not (1 <= len(routers) <= 2):
        raise ValueError(f"Expected 1 or 2 routers, got {len(routers)}: {routers}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    is_dry = mode == "dry"
    use_gui = mode in ("live", "video", "both")
    record_video = mode in ("video", "both")
    sumo_binary = "sumo" if is_dry else "sumo-gui"
    effective_horizon = min(int(horizon_s), 300) if is_dry else int(horizon_s)
    gui_delay_ms = int(delay_ms) if mode in ("live", "both") else 0

    exits_set = {int(e) for e in exits}
    flood_polygons, total_net_len_m = build_edge_flood_polygons(
        net_path=net_path,
        flood_times_by_sumo_edge=flood_times_by_sumo_edge,
        ramp_s=ramp_s,
    )

    with tempfile.TemporaryDirectory(prefix="sumo_demo_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        red_x_path = create_red_x_icon(tmp_dir / "red_x.png")
        gui_settings_path = write_gui_settings_file(
            tmp_dir / "gui_settings.xml",
            net_path=net_path,
            delay_ms=gui_delay_ms,
        )

        sessions: list[SumoReplaySession] = []
        trackers: list[DemoHudTracker] = []
        overlays: list[DemoOverlayManager] = []

        subscribe_vars = [tc.VAR_ROAD_ID, tc.VAR_POSITION, tc.VAR_SPEED]

        for idx, r_name in enumerate(routers):
            agents_with_routes, at_exit_cnt = _prepare_router_inputs(
                agents=agents,
                exits_set=exits_set,
                routes_data=routes_by_router[r_name],
            )
            extra_args: list[str] = []
            if use_gui:
                win_x = 0 if idx == 0 else 965
                extra_args = [
                    "--gui-settings-file", str(gui_settings_path.resolve()),
                    "--start",
                    "--quit-on-end", "false",
                    "--delay", str(gui_delay_ms),
                    "--window-size", "960,900",
                    "--window-pos", f"{win_x},30",
                ]

            sess = SumoReplaySession(
                net_path=net_path,
                vtype_path=vtype_path,
                agents_with_routes=agents_with_routes,
                edge_map_g2s=edge_map_g2s,
                flood_times_by_sumo_edge=flood_times_by_sumo_edge,
                step_length_s=step_length_s,
                time_to_teleport=time_to_teleport,
                horizon_s=effective_horizon,
                work_dir=tmp_dir / f"work_{r_name}",
                sumo_label=f"demo_{idx}_{r_name}"[:60],
                vtype_id=vtype_id,
                sumo_binary=sumo_binary,
                extra_sumo_args=extra_args,
                subscribe_vars=subscribe_vars,
            )
            tracker = DemoHudTracker(
                router_name=r_name,
                total_agents=len(agents),
                at_exit_count=at_exit_cnt,
                flood_polygons=flood_polygons,
                total_network_length_m=total_net_len_m,
                step_length_s=step_length_s,
            )
            overlay = DemoOverlayManager(
                net_path=net_path,
                exits=exits,
                flood_polygons=flood_polygons,
                red_x_icon_path=red_x_path,
                show_ramp=True,
            )
            sessions.append(sess)
            trackers.append(tracker)
            overlays.append(overlay)

        # Start all sessions and initialize overlays
        for sess, overlay in zip(sessions, overlays):
            conn = sess.prepare_and_start()
            overlay.on_start(conn, is_gui=use_gui)

        mp4_path = out_path / "demo.mp4"
        gif_path = out_path / "demo.gif"
        mp4_writer = Mp4StreamWriter(mp4_path, fps=fps) if record_video else None
        gif_frames: list[Image.Image] = []
        saved_keyframes: dict[int, Path] = {}
        keyframe_targets_s = [m * 60.0 for m in KEYFRAME_MINUTES]
        next_keyframe_idx = 0

        last_pane_imgs: list[Image.Image | None] = [None] * len(sessions)
        pending_capture: dict[str, Any] | None = None
        frame_seq = 0
        next_frame_t = float(frame_interval_s)
        next_hud_log_t = 30.0
        hud_history: list[list[HudSnapshot]] = []

        def _flush_pending_capture() -> None:
            nonlocal pending_capture, next_keyframe_idx
            if pending_capture is None or mp4_writer is None:
                return
            shots: list[tuple[int, Path]] = pending_capture["shots"]
            snaps: list[HudSnapshot] = pending_capture["snaps"]
            cap_t: float = pending_capture["t_now"]

            pane_imgs: list[Image.Image] = []
            for i in range(len(sessions)):
                shot_path = dict(shots).get(i)
                if shot_path is not None and _wait_for_file(shot_path):
                    with Image.open(shot_path) as im:
                        pane_imgs.append(im.copy())
                    last_pane_imgs[i] = pane_imgs[-1]
                    try:
                        shot_path.unlink()
                    except OSError:
                        pass
                elif last_pane_imgs[i] is not None:
                    pane_imgs.append(last_pane_imgs[i])
                else:
                    pane_imgs.append(Image.new("RGB", (960, 900), (255, 255, 255)))

            composed = compose_side_by_side_frame(
                img_left=pane_imgs[0],
                hud_left=snaps[0],
                img_right=pane_imgs[1] if len(pane_imgs) > 1 else None,
                hud_right=snaps[1] if len(snaps) > 1 else None,
                t_now_s=cap_t,
            )
            mp4_writer.append(composed)

            # Downscale immediately for GIF to keep memory bounded
            w, h = composed.size
            if w > 800:
                gh = max(2, int(round(h * (800.0 / w))))
                gif_thumb = composed.resize((800, gh), Image.Resampling.LANCZOS)
            else:
                gif_thumb = composed.copy()
            gif_frames.append(gif_thumb.convert("P", palette=Image.Palette.ADAPTIVE))

            while next_keyframe_idx < len(keyframe_targets_s) and cap_t >= keyframe_targets_s[next_keyframe_idx]:
                mins = KEYFRAME_MINUTES[next_keyframe_idx]
                kf_path = out_path / f"keyframe_{mins:02d}min.png"
                composed.save(kf_path)
                saved_keyframes[mins] = kf_path
                next_keyframe_idx += 1

            pending_capture = None

        max_steps = int(effective_horizon / step_length_s) + 1
        current_t = 0.0

        try:
            for _step in range(max_steps):
                active_any = False
                step_snaps: list[HudSnapshot] = []
                for sess, tracker, overlay in zip(sessions, trackers, overlays):
                    if not sess.finished:
                        info = sess.step()
                        active_any = True
                        current_t = max(current_t, info.t_now)
                        overlay.update(sess.conn, info.t_now, info.trapped_events)
                        snap = tracker.update(
                            t_now=info.t_now,
                            departed_ids=info.departed_ids,
                            arrived_ids=info.arrived_ids,
                            trapped_count_step=len(info.trapped_events),
                            sub_results=info.sub_results,
                        )
                    else:
                        snap = tracker.last_snapshot
                    step_snaps.append(snap)

                # A queued gui.screenshot() flushes during the simulationStep() above
                if pending_capture is not None:
                    _flush_pending_capture()

                if current_t + 1e-9 >= next_hud_log_t:
                    hud_history.append(step_snaps)
                    for snap in step_snaps:
                        print("  " + format_hud_line(snap))
                    while next_hud_log_t <= current_t + 1e-9:
                        next_hud_log_t += 30.0

                if record_video and (current_t + 1e-9 >= next_frame_t):
                    frame_seq += 1
                    shots_req: list[tuple[int, Path]] = []
                    for i, sess in enumerate(sessions):
                        if not sess.finished:
                            s_path = tmp_dir / f"shot_{frame_seq}_{i}.png"
                            try:
                                sess.conn.gui.screenshot("View #0", str(s_path), width=960, height=900)
                                shots_req.append((i, s_path))
                            except Exception:
                                pass
                    if shots_req:
                        pending_capture = {
                            "shots": shots_req,
                            "snaps": list(step_snaps),
                            "t_now": current_t,
                        }
                    while next_frame_t <= current_t + 1e-9:
                        next_frame_t += frame_interval_s

                if all(sess.finished for sess in sessions) or not active_any:
                    break

            # Flush any trailing queued screenshot with one extra step if needed
            if pending_capture is not None and record_video:
                for i, _s_path in pending_capture["shots"]:
                    try:
                        sessions[i].conn.simulationStep()
                    except Exception:
                        pass
                _flush_pending_capture()
        finally:
            if mp4_writer is not None:
                mp4_writer.close()

        outcomes_by_router = {
            r_name: sess.close_and_collect()
            for r_name, sess in zip(routers, sessions)
        }

        final_snaps = [t.last_snapshot for t in trackers]
        summary_img_path = None
        if record_video:
            summary_img_path = compose_summary_image(
                hud_left=final_snaps[0],
                hud_right=final_snaps[1] if len(final_snaps) > 1 else None,
                demand=demand,
                seed_index=seed_index,
                out_path=out_path / "summary.png",
            )
            if gif_frames:
                export_gif(gif_frames, gif_path, max_width=800, fps=8)

        print("\n[demo_sumo] Final HUD summary:")
        for snap in final_snaps:
            print("  " + format_hud_line(snap))

        return {
            "mode": mode,
            "demand": demand,
            "seed_index": seed_index,
            "routers": list(routers),
            "final_hud": final_snaps,
            "hud_history": hud_history,
            "outcomes": outcomes_by_router,
            "mp4_path": mp4_path if record_video and mp4_path.exists() else None,
            "gif_path": gif_path if record_video and gif_path.exists() else None,
            "summary_path": summary_img_path,
            "keyframes": saved_keyframes,
        }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SUMO GUI live demo and video recorder (Task 9a).")
    parser.add_argument("--graph-config", default="configs/study_area.yaml")
    parser.add_argument("--hazard-config", default="configs/hazard.yaml")
    parser.add_argument("--scenario-config", default="configs/scenario.yaml")
    parser.add_argument("--traffic-config", default="configs/traffic.yaml")
    parser.add_argument("--coord-config", default="configs/coordinated.yaml")
    parser.add_argument("--sumo-config", default="configs/sumo.yaml")
    parser.add_argument("--exp-config", default="configs/sumo_experiment.yaml")
    parser.add_argument("--demand", type=int, default=1500)
    parser.add_argument("--seed-index", default="auto", help="Seed index or 'auto'")
    parser.add_argument(
        "--routers",
        nargs="+",
        default=["static", "coordinated_online"],
        help="1 or 2 router names to display side by side",
    )
    parser.add_argument(
        "--mode",
        choices=["live", "video", "both", "dry"],
        default="both",
        help="Execution mode: live GUI, video capture, both, or headless dry validation",
    )
    parser.add_argument("--delay-ms", type=int, default=40)
    parser.add_argument("--frame-interval-s", type=float, default=5.0)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--out", default="outputs/demo")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if not (1 <= len(args.routers) <= 2):
        parser.error("--routers accepts 1 or 2 router names")

    graph_cfg = load_config(PROJECT_ROOT / args.graph_config, StudyAreaConfig)
    hazard_cfg = load_config(PROJECT_ROOT / args.hazard_config, HazardConfig)
    scenario_cfg = load_config(PROJECT_ROOT / args.scenario_config, ScenarioConfig)
    sumo_cfg = load_config(PROJECT_ROOT / args.sumo_config, SumoConfig)
    exp_cfg = load_config(PROJECT_ROOT / args.exp_config, SumoExperimentConfig)

    task8_dir = PROJECT_ROOT / exp_cfg.output_dir
    raw_dir = task8_dir / "raw"
    routes_dir = task8_dir / "routes"

    router_a = args.routers[0]
    router_b = args.routers[1] if len(args.routers) > 1 else None

    if str(args.seed_index).lower() == "auto":
        seed_index, seed_info = pick_best_seed(raw_dir, args.demand, router_a, router_b)
        best = seed_info["best"]
        print(f"[demo_sumo] Auto-picked seed_index={seed_index} at demand={args.demand}:")
        for cand in seed_info["candidates"]:
            s = cand["seed_index"]
            ta = cand["trapped_a"]
            tb = cand["trapped_b"]
            diff = cand["abs_diff_trapped_pp"]
            mark = " <-- SELECTED" if s == seed_index else ""
            if tb is not None:
                print(
                    f"  seed={s}: {router_a} trapped={ta:.2f}% (safe={cand['safe_a']:.2f}%) | "
                    f"{router_b} trapped={tb:.2f}% (safe={cand['safe_b']:.2f}%) | "
                    f"|diff|={diff:.2f} pp{mark}"
                )
            else:
                print(f"  seed={s}: {router_a} trapped={ta:.2f}% (safe={cand['safe_a']:.2f}%){mark}")
    else:
        seed_index = int(args.seed_index)
        print(f"[demo_sumo] Using explicit seed_index={seed_index} at demand={args.demand}")

    # Load stored route pickles from outputs/task8/routes (read-only)
    routes_by_router: dict[str, dict[int, list[Any]]] = {}
    for r_name in args.routers:
        pkl_path = routes_dir / f"routes_demand{args.demand}_seed{seed_index}_{r_name}.pkl"
        if not pkl_path.exists():
            raise FileNotFoundError(
                f"Stored route pickle not found: {pkl_path}. "
                f"Run scripts/run_sumo_experiment.py first for demand={args.demand}, seed={seed_index}."
            )
        with open(pkl_path, "rb") as f:
            routes_by_router[r_name] = pickle.load(f)

    sumo_dir = PROJECT_ROOT / sumo_cfg.sumo_dir
    net_path = sumo_dir / "net.net.xml"
    vtype_path = sumo_dir / "vtype.add.xml"
    map_path = sumo_dir / "edge_map.json"

    with open(map_path, "r", encoding="utf-8") as f:
        edge_map_data = json.load(f)
    edge_map_g2s: dict[str, str] = edge_map_data["graph_to_sumo"]
    edge_map_s2g: dict[str, list[int]] = edge_map_data["sumo_to_graph"]

    # Rebuild graph, hazard, exits, agents identically to run_sumo_experiment.py
    G = get_or_build_graph(graph_cfg)
    hazard_seed = exp_cfg.base_hazard_seed + seed_index
    scenario_seed = exp_cfg.base_scenario_seed + seed_index

    h_cfg = replace(
        hazard_cfg,
        spread_speed_m_per_min=float(exp_cfg.flood_speed_m_per_min),
        seed=int(hazard_seed),
        terrain_seed=int(hazard_cfg.terrain_seed),
    )
    hazard = FloodHazard(G, h_cfg)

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

    flood_times = build_flood_time_map(hazard, edge_map_s2g)
    ramp_s = float(h_cfg.ramp_min) * 60.0

    print(
        f"[demo_sumo] Starting mode={args.mode} | routers={args.routers} | "
        f"demand={args.demand} | seed={seed_index} | out={args.out}"
    )
    run_demo(
        net_path=net_path,
        vtype_path=vtype_path,
        edge_map_g2s=edge_map_g2s,
        flood_times_by_sumo_edge=flood_times,
        exits=exits,
        agents=agents,
        routes_by_router=routes_by_router,
        routers=args.routers,
        demand=args.demand,
        seed_index=seed_index,
        out_dir=PROJECT_ROOT / args.out,
        mode=args.mode,
        step_length_s=sumo_cfg.step_length_s,
        time_to_teleport=sumo_cfg.time_to_teleport,
        horizon_s=exp_cfg.horizon_s,
        ramp_s=ramp_s,
        delay_ms=args.delay_ms,
        frame_interval_s=args.frame_interval_s,
        fps=args.fps,
    )


if __name__ == "__main__":
    main()
