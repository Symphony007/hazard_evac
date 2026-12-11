"""SUMO open-loop replay engine for evacuation routes (Task 8b).

Open-Loop Limitation
--------------------
Routes are fixed (computed by the point-queue router) and replayed in SUMO
without any re-routing.  SUMO provides microscopic car-following physics,
junction conflicts, and vehicle-level flood closure, but routers do NOT react
to SUMO's real-time traffic state.  This is intentional: the goal is to
validate whether the router's chosen paths survive microscopic traffic, not to
re-optimise them.

Flood Closure Rule
------------------
At each simulation step t, every vehicle whose current road edge e has
flood_time[e] <= t is immediately removed (trapped).  This matches the
point-queue rule: being on an edge when it closes => trapped.
We do NOT use setDisallowed because that only blocks new entries; existing
vehicles need to be detected and removed.  Subscriptions (DOMAIN_VEHICLE,
VAR_ROAD_ID) give us per-vehicle road id without per-vehicle API calls inside
the step loop.

Efficiency
----------
- One subscription per vehicle (set at insertion), read in bulk via
  getAllSubscriptionResults() each step.
- Tripinfo XML output captures duration/waitingTime/timeLoss/departDelay for
  all arrivals without per-step queries.
- No other per-vehicle TraCI calls are made inside the step loop.
"""

from __future__ import annotations

import os
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import traci
import traci.constants as tc

from src.sumo.network import edge_to_sumo_id, find_sumo_binary
from src.sumo.routes import SanitizerStats, sanitize_agent_routes


# ---------------------------------------------------------------------------
# Data classes for per-vehicle outcomes
# ---------------------------------------------------------------------------

@dataclass
class VehicleOutcome:
    """Outcome for one vehicle in a SUMO replay run.

    Status values
    -------------
    ARRIVED       - Vehicle reached an exit (tripinfo recorded).
    TRAPPED       - Removed because its current edge flooded at time `trap_time`.
    UNFINISHED    - Still in network at horizon (gridlock or too slow).
    NEVER_INSERTED - SUMO never inserted the vehicle (departure capacity issue).
    ROUTE_DROPPED  - Route had unrepairable disconnections or empty after reversal removal.
    """

    agent_id: int
    status: str            # "ARRIVED" | "TRAPPED" | "UNFINISHED" | "NEVER_INSERTED" | "ROUTE_DROPPED"

    # --- ARRIVED fields (from tripinfo) ---
    duration_s: float | None = None        # total trip duration from actual departure
    waiting_time_s: float | None = None    # cumulative time stopped (speed < threshold)
    time_loss_s: float | None = None       # time lost vs free-flow travel
    depart_delay_s: float | None = None    # delay between intended and actual departure

    # --- TRAPPED fields ---
    trap_time_s: float | None = None
    trap_edge_sumo_id: str | None = None   # SUMO edge id where vehicle was when trapped

    # --- Shared timing (for ARRIVED and common-safe metric) ---
    planned_depart_s: float | None = None  # agent.depart_time_s
    actual_depart_s: float | None = None   # actual insertion time in SUMO
    actual_arrival_s: float | None = None  # time vehicle reached exit (ARRIVED only)


class ReplayResults(dict):
    """Dictionary mapping agent_id -> VehicleOutcome with attached sanitizer stats."""

    sanitizer_stats: SanitizerStats | None = None


@dataclass
class ReplayStepInfo:
    """Snapshot produced by one step of ``SumoReplaySession.step()``."""

    step: int
    t_now: float
    departed_ids: list[str]
    arrived_ids: list[str]
    # List of (veh_id, agent_id, road_id, last_sub_vals_before_removal)
    trapped_events: list[tuple[str, int, str, dict[int, Any]]]
    # Active vehicles' subscription dicts (excluding vehicles removed this step)
    sub_results: dict[str, dict[int, Any]]
    all_done: bool
    n_inserted: int
    n_arrived: int
    n_trapped: int


# ---------------------------------------------------------------------------
# Route file writer (open-loop, one vehicle per agent with route)
# ---------------------------------------------------------------------------

def write_replay_routes(
    rou_path: str | Path,
    agents_with_routes: list[tuple[Any, list[Any]]],  # (Evacuee, route_edges)
    edge_map_g2s: dict[str, str],
    vtype_id: str = "calib_vtype",
) -> list[int]:
    """Write a SUMO routes XML file for open-loop replay.

    Parameters
    ----------
    rou_path : str or Path
        Output route file path.
    agents_with_routes : list of (Evacuee, route_edges)
        Only agents with non-empty route_edges should be passed here.
        Agents already at an exit (no route) or with no route are excluded.
    edge_map_g2s : dict
        Mapping from "u,v,k" graph edge key to SUMO edge id.
    vtype_id : str
        Vehicle type id from vtype.add.xml.

    Returns
    -------
    list[int]
        Agent IDs successfully written to the route file, sorted by departure time.
    """
    # Sort by departure time, break ties by agent id (SUMO requires chronological order)
    sorted_pairs = sorted(agents_with_routes, key=lambda x: (float(x[0].depart_time_s), int(x[0].id)))

    written_ids: list[int] = []

    with open(rou_path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write("<routes>\n")

        for agent, route_edges in sorted_pairs:
            if not route_edges:
                continue

            sumo_edge_ids: list[str] = []
            for item in route_edges:
                if isinstance(item, str):
                    sumo_edge_ids.append(item)
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    u, v = item[0], item[1]
                    k = item[2] if len(item) >= 3 else 0
                    seid = edge_map_g2s.get(f"{u},{v},{k}")
                    if seid is not None:
                        sumo_edge_ids.append(seid)

            # Deduplicate consecutive repeated edges (can happen at replan boundaries)
            deduped: list[str] = []
            for eid in sumo_edge_ids:
                if not deduped or deduped[-1] != eid:
                    deduped.append(eid)

            if not deduped:
                continue

            edges_str = " ".join(deduped)
            aid = int(agent.id)
            # departLane="best": SUMO picks the best lane for the route
            # departPos="free": place at the first free position
            # departSpeed="max": enter at free-flow speed
            # arrivalPos="max": exit at the far end of the last edge
            f.write(f'    <route id="r_{aid}" edges="{edges_str}"/>\n')
            f.write(
                f'    <vehicle id="veh_{aid}" type="{vtype_id}" route="r_{aid}" '
                f'depart="{agent.depart_time_s:.2f}" '
                f'departLane="best" departPos="free" departSpeed="max" arrivalPos="max"/>\n'
            )
            written_ids.append(aid)

        f.write("</routes>\n")

    return written_ids


# ---------------------------------------------------------------------------
# Tripinfo XML parser
# ---------------------------------------------------------------------------

def _parse_tripinfo(tripinfo_path: str | Path) -> dict[int, dict[str, float]]:
    """Parse SUMO tripinfo XML and return per-agent metrics.

    Returns
    -------
    dict[int, dict]
        agent_id -> {duration, waitingTime, timeLoss, departDelay, depart, arrival}
    """
    result: dict[int, dict[str, float]] = {}
    if not Path(tripinfo_path).exists():
        return result
    try:
        tree = ET.parse(str(tripinfo_path))
    except ET.ParseError:
        return result

    for elem in tree.getroot().findall("tripinfo"):
        vid = elem.get("id", "")
        if not vid.startswith("veh_"):
            continue
        try:
            aid = int(vid.replace("veh_", ""))
        except ValueError:
            continue
        result[aid] = {
            "duration": float(elem.get("duration", "nan")),
            "waitingTime": float(elem.get("waitingTime", "nan")),
            "timeLoss": float(elem.get("timeLoss", "nan")),
            "departDelay": float(elem.get("departDelay", "nan")),
            "depart": float(elem.get("depart", "nan")),
            "arrival": float(elem.get("arrival", "nan")),
        }
    return result


# ---------------------------------------------------------------------------
# Stepwise Replay Session & Main Replay Function
# ---------------------------------------------------------------------------

class SumoReplaySession:
    """Step-by-step SUMO open-loop replay session with TraCI subscriptions.

    Encapsulates route sanitization, route file writing, SUMO launch, per-step
    flood closure checks, and final outcome assembly so both batch ``replay_routes``
    and lock-step visual/GUI demos share the exact same replay engine.
    """

    def __init__(
        self,
        net_path: str | Path,
        vtype_path: str | Path,
        agents_with_routes: list[tuple[Any, list[tuple]]],
        edge_map_g2s: dict[str, str],
        flood_times_by_sumo_edge: dict[str, float],
        step_length_s: float = 1.0,
        time_to_teleport: int = -1,
        horizon_s: int = 3600,
        work_dir: str | Path | None = None,
        sumo_label: str = "replay",
        vtype_id: str = "calib_vtype",
        sumo_binary: str = "sumo",
        extra_sumo_args: Sequence[str] | None = None,
        subscribe_vars: Sequence[int] | None = None,
    ) -> None:
        self.net_path = net_path
        self.vtype_path = vtype_path
        self.agents_with_routes = agents_with_routes
        self.edge_map_g2s = edge_map_g2s
        self.flood_times_by_sumo_edge = flood_times_by_sumo_edge
        self.step_length_s = float(step_length_s)
        self.time_to_teleport = int(time_to_teleport)
        self.horizon_s = int(horizon_s)
        self.work_dir = work_dir
        self.sumo_label = sumo_label
        self.vtype_id = vtype_id
        self.sumo_binary = sumo_binary
        self.extra_sumo_args = list(extra_sumo_args) if extra_sumo_args else []
        self.subscribe_vars = list(subscribe_vars) if subscribe_vars else [tc.VAR_ROAD_ID]
        if tc.VAR_ROAD_ID not in self.subscribe_vars:
            self.subscribe_vars.insert(0, tc.VAR_ROAD_ID)

        self._own_tmpdir: str | None = None
        self.work_dir_path: Path | None = None
        self.tripinfo_path: Path | None = None
        self.outcomes = ReplayResults()
        self.planned_depart: dict[int, float] = {}
        self.written_ids: list[int] = []
        self.conn: Any = None

        self.inserted_ids: set[str] = set()
        self.arrived_ids: set[str] = set()
        self.trapped_ids: set[str] = set()
        self.actual_depart_times: dict[str, float] = {}
        self.actual_arrival_times: dict[str, float] = {}
        self.step_count: int = 0
        self.finished: bool = False
        self._collected: bool = False

    def prepare_and_start(self) -> Any:
        """Sanitize routes, write XML files, and launch SUMO/SUMO-GUI via TraCI."""
        sumo_bin = find_sumo_binary(self.sumo_binary)

        if self.work_dir is None:
            self._own_tmpdir = tempfile.mkdtemp(prefix="sumo_replay_")
            self.work_dir_path = Path(self._own_tmpdir)
        else:
            self.work_dir_path = Path(self.work_dir)
            self.work_dir_path.mkdir(parents=True, exist_ok=True)

        rou_path = self.work_dir_path / f"{self.sumo_label}_routes.rou.xml"
        self.tripinfo_path = self.work_dir_path / f"{self.sumo_label}_tripinfo.xml"

        sanitized_pairs, dropped_aids, sanitizer_stats = sanitize_agent_routes(
            net_path=self.net_path,
            agents_with_routes=self.agents_with_routes,
            edge_map_g2s=self.edge_map_g2s,
        )

        self.outcomes = ReplayResults()
        self.outcomes.sanitizer_stats = sanitizer_stats

        self.written_ids = write_replay_routes(
            rou_path=rou_path,
            agents_with_routes=sanitized_pairs,
            edge_map_g2s=self.edge_map_g2s,
            vtype_id=self.vtype_id,
        )
        written_set: set[int] = set(self.written_ids)

        self.planned_depart = {
            int(a.id): float(a.depart_time_s)
            for a, _ in self.agents_with_routes
        }

        for aid in dropped_aids:
            self.outcomes[aid] = VehicleOutcome(
                agent_id=aid,
                status="ROUTE_DROPPED",
                planned_depart_s=self.planned_depart.get(aid),
            )

        for agent, _ in self.agents_with_routes:
            aid = int(agent.id)
            if aid not in written_set and aid not in self.outcomes:
                self.outcomes[aid] = VehicleOutcome(
                    agent_id=aid,
                    status="NEVER_INSERTED",
                    planned_depart_s=float(agent.depart_time_s),
                )

        sumo_cmd = [
            sumo_bin,
            "-n", str(Path(self.net_path).resolve()),
            "-r", str(rou_path.resolve()),
            "-a", str(Path(self.vtype_path).resolve()),
            "--no-step-log", "true",
            "--time-to-teleport", str(self.time_to_teleport),
            "--step-length", str(self.step_length_s),
            "--tripinfo-output", str(self.tripinfo_path.resolve()),
            *self.extra_sumo_args,
        ]

        traci.start(sumo_cmd, label=self.sumo_label)
        self.conn = traci.getConnection(self.sumo_label)
        return self.conn

    def step(self) -> ReplayStepInfo:
        """Advance SUMO by one step, enforce flood closures, and return step state."""
        if self.conn is None:
            raise RuntimeError("Session not started; call prepare_and_start() first.")

        self.conn.simulationStep()
        t_now = float(self.conn.simulation.getTime())
        self.step_count += 1

        departed_ids = list(self.conn.simulation.getDepartedIDList())
        for vid in departed_ids:
            self.inserted_ids.add(vid)
            self.actual_depart_times[vid] = t_now
            self.conn.vehicle.subscribe(vid, self.subscribe_vars)

        arrived_ids = list(self.conn.simulation.getArrivedIDList())
        for vid in arrived_ids:
            self.arrived_ids.add(vid)
            self.actual_arrival_times[vid] = t_now

        sub_results = self.conn.vehicle.getAllSubscriptionResults()
        to_remove: list[str] = []
        for vid, vals in sub_results.items():
            if vid in self.trapped_ids or vid in self.arrived_ids:
                continue
            road_id: str = vals.get(tc.VAR_ROAD_ID, "")
            if road_id.startswith(":") or not road_id:
                continue
            flood_t = self.flood_times_by_sumo_edge.get(road_id, float("inf"))
            if flood_t <= t_now:
                to_remove.append(vid)

        trapped_events: list[tuple[str, int, str, dict[int, Any]]] = []
        for vid in to_remove:
            if vid not in sub_results:
                continue
            last_vals = dict(sub_results[vid])
            road_id = last_vals.get(tc.VAR_ROAD_ID, "")
            self.trapped_ids.add(vid)
            try:
                self.conn.vehicle.unsubscribe(vid)
            except Exception:
                pass
            try:
                self.conn.vehicle.remove(vid)
            except Exception:
                pass
            aid = int(vid.replace("veh_", ""))
            self.outcomes[aid] = VehicleOutcome(
                agent_id=aid,
                status="TRAPPED",
                trap_time_s=t_now,
                trap_edge_sumo_id=road_id,
                planned_depart_s=self.planned_depart.get(aid),
                actual_depart_s=self.actual_depart_times.get(vid),
            )
            trapped_events.append((vid, aid, road_id, last_vals))

        removed_set = {vid for vid, _, _, _ in trapped_events}
        active_sub = {
            vid: vals
            for vid, vals in sub_results.items()
            if vid not in removed_set and vid not in self.arrived_ids and vid not in self.trapped_ids
        }

        active_in_network = self.conn.simulation.getMinExpectedNumber()
        all_done = len(self.inserted_ids) >= len(self.written_ids) and active_in_network == 0
        if all_done or t_now >= self.horizon_s:
            self.finished = True

        return ReplayStepInfo(
            step=self.step_count,
            t_now=t_now,
            departed_ids=departed_ids,
            arrived_ids=arrived_ids,
            trapped_events=trapped_events,
            sub_results=active_sub,
            all_done=all_done,
            n_inserted=len(self.inserted_ids),
            n_arrived=len(self.arrived_ids),
            n_trapped=len(self.trapped_ids),
        )

    def close_and_collect(self) -> ReplayResults:
        """Close TraCI connection, parse tripinfo, finalize outcomes, and cleanup."""
        if self._collected:
            return self.outcomes
        self._collected = True

        try:
            try:
                if self.conn is not None:
                    self.conn.close()
            except Exception:
                try:
                    traci.getConnection(self.sumo_label).close()
                except Exception:
                    pass

            tripinfo = _parse_tripinfo(self.tripinfo_path) if self.tripinfo_path else {}

            for vid in self.arrived_ids:
                aid = int(vid.replace("veh_", ""))
                if aid in self.outcomes:
                    continue
                info = tripinfo.get(aid, {})
                self.outcomes[aid] = VehicleOutcome(
                    agent_id=aid,
                    status="ARRIVED",
                    duration_s=info.get("duration"),
                    waiting_time_s=info.get("waitingTime"),
                    time_loss_s=info.get("timeLoss"),
                    depart_delay_s=info.get("departDelay"),
                    planned_depart_s=self.planned_depart.get(aid),
                    actual_depart_s=self.actual_depart_times.get(vid),
                    actual_arrival_s=self.actual_arrival_times.get(vid),
                )

            for vid in self.inserted_ids:
                aid = int(vid.replace("veh_", ""))
                if aid not in self.outcomes:
                    self.outcomes[aid] = VehicleOutcome(
                        agent_id=aid,
                        status="UNFINISHED",
                        planned_depart_s=self.planned_depart.get(aid),
                        actual_depart_s=self.actual_depart_times.get(vid),
                    )

            for aid in self.written_ids:
                if aid not in self.outcomes:
                    self.outcomes[aid] = VehicleOutcome(
                        agent_id=aid,
                        status="NEVER_INSERTED",
                        planned_depart_s=self.planned_depart.get(aid),
                    )

            return self.outcomes
        finally:
            try:
                traci.getConnection(self.sumo_label).close()
            except Exception:
                pass
            if self._own_tmpdir is not None:
                import shutil
                shutil.rmtree(self._own_tmpdir, ignore_errors=True)
                self._own_tmpdir = None


def replay_routes(
    net_path: str | Path,
    vtype_path: str | Path,
    agents_with_routes: list[tuple[Any, list[tuple]]],  # (Evacuee, route_edges)
    edge_map_g2s: dict[str, str],
    flood_times_by_sumo_edge: dict[str, float],  # sumo_edge_id -> flood arrival time (s); inf if never
    step_length_s: float = 1.0,
    time_to_teleport: int = -1,
    horizon_s: int = 3600,
    work_dir: str | Path | None = None,
    sumo_label: str = "replay",
    vtype_id: str = "calib_vtype",
    sumo_binary: str = "sumo",
    extra_sumo_args: Sequence[str] | None = None,
    subscribe_vars: Sequence[int] | None = None,
    on_start: Callable[[SumoReplaySession], None] | None = None,
    on_step: Callable[[SumoReplaySession, ReplayStepInfo], bool | None] | None = None,
    on_finish: Callable[[ReplayResults], None] | None = None,
) -> dict[int, VehicleOutcome]:
    """Replay fixed router routes in SUMO with flood road closures.

    Open-Loop: routes are fixed at input; SUMO provides microscopic physics.
    Flood closure: vehicles on an edge whose flood_time <= t are removed at step t.
    Uses vehicle subscriptions + bulk getAllSubscriptionResults for efficiency.
    """
    session = SumoReplaySession(
        net_path=net_path,
        vtype_path=vtype_path,
        agents_with_routes=agents_with_routes,
        edge_map_g2s=edge_map_g2s,
        flood_times_by_sumo_edge=flood_times_by_sumo_edge,
        step_length_s=step_length_s,
        time_to_teleport=time_to_teleport,
        horizon_s=horizon_s,
        work_dir=work_dir,
        sumo_label=sumo_label,
        vtype_id=vtype_id,
        sumo_binary=sumo_binary,
        extra_sumo_args=extra_sumo_args,
        subscribe_vars=subscribe_vars,
    )

    try:
        session.prepare_and_start()
        if on_start is not None:
            on_start(session)

        max_steps = int(horizon_s / step_length_s) + 1
        for _step in range(max_steps):
            step_info = session.step()
            if on_step is not None:
                keep_going = on_step(session, step_info)
                if keep_going is False:
                    break
            if step_info.all_done:
                break

        outcomes = session.close_and_collect()
        if on_finish is not None:
            on_finish(outcomes)
        return outcomes
    except Exception:
        # Ensure connection and temporary directories are always cleaned up on failure
        try:
            traci.getConnection(sumo_label).close()
        except Exception:
            pass
        if session._own_tmpdir is not None:
            import shutil
            shutil.rmtree(session._own_tmpdir, ignore_errors=True)
            session._own_tmpdir = None
        raise


# ---------------------------------------------------------------------------
# Convenience: build flood_times_by_sumo_edge from hazard + edge_map
# ---------------------------------------------------------------------------

def build_flood_time_map(
    hazard: Any,
    edge_map_s2g: dict[str, list[int]],
) -> dict[str, float]:
    """Build a dict mapping SUMO edge id -> flood arrival time (seconds).

    Parameters
    ----------
    hazard : HazardModel
        Hazard providing edge_arrival_time(u, v, k).
    edge_map_s2g : dict
        SUMO edge id -> [u, v, k] graph edge key (from edge_map.json).

    Returns
    -------
    dict[str, float]
        sumo_edge_id -> flood arrival time in seconds (math.inf if never floods).
    """
    import math
    flood_map: dict[str, float] = {}
    for sumo_id, (u, v, k) in edge_map_s2g.items():
        try:
            t_flood = hazard.edge_arrival_time(int(u), int(v), int(k))
        except Exception:
            t_flood = math.inf
        flood_map[sumo_id] = float(t_flood) if t_flood is not None else math.inf
    return flood_map

