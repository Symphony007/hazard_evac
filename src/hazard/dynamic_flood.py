"""Dynamic shifting and receding flood hazard model for realistic demonstrations.

Models an urban cloudburst / drainage-surge wave that:
1. Grows outward from low-lying basins along terrain gradients,
2. Shifts spatially across the neighborhood as upstream drains and downstream
   storm pockets peak, and
3. Shrinks / recedes as water drains, reopening submerged roads over time.

Note: Kept separate from ``FloodHazard`` (monotonic benchmark model) so Tasks 1-8
experimental baselines remain bit-for-bit identical.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np

from src.hazard.base import HazardModel
from src.hazard.terrain import resolve_elevation

if TYPE_CHECKING:
    from src.config import HazardConfig


class DynamicFloodHazard(HazardModel):
    """Shifting, bounded, and receding flood-wave hazard implementing ``HazardModel``."""

    supports_reopen: bool = True

    def __init__(
        self,
        G: nx.MultiDiGraph,
        cfg: "HazardConfig",
        elevation: dict[int, float] | None = None,
        recede_end_s: float = 2280.0,
    ) -> None:
        self._G = G
        self._cfg = cfg
        self._ramp_s: float = float(cfg.ramp_min) * 60.0
        self._reopen_ramp_s: float = 0.5 * self._ramp_s
        self._min_speed_factor: float = float(cfg.min_speed_factor)
        self._recede_end_s: float = float(recede_end_s)

        if elevation is not None:
            self.elevation: dict[int, float] = dict(elevation)
        else:
            self.elevation = resolve_elevation(G, cfg)

        self._node_close: dict[int, float] = {}
        self._node_reopen: dict[int, float] = {}
        self._edge_close: dict[tuple[int, int, int], float] = {}
        self._edge_reopen: dict[tuple[int, int, int], float] = {}
        self._closure_schedule_cache: list[tuple[float, tuple[int, int, int]]] | None = None

        self._compute_wave_windows(G, cfg)

    def _compute_wave_windows(self, G: nx.MultiDiGraph, cfg: "HazardConfig") -> None:
        nodes = list(G.nodes())
        if not nodes:
            return

        lats = np.array([float(G.nodes[n]["y"]) for n in nodes], dtype=np.float64)
        lons = np.array([float(G.nodes[n]["x"]) for n in nodes], dtype=np.float64)
        lat0 = float(lats.mean())
        lon0 = float(lons.mean())
        m_per_deg_lat = 111_132.0
        m_per_deg_lon = 111_320.0 * math.cos(math.radians(lat0))

        xs = (lons - lon0) * m_per_deg_lon
        ys = (lats - lat0) * m_per_deg_lat
        span = max(float(xs.max() - xs.min()), float(ys.max() - ys.min()), 400.0)

        elevs = np.array([float(self.elevation[n]) for n in nodes], dtype=np.float64)
        # Use robust 2nd-98th percentile normalization so a single extreme outlier
        # (e.g. urban DSM rooftop/flyover spike or canal bed) does not compress
        # all real city street elevations into a narrow middle band.
        e_lo = float(np.percentile(elevs, 2))
        e_hi = float(np.percentile(elevs, 98))
        if e_hi - e_lo < 1e-6:
            e_lo, e_hi = float(elevs.min()), float(elevs.max())
        e_norm = np.clip((elevs - e_lo) / max(e_hi - e_lo, 1e-6), 0.0, 1.0)

        rng = np.random.default_rng(int(cfg.seed) + 17)
        # Mild deterministic micro-basin variation per node
        node_jitter = rng.normal(0.0, 0.045, size=len(nodes))

        # Pick the starting corner quadrant from the lowest-elevation 10% of nodes
        # (SW corner on real Kolkata SRTM/NASADEM terrain) and drift all the way
        # to the opposite corner so the hazard starts at one end, grows to a
        # compact bounded extent, and slowly shifts to the opposite end.
        low_thresh = float(np.percentile(elevs, 10))
        low_mask = elevs <= low_thresh
        weights = np.maximum(low_thresh - elevs[low_mask] + 0.05, 0.05)
        avg_low_x = float(np.average(xs[low_mask], weights=weights))
        avg_low_y = float(np.average(ys[low_mask], weights=weights))
        sx = -1.0 if avg_low_x <= 0.0 else 1.0
        sy = -1.0 if avg_low_y <= 0.0 else 1.0

        c0_x, c0_y = sx * 0.34 * span, sy * 0.30 * span
        c1_x, c1_y = -sx * 0.34 * span, -sy * 0.30 * span

        # Compact radius so the zone never swallows the whole city at once (~10-14% instantaneous)
        sigma_spatial = 0.145 * span
        t_horizon = float(max(self._recede_end_s, cfg.horizon_min * 60.0))
        dt_sample = 5.0
        t_grid = np.arange(0.0, t_horizon + dt_sample, dt_sample, dtype=np.float64)

        # Plateau envelope: grows smoothly over ~8 min, holds bounded size while shifting
        # across the map, then recedes cleanly by recede_end_s.
        u_t = np.clip(t_grid / self._recede_end_s, 0.0, 1.0)
        rise = np.sin(0.5 * math.pi * np.clip(u_t / 0.22, 0.0, 1.0))
        fall = np.sin(0.5 * math.pi * np.clip((1.0 - u_t) / 0.22, 0.0, 1.0))
        amp_t = np.where(t_grid <= self._recede_end_s, rise * fall, 0.0)

        # Hold at starting corner briefly as it forms, then glide slowly to opposite corner
        s_u = np.clip((u_t - 0.10) / 0.78, 0.0, 1.0)
        shift_t = s_u * s_u * (3.0 - 2.0 * s_u)

        cx_t = c0_x + (c1_x - c0_x) * shift_t
        cy_t = c0_y + (c1_y - c0_y) * shift_t

        # Elevation threshold: low ground floods more readily (0.36), ridges resist (0.64)
        threshold = 0.36 + 0.28 * e_norm + node_jitter

        # Evaluate inundation intensity I(n, t) vectorized across all nodes x time steps
        dx = xs[:, None] - cx_t[None, :]
        dy = ys[:, None] - cy_t[None, :]
        spatial_weight = np.exp(-(dx * dx + dy * dy) / (2.0 * sigma_spatial * sigma_spatial))
        intensity = amp_t[None, :] * spatial_weight - threshold[:, None]

        # Ensure intensity at t=0 is never already submerged unless source pocket at t=0; keep start clean
        intensity[:, 0] = np.minimum(intensity[:, 0], -0.05)

        for idx, n in enumerate(nodes):
            row = intensity[idx]
            wet = np.where(row >= 0.0)[0]
            if len(wet) == 0:
                self._node_close[n] = math.inf
                self._node_reopen[n] = math.inf
                continue
            i0 = int(wet[0])
            i1 = int(wet[-1])
            # Linear interpolation for sub-5s onset & recession timestamps
            if i0 > 0 and row[i0 - 1] < 0.0:
                frac0 = -row[i0 - 1] / max(row[i0] - row[i0 - 1], 1e-9)
                t_c = float(t_grid[i0 - 1] + frac0 * dt_sample)
            else:
                t_c = float(t_grid[i0])

            if i1 + 1 < len(t_grid) and row[i1 + 1] < 0.0:
                frac1 = row[i1] / max(row[i1] - row[i1 + 1], 1e-9)
                t_r = float(t_grid[i1] + frac1 * dt_sample)
            else:
                t_r = float(t_grid[i1] + dt_sample)

            self._node_close[n] = max(5.0, t_c)
            self._node_reopen[n] = max(self._node_close[n] + 30.0, t_r)

        # Edge close/reopen interval = union over endpoints that flood
        for u, v, k in G.edges(keys=True):
            cu, ru = self._node_close[u], self._node_reopen[u]
            cv, rv = self._node_close[v], self._node_reopen[v]
            closes = [c for c in (cu, cv) if math.isfinite(c)]
            reopens = [r for r in (ru, rv) if math.isfinite(r)]
            if not closes:
                self._edge_close[(u, v, k)] = math.inf
                self._edge_reopen[(u, v, k)] = math.inf
            else:
                self._edge_close[(u, v, k)] = min(closes)
                self._edge_reopen[(u, v, k)] = max(reopens)

    def node_arrival_time(self, n: int) -> float:
        return self._node_close[n]

    def node_reopen_time(self, n: int) -> float:
        return self._node_reopen[n]

    def edge_arrival_time(self, u: int, v: int, k: int) -> float:
        return self._edge_close[(u, v, k)]

    def edge_reopen_time(self, u: int, v: int, k: int) -> float:
        return self._edge_reopen[(u, v, k)]

    def is_edge_closed(self, u: int, v: int, k: int, t: float) -> bool:
        t_c = self._edge_close[(u, v, k)]
        if not math.isfinite(t_c):
            return False
        t_r = self._edge_reopen[(u, v, k)]
        return t_c <= t < t_r

    def is_node_flooded(self, n: int, t: float) -> bool:
        t_c = self._node_close[n]
        if not math.isfinite(t_c):
            return False
        return t_c <= t < self._node_reopen[n]

    def edge_speed_factor(self, u: int, v: int, k: int, t: float) -> float:
        t_c = self._edge_close[(u, v, k)]
        if not math.isfinite(t_c):
            return 1.0
        t_r = self._edge_reopen[(u, v, k)]

        if t < t_c:
            ramp_start = t_c - self._ramp_s
            if t <= ramp_start:
                return 1.0
            prog = (t - ramp_start) / max(self._ramp_s, 1e-9)
            return 1.0 - prog * (1.0 - self._min_speed_factor)

        if t < t_r:
            return 0.0

        # Drainage recovery after flood recedes
        rec_end = t_r + self._reopen_ramp_s
        if t < rec_end:
            prog = (t - t_r) / max(self._reopen_ramp_s, 1e-9)
            return 0.35 + prog * (1.0 - 0.35)
        return 1.0

    def next_closure_after(self, u: int, v: int, k: int, t: float) -> float:
        t_c = self._edge_close[(u, v, k)]
        if not math.isfinite(t_c):
            return math.inf
        t_r = self._edge_reopen[(u, v, k)]
        if t >= t_r:
            return math.inf  # Flood already receded; clear for remainder of horizon
        return t_c

    def is_interval_safe(self, u: int, v: int, k: int, t_enter: float, t_exit: float) -> bool:
        t_c = self._edge_close[(u, v, k)]
        if not math.isfinite(t_c):
            return True
        t_r = self._edge_reopen[(u, v, k)]
        # Safe iff [t_enter, t_exit] does not overlap [t_c, t_r)
        return (t_exit < t_c) or (t_enter >= t_r)

    def closure_window_trap_time(self, u: int, v: int, k: int, t_enter: float, t_exit: float) -> float:
        t_c = self._edge_close[(u, v, k)]
        if t_enter >= t_c:
            return float(t_enter)
        return float(t_c)

    def closed_edges(self, t: float) -> set[tuple[int, int, int]]:
        return {
            key for key in self._edge_close
            if self.is_edge_closed(key[0], key[1], key[2], t)
        }

    def closure_schedule(self) -> list[tuple[float, tuple[int, int, int]]]:
        if self._closure_schedule_cache is None:
            entries = [
                (t_c, key)
                for key, t_c in self._edge_close.items()
                if math.isfinite(t_c)
            ]
            entries.sort(key=lambda item: item[0])
            self._closure_schedule_cache = entries
        return list(self._closure_schedule_cache)
