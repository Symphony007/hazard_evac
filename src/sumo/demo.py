"""SUMO visualization, overlay, HUD, and video stitching helpers (Task 9a).

Provides reusable, unit-testable components for ``scripts/demo_sumo.py``:
- Auto seed selection from stored Task 8 per-run JSON records.
- Closed flood-polygon geometry builder from ``sumolib`` edge shapes.
- SUMO GUI view-settings XML generator (by-speed vehicle coloring, white bg, grey net).
- Per-step HUD tracker (moving, arrived, trapped, % road flooded, mean waiting time).
- Per-step TraCI overlay manager (flood/ramp polygons, exit POIs, 30s trapped-X POIs).
- Side-by-side Pillow frame stitcher, summary card renderer, MP4 and GIF writers.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import imageio
import numpy as np
import traci.constants as tc
from PIL import Image, ImageDraw, ImageFont

from src.sumo.routes import SumoNetCache

# Layout constants (all even so composed 960x900 panes yield 1928x1080, divisible by 2 for H.264)
HEADER_HEIGHT = 64
TITLE_HEIGHT = 44
HUD_HEIGHT = 72
PANE_GAP = 8

FLOOD_COLOR_RGBA = (230, 30, 30, 175)
RAMP_COLOR_RGBA = (255, 165, 0, 145)
EXIT_COLOR_RGBA = (0, 175, 0, 255)
TRAPPED_COLOR_RGBA = (220, 0, 0, 255)

DEFAULT_FLOOD_LAYER = 6
DEFAULT_EXIT_LAYER = 10
DEFAULT_TRAPPED_LAYER = 12
TRAPPED_POI_TTL_S = 30.0


# ---------------------------------------------------------------------------
# Auto seed selection
# ---------------------------------------------------------------------------

def pick_best_seed(
    raw_dir: str | Path,
    demand: int,
    router_a: str,
    router_b: str | None = None,
) -> tuple[int, dict[str, Any]]:
    """Pick the seed with the largest difference in ``sumo_trapped_pct`` between routers.

    Scans ``result_demand{demand}_seed*_{router}.json`` inside ``raw_dir``.
    If ``router_b`` is None, picks the seed with highest ``sumo_trapped_pct`` for ``router_a``.
    """
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        raise FileNotFoundError(f"Task 8 raw records directory not found: {raw_path}")

    def _load_by_seed(router: str) -> dict[int, dict[str, Any]]:
        out: dict[int, dict[str, Any]] = {}
        pat = re.compile(rf"^result_demand{int(demand)}_seed(\d+)_{re.escape(router)}\.json$")
        for p in sorted(raw_path.glob(f"result_demand{int(demand)}_seed*_{router}.json")):
            m = pat.match(p.name)
            if not m:
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                s_idx = int(data.get("seed_index", m.group(1)))
                out[s_idx] = data
            except Exception:
                continue
        return out

    recs_a = _load_by_seed(router_a)
    if not recs_a:
        raise FileNotFoundError(
            f"No records found for demand={demand}, router='{router_a}' in {raw_path}"
        )

    candidates: list[dict[str, Any]] = []
    if router_b is not None:
        recs_b = _load_by_seed(router_b)
        common_seeds = sorted(set(recs_a.keys()) & set(recs_b.keys()))
        if not common_seeds:
            raise FileNotFoundError(
                f"No common seeds found for demand={demand}, routers=('{router_a}', '{router_b}') in {raw_path}"
            )
        for s in common_seeds:
            ta = float(recs_a[s].get("sumo_trapped_pct", 0.0))
            tb = float(recs_b[s].get("sumo_trapped_pct", 0.0))
            sa = float(recs_a[s].get("sumo_safe_pct", 0.0))
            sb = float(recs_b[s].get("sumo_safe_pct", 0.0))
            candidates.append({
                "seed_index": s,
                "trapped_a": ta,
                "trapped_b": tb,
                "safe_a": sa,
                "safe_b": sb,
                "abs_diff_trapped_pp": abs(ta - tb),
            })
        best = max(candidates, key=lambda c: (c["abs_diff_trapped_pp"], -c["seed_index"]))
    else:
        for s in sorted(recs_a.keys()):
            ta = float(recs_a[s].get("sumo_trapped_pct", 0.0))
            sa = float(recs_a[s].get("sumo_safe_pct", 0.0))
            candidates.append({
                "seed_index": s,
                "trapped_a": ta,
                "trapped_b": None,
                "safe_a": sa,
                "safe_b": None,
                "abs_diff_trapped_pp": ta,
            })
        best = max(candidates, key=lambda c: (c["abs_diff_trapped_pp"], -c["seed_index"]))

    return int(best["seed_index"]), {
        "demand": int(demand),
        "router_a": router_a,
        "router_b": router_b,
        "best": best,
        "candidates": candidates,
    }


# ---------------------------------------------------------------------------
# Flood polygon geometry builder
# ---------------------------------------------------------------------------

@dataclass
class FloodEdgePolygon:
    """Closed polygon metadata for one floodable SUMO edge."""

    edge_id: str
    length_m: float
    flood_time_s: float
    ramp_start_s: float
    shape: list[tuple[float, float]]
    flood_color: tuple[int, int, int, int] = FLOOD_COLOR_RGBA
    ramp_color: tuple[int, int, int, int] = RAMP_COLOR_RGBA
    layer: int = DEFAULT_FLOOD_LAYER


def edge_shape_to_closed_polygon(
    shape: Sequence[tuple[float, float]],
    half_width_m: float = 4.5,
) -> list[tuple[float, float]]:
    """Build a closed buffered polygon around a polyline edge shape.

    Returns a closed ring ``[(x0, y0), ..., (x0, y0)]`` with at least 5 vertices.
    """
    pts = [(float(x), float(y)) for x, y in shape]
    # Remove duplicate consecutive points
    cleaned: list[tuple[float, float]] = []
    for p in pts:
        if not cleaned or math.hypot(p[0] - cleaned[-1][0], p[1] - cleaned[-1][1]) > 1e-6:
            cleaned.append(p)

    if not cleaned:
        return [
            (-half_width_m, -half_width_m),
            (half_width_m, -half_width_m),
            (half_width_m, half_width_m),
            (-half_width_m, half_width_m),
            (-half_width_m, -half_width_m),
        ]

    if len(cleaned) == 1:
        cx, cy = cleaned[0]
        return [
            (cx - half_width_m, cy - half_width_m),
            (cx + half_width_m, cy - half_width_m),
            (cx + half_width_m, cy + half_width_m),
            (cx - half_width_m, cy + half_width_m),
            (cx - half_width_m, cy - half_width_m),
        ]

    seg_normals: list[tuple[float, float]] = []
    for i in range(len(cleaned) - 1):
        dx = cleaned[i + 1][0] - cleaned[i][0]
        dy = cleaned[i + 1][1] - cleaned[i][1]
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-9:
            seg_normals.append((0.0, 1.0))
        else:
            seg_normals.append((-dy / seg_len, dx / seg_len))

    left_pts: list[tuple[float, float]] = []
    right_pts: list[tuple[float, float]] = []
    for i, (px, py) in enumerate(cleaned):
        if i == 0:
            nx, ny = seg_normals[0]
        elif i == len(cleaned) - 1:
            nx, ny = seg_normals[-1]
        else:
            nx = seg_normals[i - 1][0] + seg_normals[i][0]
            ny = seg_normals[i - 1][1] + seg_normals[i][1]
            norm_len = math.hypot(nx, ny)
            if norm_len < 1e-9:
                nx, ny = seg_normals[i]
            else:
                nx, ny = nx / norm_len, ny / norm_len
        left_pts.append((px + nx * half_width_m, py + ny * half_width_m))
        right_pts.append((px - nx * half_width_m, py - ny * half_width_m))

    ring = left_pts + right_pts[::-1]
    ring.append(ring[0])
    return ring


def build_edge_flood_polygons(
    net_path: str | Path,
    flood_times_by_sumo_edge: dict[str, float],
    ramp_s: float = 180.0,
    flood_color: tuple[int, int, int, int] = FLOOD_COLOR_RGBA,
    ramp_color: tuple[int, int, int, int] = RAMP_COLOR_RGBA,
    layer: int = DEFAULT_FLOOD_LAYER,
    half_width_pad_m: float = 5.5,
) -> tuple[list[FloodEdgePolygon], float]:
    """Construct closed polygons for all floodable edges in a SUMO network.

    Returns ``(polygons, total_network_length_m)``.
    """
    net_data = SumoNetCache.get(net_path)
    net = net_data["net"]

    polygons: list[FloodEdgePolygon] = []
    total_len_m = 0.0

    for edge in net.getEdges(withInternal=False):
        eid = edge.getID()
        length_m = float(edge.getLength())
        total_len_m += length_m

        ft = flood_times_by_sumo_edge.get(eid, math.inf)
        if not math.isfinite(ft):
            continue

        lanes = edge.getLanes() if hasattr(edge, "getLanes") else []
        road_width = sum(float(ln.getWidth()) for ln in lanes) if lanes else 3.2
        half_w = max(4.0, 0.5 * road_width + half_width_pad_m)

        raw_shape = edge.getShape()
        poly_shape = edge_shape_to_closed_polygon(raw_shape, half_width_m=half_w)

        polygons.append(
            FloodEdgePolygon(
                edge_id=eid,
                length_m=length_m,
                flood_time_s=float(ft),
                ramp_start_s=max(0.0, float(ft) - float(ramp_s)),
                shape=poly_shape,
                flood_color=flood_color,
                ramp_color=ramp_color,
                layer=int(layer),
            )
        )

    return polygons, total_len_m


# ---------------------------------------------------------------------------
# GUI settings & red-X POI icon helpers
# ---------------------------------------------------------------------------

def get_network_bbox(net_path: str | Path) -> tuple[float, float, float, float]:
    """Return ``(xmin, ymin, xmax, ymax)`` for the SUMO network."""
    net = SumoNetCache.get(net_path)["net"]
    (xmin, ymin), (xmax, ymax) = net.getBBoxXY()
    return float(xmin), float(ymin), float(xmax), float(ymax)


def write_gui_settings_file(
    out_path: str | Path,
    net_path: str | Path,
    delay_ms: int = 40,
) -> Path:
    """Write SUMO GUI viewsettings XML with speed-colored vehicles and clean grey map."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    xmin, ymin, xmax, ymax = get_network_bbox(net_path)
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)

    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<viewsettings>
    <scheme name="custom_1">
        <opengl antialiase="1" dither="0"/>
        <background backgroundColor="255,255,255" showGrid="0"/>
        <edges laneEdgeMode="0" scaleMode="0" laneShowBorders="0" showBikeMarkings="0" showLinkDecals="0" showLinkRules="0" showRails="0" hideConnectors="1" widthExaggeration="1.80" minSize="0.00" showDirection="0" showSublanes="0" spreadSuperposed="0" edgeName_show="0" internalEdgeName_show="0" cwaEdgeName_show="0" streetName_show="0">
            <colorScheme name="uniform">
                <entry color="150,155,165" name="road"/>
                <entry color="150,155,165" name="sidewalk"/>
                <entry color="150,155,165" name="bike lane"/>
                <entry color="0,0,0,0" name="green verge"/>
                <entry color="150,200,200" name="waterway"/>
                <entry color="150,155,165" name="no passenger"/>
                <entry color="200,60,60" name="closed"/>
                <entry color="150,155,165" name="connector"/>
            </colorScheme>
        </edges>
        <vehicles vehicleMode="8" vehicleQuality="2" vehicle_minSize="1.00" vehicle_exaggeration="0.45" vehicle_constantSize="1" showBlinker="0" vehicleName_show="0">
            <colorScheme name="given vehicle/type/route color"><entry color="yellow"/></colorScheme>
            <colorScheme name="uniform"><entry color="yellow"/></colorScheme>
            <colorScheme name="given/assigned vehicle color"><entry color="yellow"/></colorScheme>
            <colorScheme name="given/assigned type color"><entry color="yellow"/></colorScheme>
            <colorScheme name="given/assigned route color"><entry color="yellow"/></colorScheme>
            <colorScheme name="depart position as HSV"><entry color="yellow"/></colorScheme>
            <colorScheme name="arrival position as HSV"><entry color="yellow"/></colorScheme>
            <colorScheme name="direction/distance as HSV"><entry color="yellow"/></colorScheme>
            <colorScheme name="by speed" interpolated="1">
                <entry color="220,20,20" threshold="0.00"/>
                <entry color="245,135,0" threshold="2.00"/>
                <entry color="225,200,15" threshold="3.50"/>
                <entry color="15,175,55" threshold="5.00"/>
            </colorScheme>
        </vehicles>
        <junctions junctionMode="0" drawLinkTLIndex="0" drawLinkJunctionIndex="0" showLane2Lane="0" junctionName_show="0" internalJunctionName_show="0" junctionSize="1.00" showCrossingsAndWalkingareas="0" drawShape="1">
            <colorScheme name="uniform">
                <entry color="150,155,165"/>
            </colorScheme>
        </junctions>
        <pois poi_minSize="0.00" poi_exaggeration="1.00" poi_constantSize="0" poiName_show="0" poiType_show="1" poiType_size="38.00" poiType_color="0,120,0" poiType_constantSize="1"/>
        <polys poly_minSize="0.00" poly_exaggeration="1.00" poly_constantSize="0" polyName_show="0" polyType_show="0"/>
        <legend showSizeLegend="0" showColorLegend="0"/>
    </scheme>
    <viewport x="{cx:.2f}" y="{cy:.2f}" zoom="100.00"/>
    <delay value="{int(delay_ms)}"/>
</viewsettings>
"""
    out.write_text(xml, encoding="utf-8")
    return out


def create_red_x_icon(out_path: str | Path, size: int = 64) -> Path:
    """Render a transparent red X PNG icon for trapped-vehicle POIs."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    pad = max(3, size // 8)
    stroke = max(3, size // 6)
    draw.line([(pad, pad), (size - pad, size - pad)], fill=TRAPPED_COLOR_RGBA, width=stroke)
    draw.line([(size - pad, pad), (pad, size - pad)], fill=TRAPPED_COLOR_RGBA, width=stroke)
    im.save(p)
    return p


# ---------------------------------------------------------------------------
# HUD Tracker
# ---------------------------------------------------------------------------

def format_mmss(seconds: float) -> str:
    """Format simulation seconds as ``MM:SS``."""
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


@dataclass
class HudSnapshot:
    """Per-frame HUD numbers for one router."""

    t_now_s: float
    time_str: str
    router_name: str
    moving: int
    arrived: int
    trapped: int
    pct_road_flooded: float
    mean_waiting_s: float
    total_agents: int = 0


def format_hud_line(snap: HudSnapshot) -> str:
    """Format a compact single-line HUD string for console logs."""
    return (
        f"[{snap.time_str}] {snap.router_name:<18} | "
        f"moving={snap.moving:4d} arrived={snap.arrived:4d} trapped={snap.trapped:4d} | "
        f"flooded={snap.pct_road_flooded:5.1f}% | mean_wait={snap.mean_waiting_s:5.1f}s"
    )


class DemoHudTracker:
    """Computes live HUD metrics from per-step TraCI subscription snapshots."""

    def __init__(
        self,
        router_name: str,
        total_agents: int,
        at_exit_count: int,
        flood_polygons: Sequence[FloodEdgePolygon],
        total_network_length_m: float,
        step_length_s: float = 1.0,
    ) -> None:
        self.router_name = router_name
        self.total_agents = int(total_agents)
        self.at_exit_count = int(at_exit_count)
        self.total_network_length_m = float(total_network_length_m)
        self.step_length_s = float(step_length_s)

        self._flood_sorted = sorted(flood_polygons, key=lambda p: p.flood_time_s)
        self._flood_idx = 0
        self._flooded_len_m = 0.0

        self.arrived_count = int(at_exit_count)
        self.trapped_count = 0
        self.cum_wait_by_veh: dict[str, float] = {}
        self.last_snapshot = HudSnapshot(
            t_now_s=0.0,
            time_str="00:00",
            router_name=router_name,
            moving=0,
            arrived=self.arrived_count,
            trapped=0,
            pct_road_flooded=0.0,
            mean_waiting_s=0.0,
            total_agents=self.total_agents,
        )

    def update(
        self,
        t_now: float,
        departed_ids: Sequence[str],
        arrived_ids: Sequence[str],
        trapped_count_step: int,
        sub_results: dict[str, dict[int, Any]],
    ) -> HudSnapshot:
        """Advance HUD statistics using one step of TraCI events and subscriptions."""
        for vid in departed_ids:
            if vid not in self.cum_wait_by_veh:
                self.cum_wait_by_veh[vid] = 0.0

        self.arrived_count += len(arrived_ids)
        self.trapped_count += int(trapped_count_step)

        for vid, vals in sub_results.items():
            if vid not in self.cum_wait_by_veh:
                self.cum_wait_by_veh[vid] = 0.0
            speed = vals.get(tc.VAR_SPEED)
            if speed is not None and float(speed) < 0.1:
                self.cum_wait_by_veh[vid] += self.step_length_s

        while (
            self._flood_idx < len(self._flood_sorted)
            and self._flood_sorted[self._flood_idx].flood_time_s <= t_now
        ):
            self._flooded_len_m += self._flood_sorted[self._flood_idx].length_m
            self._flood_idx += 1

        pct_flooded = (
            100.0 * self._flooded_len_m / self.total_network_length_m
            if self.total_network_length_m > 0
            else 0.0
        )
        mean_wait = (
            sum(self.cum_wait_by_veh.values()) / len(self.cum_wait_by_veh)
            if self.cum_wait_by_veh
            else 0.0
        )

        snap = HudSnapshot(
            t_now_s=float(t_now),
            time_str=format_mmss(t_now),
            router_name=self.router_name,
            moving=len(sub_results),
            arrived=self.arrived_count,
            trapped=self.trapped_count,
            pct_road_flooded=pct_flooded,
            mean_waiting_s=mean_wait,
            total_agents=self.total_agents,
        )
        self.last_snapshot = snap
        return snap


# ---------------------------------------------------------------------------
# Overlay Manager (Flood polygons, Exit POIs, 30s Trapped-X POIs)
# ---------------------------------------------------------------------------

class DemoOverlayManager:
    """Manages SUMO visual overlays via TraCI without querying vehicles."""

    def __init__(
        self,
        net_path: str | Path,
        exits: Sequence[int | str],
        flood_polygons: Sequence[FloodEdgePolygon],
        red_x_icon_path: str | Path = "",
        show_ramp: bool = True,
        trapped_ttl_s: float = TRAPPED_POI_TTL_S,
        view_pad_m: float = 120.0,
    ) -> None:
        self.net_path = net_path
        self.exits = list(exits)
        self.show_ramp = show_ramp
        self.red_x_icon_path = str(red_x_icon_path) if red_x_icon_path else ""
        self.trapped_ttl_s = float(trapped_ttl_s)
        self.view_pad_m = float(view_pad_m)

        self._net = SumoNetCache.get(net_path)["net"]
        self._ramp_sorted = sorted(flood_polygons, key=lambda p: p.ramp_start_s)
        self._flood_sorted = sorted(flood_polygons, key=lambda p: p.flood_time_s)
        self._ramp_idx = 0
        self._flood_idx = 0
        self._added_poly_ids: set[str] = set()
        self._active_trapped_pois: list[tuple[float, str]] = []
        self._trapped_seq = 0

    def on_start(self, conn: Any, is_gui: bool = False) -> None:
        """Fit GUI viewport to network bbox and add green EXIT POIs."""
        if is_gui:
            xmin, ymin, xmax, ymax = get_network_bbox(self.net_path)
            try:
                conn.gui.setBoundary(
                    "View #0",
                    xmin - self.view_pad_m,
                    ymin - self.view_pad_m,
                    xmax + self.view_pad_m,
                    ymax + self.view_pad_m,
                )
            except Exception:
                pass

        for i, ex in enumerate(self.exits):
            node_id = str(ex)
            try:
                node_obj = self._net.getNode(node_id)
                x, y = node_obj.getCoord()
            except Exception:
                continue
            try:
                conn.poi.add(
                    f"exit_{i}_{node_id}",
                    float(x),
                    float(y),
                    EXIT_COLOR_RGBA,
                    poiType="EXIT",
                    layer=DEFAULT_EXIT_LAYER,
                    width=48.0,
                    height=48.0,
                )
            except Exception:
                pass

    def _edge_midpoint(self, road_id: str) -> tuple[float, float] | None:
        try:
            edge = self._net.getEdge(road_id)
            shape = edge.getShape()
            if shape:
                mid = shape[len(shape) // 2]
                return float(mid[0]), float(mid[1])
        except Exception:
            pass
        return None

    def update(self, conn: Any, t_now: float, trapped_events: Sequence[tuple[str, int, str, dict[int, Any]]]) -> None:
        """Update ramp/flood polygons and add/expire red-X trapped POIs."""
        # 1. Amber ramp polygons (edges within ramp window before closure)
        if self.show_ramp:
            while (
                self._ramp_idx < len(self._ramp_sorted)
                and self._ramp_sorted[self._ramp_idx].ramp_start_s <= t_now
            ):
                p = self._ramp_sorted[self._ramp_idx]
                self._ramp_idx += 1
                if p.flood_time_s <= t_now:
                    continue  # will be added directly as flooded below
                poly_id = f"flood_{p.edge_id}"
                if poly_id not in self._added_poly_ids:
                    conn.polygon.add(
                        poly_id,
                        p.shape,
                        p.ramp_color,
                        fill=True,
                        polygonType="flood_ramp",
                        layer=p.layer,
                    )
                    self._added_poly_ids.add(poly_id)

        # 2. Red closed-flood polygons
        while (
            self._flood_idx < len(self._flood_sorted)
            and self._flood_sorted[self._flood_idx].flood_time_s <= t_now
        ):
            p = self._flood_sorted[self._flood_idx]
            self._flood_idx += 1
            poly_id = f"flood_{p.edge_id}"
            if poly_id in self._added_poly_ids:
                conn.polygon.setColor(poly_id, p.flood_color)
            else:
                conn.polygon.add(
                    poly_id,
                    p.shape,
                    p.flood_color,
                    fill=True,
                    polygonType="flood_closed",
                    layer=p.layer,
                )
                self._added_poly_ids.add(poly_id)

        # 3. Expire old trapped POIs
        still_active: list[tuple[float, str]] = []
        for expiry_t, poi_id in self._active_trapped_pois:
            if expiry_t <= t_now:
                try:
                    conn.poi.remove(poi_id, layer=DEFAULT_TRAPPED_LAYER)
                except Exception:
                    pass
            else:
                still_active.append((expiry_t, poi_id))
        self._active_trapped_pois = still_active

        # 4. Add red-X POI for newly trapped vehicles
        for _vid, aid, road_id, last_vals in trapped_events:
            pos = last_vals.get(tc.VAR_POSITION)
            if pos is None:
                pos = self._edge_midpoint(road_id)
            if pos is None:
                continue
            self._trapped_seq += 1
            poi_id = f"trap_{aid}_{self._trapped_seq}"
            try:
                conn.poi.add(
                    poi_id,
                    float(pos[0]),
                    float(pos[1]),
                    TRAPPED_COLOR_RGBA,
                    poiType="",
                    layer=DEFAULT_TRAPPED_LAYER,
                    imgFile=self.red_x_icon_path,
                    width=55.0,
                    height=55.0,
                )
                self._active_trapped_pois.append((t_now + self.trapped_ttl_s, poi_id))
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Frame Stitching, Summary Card, Video & GIF Export
# ---------------------------------------------------------------------------

def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    font: Any,
    fill: tuple[int, int, int],
) -> None:
    x0, y0, x1, y1 = box
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = x0 + max(0, (x1 - x0 - tw) // 2)
    ty = y0 + max(0, (y1 - y0 - th) // 2)
    draw.text((tx, ty), text, fill=fill, font=font)


def _draw_hud_block(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    hud: HudSnapshot,
    font: Any,
) -> None:
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1, y1], fill=(245, 247, 250))
    draw.line([(x0, y0), (x1, y0)], fill=(210, 215, 222), width=2)
    line1 = (
        f"Moving: {hud.moving}   |   Safe (Arrived): {hud.arrived}   |   Trapped: {hud.trapped}"
    )
    line2 = (
        f"Road Flooded: {hud.pct_road_flooded:.1f}%   |   Mean Wait: {hud.mean_waiting_s:.1f} s"
    )
    mid_y = (y0 + y1) // 2
    _draw_centered_text(draw, (x0, y0 + 4, x1, mid_y), line1, font, (25, 30, 38))
    _draw_centered_text(draw, (x0, mid_y, x1, y1 - 4), line2, font, (55, 65, 81))


def compose_side_by_side_frame(
    img_left: Image.Image,
    hud_left: HudSnapshot,
    img_right: Image.Image | None = None,
    hud_right: HudSnapshot | None = None,
    t_now_s: float = 0.0,
) -> Image.Image:
    """Compose 1 or 2 router screenshots with header timestamp, titles, and HUD bars."""
    left_rgb = img_left.convert("RGB")
    pane_w, pane_h = left_rgb.size

    if img_right is not None and hud_right is not None:
        right_rgb = img_right.convert("RGB")
        if right_rgb.size != (pane_w, pane_h):
            right_rgb = right_rgb.resize((pane_w, pane_h), Image.Resampling.LANCZOS)
        total_w = 2 * pane_w + PANE_GAP
    else:
        right_rgb = None
        total_w = pane_w + (pane_w % 2)  # keep even width for H.264

    total_h = HEADER_HEIGHT + TITLE_HEIGHT + pane_h + HUD_HEIGHT
    if total_h % 2 == 1:
        total_h += 1

    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    font_header = _load_font(26)
    font_title = _load_font(22)
    font_hud = _load_font(19)

    # Top shared header bar
    draw.rectangle([0, 0, total_w, HEADER_HEIGHT], fill=(24, 34, 48))
    time_label = format_mmss(t_now_s)
    header_text = f"Kolkata Flood Evacuation (SUMO)   |   Simulated Time: {time_label}"
    _draw_centered_text(draw, (0, 0, total_w, HEADER_HEIGHT), header_text, font_header, (255, 255, 255))

    y_title0 = HEADER_HEIGHT
    y_title1 = HEADER_HEIGHT + TITLE_HEIGHT
    y_pane0 = y_title1
    y_pane1 = y_pane0 + pane_h
    y_hud1 = total_h

    # Left router pane
    draw.rectangle([0, y_title0, pane_w, y_title1], fill=(235, 240, 247))
    _draw_centered_text(
        draw,
        (0, y_title0, pane_w, y_title1),
        f"Router: {hud_left.router_name}",
        font_title,
        (20, 40, 75),
    )
    canvas.paste(left_rgb, (0, y_pane0))
    _draw_hud_block(draw, (0, y_pane1, pane_w, y_hud1), hud_left, font_hud)

    # Right router pane (if 2 routers)
    if right_rgb is not None and hud_right is not None:
        rx0 = pane_w + PANE_GAP
        rx1 = rx0 + pane_w
        draw.rectangle([pane_w, y_title0, rx0, total_h], fill=(200, 205, 214))
        draw.rectangle([rx0, y_title0, rx1, y_title1], fill=(235, 245, 238))
        _draw_centered_text(
            draw,
            (rx0, y_title0, rx1, y_title1),
            f"Router: {hud_right.router_name}",
            font_title,
            (20, 75, 45),
        )
        canvas.paste(right_rgb, (rx0, y_pane0))
        _draw_hud_block(draw, (rx0, y_pane1, rx1, y_hud1), hud_right, font_hud)

    return canvas


def compose_summary_image(
    hud_left: HudSnapshot,
    hud_right: HudSnapshot | None,
    demand: int,
    seed_index: int,
    out_path: str | Path,
) -> Path:
    """Save a clean end-of-run summary comparison PNG for presentation slides."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    w, h = 1280, 620
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    font_h1 = _load_font(30)
    font_h2 = _load_font(24)
    font_row = _load_font(22)

    draw.rectangle([0, 0, w, 90], fill=(24, 34, 48))
    _draw_centered_text(
        draw,
        (0, 0, w, 90),
        f"Evacuation Summary (Demand={demand}, Seed={seed_index}, End Time={hud_left.time_str})",
        font_h1,
        (255, 255, 255),
    )

    cards = [hud_left] + ([hud_right] if hud_right is not None else [])
    n_cards = len(cards)
    margin = 40
    card_w = (w - (n_cards + 1) * margin) // n_cards
    y0, y1 = 130, 560

    for idx, hud in enumerate(cards):
        cx0 = margin + idx * (card_w + margin)
        cx1 = cx0 + card_w
        accent = (34, 92, 168) if idx == 0 else (28, 130, 78)
        draw.rectangle([cx0, y0, cx1, y1], fill=(247, 249, 252), outline=accent, width=3)
        draw.rectangle([cx0, y0, cx1, y0 + 60], fill=accent)
        _draw_centered_text(draw, (cx0, y0, cx1, y0 + 60), hud.router_name, font_h2, (255, 255, 255))

        n_tot = max(1, hud.total_agents)
        safe_pct = 100.0 * hud.arrived / n_tot
        trap_pct = 100.0 * hud.trapped / n_tot
        lines = [
            f"Safe (Arrived):   {hud.arrived} / {n_tot} ({safe_pct:.1f}%)",
            f"Trapped by Flood: {hud.trapped} / {n_tot} ({trap_pct:.1f}%)",
            f"Still Moving:     {hud.moving}",
            f"Mean Waiting:     {hud.mean_waiting_s:.1f} s",
            f"Network Flooded:  {hud.pct_road_flooded:.1f}%",
        ]
        for li, text in enumerate(lines):
            ty = y0 + 95 + li * 66
            draw.text((cx0 + 36, ty), text, fill=(30, 35, 45), font=font_row)

    img.save(out)
    return out


def export_gif(frames: Sequence[Image.Image], out_path: str | Path, max_width: int = 800, fps: int = 8) -> Path:
    """Write a resized GIF animation from composed frames."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("No frames provided to export_gif")

    resized: list[Image.Image] = []
    for fr in frames:
        w, h = fr.size
        if w > max_width:
            new_h = max(2, int(round(h * (max_width / w))))
            resized.append(fr.resize((max_width, new_h), Image.Resampling.LANCZOS))
        else:
            resized.append(fr)

    duration_ms = max(20, int(round(1000.0 / max(1, fps))))
    resized[0].save(
        out,
        save_all=True,
        append_images=resized[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return out


class Mp4StreamWriter:
    """Context manager wrapping ``imageio`` H.264 MP4 frame writing."""

    def __init__(self, out_path: str | Path, fps: int = 12) -> None:
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = int(fps)
        self._writer = imageio.get_writer(
            str(self.out_path),
            fps=self.fps,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=1,
        )

    def append(self, frame: Image.Image) -> None:
        self._writer.append_data(np.asarray(frame.convert("RGB")))

    def close(self) -> None:
        self._writer.close()

    def __enter__(self) -> "Mp4StreamWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
