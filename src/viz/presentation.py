"""Simple, clean college-presentation HTML viewer extracted from benchmark data.

Reads the existing benchmark payload without modifying any routes, timings, or
outcomes, and packages a light-themed, non-technical side-by-side comparison
between ``static`` ("Without coordination (fixed routes)") and
``coordinated_online`` ("Our router").
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any


def extract_benchmark_payload(benchmark_html_path: str | Path) -> dict[str, Any]:
    """Extract the embedded JSON payload from ``evacuation_map_benchmark.html``."""
    html_text = Path(benchmark_html_path).read_text(encoding="utf-8")
    match = re.search(r"const DATA = (\{.*?\});\r?\n", html_text, re.S)
    if match is None:
        match = re.search(r"const DATA = (\{.*?\});", html_text)
    if match is None:
        raise ValueError(f"Could not find embedded 'const DATA = ...' in {benchmark_html_path}")
    return json.loads(match.group(1))


def compute_router_summary(router_data: dict[str, Any]) -> dict[str, Any]:
    """Compute exact final survival, breakdown, and wait stats from router data."""
    agents = router_data["agents"]
    n_total = len(agents)
    n_safe = sum(1 for a in agents if a["status"] in ("safe", "at_exit"))
    n_no_route = sum(1 for a in agents if a["status"] == "no_route")
    n_trapped_en_route = sum(1 for a in agents if a["status"] == "trapped")
    n_did_not = n_no_route + n_trapped_en_route
    mean_wait_s = sum(float(a["total_wait_s"]) for a in agents) / max(1, n_total)
    mobile_ends = [float(a["end_s"]) for a in agents if a["status"] in ("safe", "trapped")]
    last_active_s = max(mobile_ends) if mobile_ends else 0.0
    return {
        "n_total": n_total,
        "n_safe": n_safe,
        "pct_safe": round(100.0 * n_safe / max(1, n_total), 1),
        "n_did_not": n_did_not,
        "pct_did_not": round(100.0 * n_did_not / max(1, n_total), 1),
        "n_no_route": n_no_route,
        "n_trapped_en_route": n_trapped_en_route,
        "mean_wait_s": round(mean_wait_s, 1),
        "last_active_s": last_active_s,
    }


_PRESENTATION_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Flood Evacuation: Tollygunge, 2,000 vehicles</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<style>
  :root {
    --bg: #f1f5f9;
    --surface: #ffffff;
    --border: #cbd5e1;
    --text: #0f172a;
    --muted: #475569;
    --accent: #0284c7;
    --safe: #047857;
    --unsafe: #be123c;
    --wait: #1e293b;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    width: 100%; height: 100%;
    background: var(--bg);
    color: var(--text);
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }

  /* Header bar */
  .topbar {
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 10px 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 18px;
    flex-shrink: 0;
  }
  .title {
    font-size: 20px;
    font-weight: 800;
    color: var(--text);
    letter-spacing: -0.2px;
    white-space: nowrap;
  }
  .controls {
    display: flex;
    align-items: center;
    gap: 10px;
    flex: 1;
    max-width: 560px;
  }
  button {
    border: 1px solid var(--border);
    background: #ffffff;
    color: var(--text);
    font-size: 14px;
    font-weight: 600;
    padding: 7px 16px;
    border-radius: 8px;
    cursor: pointer;
    transition: background 0.15s, border-color 0.15s;
    white-space: nowrap;
  }
  button:hover { border-color: var(--accent); background: #f8fafc; }
  button.primary {
    background: #0284c7;
    border-color: #0284c7;
    color: #ffffff;
    min-width: 86px;
  }
  button.primary:hover { background: #0369a1; }
  button.rec-btn {
    border-color: #e11d48;
    color: #be123c;
    background: #fff1f2;
  }
  button.rec-btn:hover { background: #ffe4e6; border-color: #be123c; }
  button.rec-btn.recording {
    background: #dc2626;
    border-color: #dc2626;
    color: #ffffff;
    animation: recPulse 1.1s infinite;
  }
  @keyframes recPulse {
    0%, 100% { box-shadow: 0 0 0 0 rgba(220, 38, 38, 0.45); }
    50% { box-shadow: 0 0 0 6px rgba(220, 38, 38, 0); }
  }
  .clock-wrap {
    display: flex;
    align-items: center;
    gap: 10px;
    flex: 1;
  }
  .clock {
    font-size: 18px;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
    color: var(--accent);
    min-width: 58px;
    text-align: center;
  }
  .progress-track {
    flex: 1;
    height: 8px;
    background: #e2e8f0;
    border-radius: 999px;
    overflow: hidden;
  }
  .progress-fill {
    height: 100%;
    width: 0%;
    background: linear-gradient(90deg, #0284c7, #0ea5e9);
    border-radius: 999px;
  }

  /* Two side-by-side panels */
  .panels {
    flex: 1;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    padding: 12px 16px 8px 16px;
    min-height: 0;
  }
  .panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    min-height: 0;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
  }
  .panel-header {
    padding: 10px 16px 12px 16px;
    border-bottom: 1px solid #e2e8f0;
    background: #ffffff;
    flex-shrink: 0;
  }
  .panel-title-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 8px;
  }
  .panel-title {
    font-size: 16px;
    font-weight: 800;
    color: var(--text);
  }
  .status-pill {
    font-size: 11px;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 999px;
    background: #e0f2fe;
    color: #0369a1;
    text-transform: uppercase;
    letter-spacing: 0.4px;
  }
  .status-pill.done {
    background: #dcfce7;
    color: #047857;
  }

  /* Three large KPIs above each map */
  .kpi-row {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 10px;
  }
  .kpi-box {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 6px 10px;
  }
  .kpi-label {
    font-size: 11px;
    font-weight: 700;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.3px;
  }
  .kpi-val {
    font-size: 26px;
    font-weight: 800;
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
    margin-top: 2px;
  }
  .kpi-sub {
    font-size: 12px;
    font-weight: 600;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .v-safe { color: var(--safe); }
  .v-unsafe { color: var(--unsafe); }
  .v-wait { color: var(--wait); }

  /* Map + Canvas */
  .map-wrap {
    flex: 1;
    position: relative;
    min-height: 0;
    background: #f8fafc;
  }
  .map-div { width: 100%; height: 100%; background: #f8fafc; }
  .overlay-canvas {
    position: absolute;
    inset: 0;
    width: 100%; height: 100%;
    pointer-events: none;
    z-index: 450;
  }

  /* Simple 4-item footer legend */
  .legend-bar {
    background: var(--surface);
    border-top: 1px solid var(--border);
    padding: 8px 20px;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 28px;
    flex-shrink: 0;
    font-size: 14px;
    font-weight: 600;
    color: var(--text);
  }
  .leg-item {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .leg-vehicle {
    width: 0; height: 0;
    border-top: 6px solid transparent;
    border-bottom: 6px solid transparent;
    border-left: 13px solid #059669;
    filter: drop-shadow(0 0 1px #064e3b);
  }
  .leg-jam {
    width: 22px; height: 8px;
    border-radius: 4px;
    background: #ea580c;
    box-shadow: 0 0 6px rgba(234, 88, 12, 0.7);
  }
  .leg-flood {
    width: 22px; height: 10px;
    border-radius: 3px;
    background: rgba(59, 130, 246, 0.45);
    border: 1px solid rgba(37, 99, 235, 0.7);
  }
  .leg-exit {
    width: 14px; height: 14px;
    border-radius: 50%;
    background: #059669;
    border: 2px solid #ffffff;
    box-shadow: 0 0 0 1.5px #059669;
  }

  /* End-of-evacuation comparison summary card */
  .summary-backdrop {
    position: fixed;
    inset: 0;
    background: rgba(15, 23, 42, 0.38);
    backdrop-filter: blur(3px);
    display: flex;
    align-items: center;
    justify-content: center;
    z-index: 1200;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.25s ease;
  }
  .summary-backdrop.visible {
    opacity: 1;
    pointer-events: auto;
  }
  .summary-card {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 16px;
    width: min(680px, 92vw);
    padding: 24px 28px;
    box-shadow: 0 24px 48px rgba(15, 23, 42, 0.22);
  }
  .summary-card h2 {
    margin: 0 0 4px 0;
    font-size: 22px;
    color: var(--text);
  }
  .summary-card p {
    margin: 0 0 18px 0;
    color: var(--muted);
    font-size: 14px;
  }
  .comp-table {
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 18px;
  }
  .comp-table th, .comp-table td {
    padding: 11px 12px;
    border-bottom: 1px solid #e2e8f0;
    text-align: left;
    font-size: 15px;
  }
  .comp-table th {
    font-size: 12px;
    text-transform: uppercase;
    color: var(--muted);
    letter-spacing: 0.4px;
    background: #f8fafc;
  }
  .comp-table td.num {
    font-weight: 800;
    font-variant-numeric: tabular-nums;
    font-size: 17px;
  }
  .summary-actions {
    display: flex;
    justify-content: flex-end;
    gap: 10px;
  }
</style>
</head>
<body>

<div class="topbar">
  <div class="title">Flood Evacuation: Tollygunge, 2,000 vehicles</div>
  <div class="controls">
    <button id="btnPlay" class="primary">Pause</button>
    <button id="btnRestart">Restart</button>
    <button id="btnRecord" class="rec-btn" title="Record the full run from 00:00 and download video">Record Video</button>
    <div class="clock-wrap">
      <div class="clock" id="clockEl">00:00</div>
      <div class="progress-track"><div class="progress-fill" id="progressFill"></div></div>
    </div>
  </div>
</div>

<div class="panels">
  <div class="panel">
    <div class="panel-header">
      <div class="panel-title-row">
        <div class="panel-title">Without coordination (fixed routes)</div>
        <div class="status-pill" id="statusLeft">Evacuating</div>
      </div>
      <div class="kpi-row">
        <div class="kpi-box">
          <div class="kpi-label">Got out</div>
          <div class="kpi-val v-safe" id="leftSafePct">0.0%</div>
          <div class="kpi-sub" id="leftSafeSub">0 / 2,000</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Did not get out</div>
          <div class="kpi-val v-unsafe" id="leftUnsafePct">0.0%</div>
          <div class="kpi-sub" id="leftUnsafeSub">0 / 2,000</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Average wait in queue</div>
          <div class="kpi-val v-wait" id="leftWait">0.0 s</div>
          <div class="kpi-sub" id="leftWaitSub">per vehicle so far</div>
        </div>
      </div>
    </div>
    <div class="map-wrap">
      <div class="map-div" id="mapLeft"></div>
      <canvas class="overlay-canvas" id="canvasLeft"></canvas>
    </div>
  </div>

  <div class="panel">
    <div class="panel-header">
      <div class="panel-title-row">
        <div class="panel-title">Our router</div>
        <div class="status-pill" id="statusRight">Evacuating</div>
      </div>
      <div class="kpi-row">
        <div class="kpi-box">
          <div class="kpi-label">Got out</div>
          <div class="kpi-val v-safe" id="rightSafePct">0.0%</div>
          <div class="kpi-sub" id="rightSafeSub">0 / 2,000</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Did not get out</div>
          <div class="kpi-val v-unsafe" id="rightUnsafePct">0.0%</div>
          <div class="kpi-sub" id="rightUnsafeSub">0 / 2,000</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Average wait in queue</div>
          <div class="kpi-val v-wait" id="rightWait">0.0 s</div>
          <div class="kpi-sub" id="rightWaitSub">per vehicle so far</div>
        </div>
      </div>
    </div>
    <div class="map-wrap">
      <div class="map-div" id="mapRight"></div>
      <canvas class="overlay-canvas" id="canvasRight"></canvas>
    </div>
  </div>
</div>

<div class="legend-bar">
  <div class="leg-item"><span class="leg-vehicle"></span> Vehicle</div>
  <div class="leg-item"><span class="leg-jam"></span> Traffic jam</div>
  <div class="leg-item"><span class="leg-flood"></span> Flooded road</div>
  <div class="leg-item"><span class="leg-exit"></span> Exit</div>
</div>

<div class="summary-backdrop" id="summaryModal">
  <div class="summary-card">
    <h2>Final Comparison — Evacuation Complete</h2>
    <p id="summarySubtitle">All 2,000 vehicles finished or stopped.</p>
    <table class="comp-table">
      <thead>
        <tr>
          <th>Outcome (2,000 vehicles)</th>
          <th>Without coordination (fixed routes)</th>
          <th>Our router</th>
        </tr>
      </thead>
      <tbody id="summaryBody"></tbody>
    </table>
    <div class="summary-actions">
      <button id="btnViewMaps">Inspect Maps</button>
      <button id="btnModalRestart" class="primary">Restart</button>
    </div>
  </div>
</div>

<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
const DATA = __PAYLOAD_JSON__;
const STOP_TIME_S = __STOP_TIME_S__;
const TARGET_DURATION_S = 50.0;

(function () {
  const meta = DATA.meta;
  const edges = DATA.edges;
  const exits = DATA.exits;
  const fGrid = DATA.flood_grid;
  const leftData = DATA.routers["static"];
  const rightData = DATA.routers["coordinated_online"];

  const edgeCumFrac = new Array(edges.length);
  for (let i = 0; i < edges.length; i++) {
    const pts = edges[i].pts;
    if (pts.length <= 2) {
      edgeCumFrac[i] = [0, 1];
      continue;
    }
    const segLen = new Array(pts.length - 1);
    let tot = 0;
    for (let j = 0; j < pts.length - 1; j++) {
      const dLat = pts[j + 1][0] - pts[j][0];
      const dLon = pts[j + 1][1] - pts[j][1];
      const l = Math.hypot(dLat, dLon);
      segLen[j] = l;
      tot += l;
    }
    const cum = [0];
    let acc = 0;
    for (let j = 0; j < segLen.length; j++) {
      acc += segLen[j];
      cum.push(tot > 0 ? acc / tot : (j + 1) / segLen.length);
    }
    cum[cum.length - 1] = 1.0;
    edgeCumFrac[i] = cum;
  }

  function evalEdgeLatLon(eIdx, frac) {
    const pts = edges[eIdx].pts;
    const cum = edgeCumFrac[eIdx];
    const f = Math.max(0, Math.min(1, frac));
    for (let j = 0; j < cum.length - 1; j++) {
      if (f <= cum[j + 1] || j === cum.length - 2) {
        const span = Math.max(1e-6, cum[j + 1] - cum[j]);
        const local = Math.max(0, Math.min(1, (f - cum[j]) / span));
        const p0 = pts[j], p1 = pts[j + 1];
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
      map.fitBounds(initBounds, { padding: [14, 14] });
      L.layerGroup([
        L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}", { maxZoom: 19, crossOrigin: "anonymous" }),
        L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}", { maxZoom: 19, crossOrigin: "anonymous" }),
      ]).addTo(map);
      return {
        isLeaflet: true,
        project(lat, lon) {
          const pt = map.latLngToContainerPoint([lat, lon]);
          return [pt.x, pt.y];
        },
        getZoom() { return map.getZoom(); },
        getCenter() { return map.getCenter(); },
        setView(c, z) { map.setView(c, z, { animate: false }); },
        onViewChange(cb) { map.on("move zoom viewreset resize", cb); },
      };
    }

    // Offline vector fallback if CDN is blocked
    let zoom = 14.0;
    let centerLat = initCenter[0];
    let centerLon = initCenter[1];
    const cosLat = Math.cos(centerLat * Math.PI / 180.0);
    const callbacks = [];
    const notify = () => callbacks.forEach(fn => fn());

    return {
      isLeaflet: false,
      project(lat, lon) {
        const w = el.clientWidth || 640;
        const h = el.clientHeight || 480;
        const scale = (256.0 * Math.pow(2, zoom)) / 360.0;
        return [
          w * 0.5 + (lon - centerLon) * cosLat * scale * 1.07,
          h * 0.5 - (lat - centerLat) * scale * 1.07,
        ];
      },
      getZoom() { return zoom; },
      getCenter() { return { lat: centerLat, lng: centerLon }; },
      setView(c, z) { centerLat = c.lat; centerLon = c.lng; zoom = z; notify(); },
      onViewChange(cb) { callbacks.push(cb); window.addEventListener("resize", cb); },
    };
  }

  const ctrlLeft = createMapController("mapLeft", meta.center, meta.bounds);
  const ctrlRight = createMapController("mapRight", meta.center, meta.bounds);

  let syncing = false;
  function syncMaps(src, dst) {
    src.onViewChange(() => {
      if (syncing) return;
      syncing = true;
      dst.setView(src.getCenter(), src.getZoom());
      syncing = false;
    });
  }
  syncMaps(ctrlLeft, ctrlRight);
  syncMaps(ctrlRight, ctrlLeft);

  // Soft transparent blue flood texture
  const gSize = fGrid.size;
  const floodVals = fGrid.values_ds;
  const floodCanvas = document.createElement("canvas");
  floodCanvas.width = gSize;
  floodCanvas.height = gSize;
  const floodCtx = floodCanvas.getContext("2d");
  const floodImg = floodCtx.createImageData(gSize, gSize);
  let lastFloodTexT = -999;

  function updateFloodTexture(tSim) {
    if (Math.abs(tSim - lastFloodTexT) < 0.9) return;
    lastFloodTexT = tSim;
    const d = floodImg.data;
    const tDs = tSim * 10.0;
    const rampDs = meta.ramp_s * 10.0;
    for (let i = 0; i < floodVals.length; i++) {
      const idx = i * 4;
      const ft = floodVals[i];
      if (ft < 0) {
        d[idx + 3] = 0;
        continue;
      }
      if (tDs >= ft) {
        // Soft transparent cool blue
        d[idx] = 37; d[idx + 1] = 99; d[idx + 2] = 235; d[idx + 3] = 88;
      } else if (tDs > ft - rampDs) {
        const frac = (tDs - (ft - rampDs)) / Math.max(1, rampDs);
        d[idx] = 96; d[idx + 1] = 165; d[idx + 2] = 250; d[idx + 3] = Math.round(54 * frac);
      } else {
        d[idx + 3] = 0;
      }
    }
    floodCtx.putImageData(floodImg, 0, 0);
  }

  function createPaneRenderer(ctrl, canvasId, rData) {
    const canvas = document.getElementById(canvasId);
    const ctx = canvas.getContext("2d");
    let projectedEdges = null;
    let projectedExits = null;
    let needsReproject = true;
    let cachedW = 0, cachedH = 0;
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
      projectedExits = exits.map(ex => ({ pt: ctrl.project(ex.lat, ex.lon) }));
      needsReproject = false;
    }

    function strokeEdge(arr) {
      ctx.moveTo(arr[0], arr[1]);
      for (let j = 2; j < arr.length; j += 2) {
        ctx.lineTo(arr[j], arr[j + 1]);
      }
    }

    return function render(tSim) {
      ensureProjection();
      const dpr = window.devicePixelRatio || 1;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cachedW, cachedH);
      const zoom = ctrl.getZoom();

      // 1. Soft transparent blue flood area (under roads/vehicles)
      updateFloodTexture(tSim);
      const tl = ctrl.project(fGrid.lat_max, fGrid.lon_min);
      const br = ctrl.project(fGrid.lat_min, fGrid.lon_max);
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.filter = "blur(5px)";
      ctx.drawImage(floodCanvas, tl[0], tl[1], br[0] - tl[0], br[1] - tl[1]);
      ctx.filter = "none";
      ctx.restore();

      // 2. Clean light-theme road network
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.strokeStyle = "rgba(100, 116, 139, 0.45)";
      ctx.lineWidth = Math.max(0.9, (zoom - 12.2) * 0.8);
      ctx.beginPath();
      for (let i = 0; i < edges.length; i++) {
        if (edges[i].tier === 0) strokeEdge(projectedEdges[i]);
      }
      ctx.stroke();

      ctx.strokeStyle = "rgba(71, 85, 105, 0.55)";
      ctx.lineWidth = Math.max(1.6, (zoom - 12.0) * 1.25);
      ctx.beginPath();
      for (let i = 0; i < edges.length; i++) {
        if (edges[i].tier >= 1) strokeEdge(projectedEdges[i]);
      }
      ctx.stroke();

      // 3. Flooded roads in soft transparent blue
      ctx.strokeStyle = "rgba(37, 99, 235, 0.55)";
      ctx.lineWidth = Math.max(2.0, (zoom - 12.0) * 1.4);
      ctx.beginPath();
      for (let i = 0; i < edges.length; i++) {
        const ft = edges[i].ft;
        if (ft >= 0 && tSim >= ft) strokeEdge(projectedEdges[i]);
      }
      ctx.stroke();

      // 4. Compute active vehicle positions & stats
      queueCounts.fill(0);
      const ags = rData.agents;
      const trajs = rData.trajs;
      const drawVehicles = [];
      let nMoving = 0, nQueued = 0, nSafe = 0, nDidNot = 0, cumWait = 0, nDep = 0;

      for (let i = 0; i < ags.length; i++) {
        const ag = ags[i];
        if (tSim < ag.depart_s) continue;
        nDep++;

        if (ag.status === "at_exit") {
          nSafe++;
          continue;
        }
        if (ag.status === "no_route") {
          nDidNot++;
          continue;
        }

        const segs = trajs[i];
        if (tSim >= ag.end_s) {
          if (ag.status === "safe") nSafe++;
          else nDidNot++;
          cumWait += ag.total_wait_s;
          continue;
        }

        nMoving++;
        for (let s = 0; s < segs.length; s++) {
          const seg = segs[s];
          const eIdx = seg[0], tEnt = seg[1], tArr = seg[2], tEx = seg[3];
          if (tSim >= tEx) {
            cumWait += Math.max(0.0, tEx - tArr);
            continue;
          }
          if (tSim >= tEnt) {
            let frac, queued;
            if (tSim < tArr) {
              const dur = Math.max(0.05, tArr - tEnt);
              frac = 0.88 * ((tSim - tEnt) / dur);
              queued = 0;
            } else {
              const qSlot = queueCounts[eIdx]++;
              frac = Math.min(0.98, 0.88 + (qSlot % 6) * 0.018);
              queued = 1;
              nQueued++;
              cumWait += (tSim - tArr);
            }
            const ev = evalEdgeLatLon(eIdx, frac);
            drawVehicles.push(ev[0], ev[1], ev[2], ev[3], queued);
            break;
          }
        }
      }

      // 5. Traffic jams drawn ON TOP of the flood so queues pop clearly
      for (let i = 0; i < edges.length; i++) {
        const qc = queueCounts[i];
        if (qc <= 0) continue;
        const intensity = Math.min(1.0, qc / 10.0);
        ctx.strokeStyle = qc >= 5
          ? `rgba(220, 38, 38, ${0.58 + 0.35 * intensity})`
          : `rgba(234, 88, 12, ${0.52 + 0.35 * intensity})`;
        ctx.lineWidth = Math.max(4.5, (zoom - 12.0) * 2.4) + intensity * 5.0;
        ctx.beginPath();
        strokeEdge(projectedEdges[i]);
        ctx.stroke();
      }

      // 6. Exits drawn ON TOP
      ctx.font = "bold 10px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      for (let i = 0; i < projectedExits.length; i++) {
        const [ex, ey] = projectedExits[i].pt;
        ctx.beginPath();
        ctx.arc(ex, ey, 9, 0, Math.PI * 2);
        ctx.fillStyle = "#059669";
        ctx.fill();
        ctx.lineWidth = 2.2;
        ctx.strokeStyle = "#ffffff";
        ctx.stroke();
        ctx.fillStyle = "#064e3b";
        ctx.fillText("EXIT", ex, ey - 15);
      }

      // 7. Vehicles drawn ON TOP of flood and jams with white halo for crispness
      const arrowSize = Math.max(4.5, Math.min(8.5, (zoom - 11.5) * 2.1));
      for (let i = 0; i < drawVehicles.length; i += 5) {
        const lat = drawVehicles[i];
        const lon = drawVehicles[i + 1];
        const dLat = drawVehicles[i + 2];
        const dLon = drawVehicles[i + 3];
        const isQueued = drawVehicles[i + 4] === 1;
        const pt = ctrl.project(lat, lon);
        const angle = Math.atan2(-dLat, dLon);

        ctx.save();
        ctx.translate(pt[0], pt[1]);
        ctx.rotate(angle);
        ctx.beginPath();
        ctx.moveTo(arrowSize * 1.15, 0);
        ctx.lineTo(-arrowSize * 0.75, -arrowSize * 0.68);
        ctx.lineTo(-arrowSize * 0.38, 0);
        ctx.lineTo(-arrowSize * 0.75, arrowSize * 0.68);
        ctx.closePath();
        ctx.lineWidth = 1.8;
        ctx.strokeStyle = "#ffffff";
        ctx.stroke();
        ctx.fillStyle = isQueued ? "#dc2626" : "#059669";
        ctx.fill();
        ctx.restore();
      }

      return {
        total: ags.length,
        safe: nSafe,
        didNot: nDidNot,
        moving: nMoving,
        queued: nQueued,
        allDeparted: nDep >= ags.length,
        meanWaitS: cumWait / Math.max(1, nDep),
      };
    };
  }

  const renderLeft = createPaneRenderer(ctrlLeft, "canvasLeft", leftData);
  const renderRight = createPaneRenderer(ctrlRight, "canvasRight", rightData);

  const btnPlay = document.getElementById("btnPlay");
  const btnRestart = document.getElementById("btnRestart");
  const btnRecord = document.getElementById("btnRecord");
  const clockEl = document.getElementById("clockEl");
  const progressFill = document.getElementById("progressFill");
  const summaryModal = document.getElementById("summaryModal");
  const summaryBody = document.getElementById("summaryBody");
  const btnViewMaps = document.getElementById("btnViewMaps");
  const btnModalRestart = document.getElementById("btnModalRestart");

  let tSim = 0.0;
  let playing = true;
  let modalShown = false;
  let lastFrameMs = performance.now();
  const simSpeed = STOP_TIME_S / TARGET_DURATION_S;

  function fmtTime(s) {
    const tot = Math.max(0, Math.round(s));
    const m = Math.floor(tot / 60), sec = tot % 60;
    return `${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}`;
  }

  function pctStr(count, total) {
    const p = Math.round((1000.0 * count) / Math.max(1, total)) / 10.0;
    return p.toFixed(1) + "%";
  }

  function pairPcts(safe, didNot, total) {
    const safeTenths = Math.round((1000.0 * safe) / Math.max(1, total));
    const didNotTenths = (safe + didNot === total)
      ? (1000 - safeTenths)
      : Math.round((1000.0 * didNot) / Math.max(1, total));
    return [(safeTenths / 10.0).toFixed(1) + "%", (didNotTenths / 10.0).toFixed(1) + "%"];
  }

  function updateSideUI(prefix, st) {
    const [safeStr, didNotStr] = pairPcts(st.safe, st.didNot, st.total);
    document.getElementById(prefix + "SafePct").textContent = safeStr;
    document.getElementById(prefix + "SafeSub").textContent = `${st.safe.toLocaleString()} / ${st.total.toLocaleString()}`;
    document.getElementById(prefix + "UnsafePct").textContent = didNotStr;
    document.getElementById(prefix + "UnsafeSub").textContent = `${st.didNot.toLocaleString()} / ${st.total.toLocaleString()}`;
    document.getElementById(prefix + "Wait").textContent = `${st.meanWaitS.toFixed(1)} s`;

    const done = st.allDeparted && st.moving === 0 && st.queued === 0;
    document.getElementById(prefix + "WaitSub").textContent = done ? "final average" : "per vehicle so far";
    const pill = document.getElementById(prefix === "left" ? "statusLeft" : "statusRight");
    pill.textContent = done ? "Complete" : "Evacuating";
    pill.classList.toggle("done", done);
  }

  function showSummaryCard(stL, stR) {
    if (modalShown) return;
    modalShown = true;
    const [sL, dL] = pairPcts(stL.safe, stL.didNot, stL.total);
    const [sR, dR] = pairPcts(stR.safe, stR.didNot, stR.total);
    const rows = [
      [
        "Got out",
        `${sL} (${stL.safe.toLocaleString()})`,
        `${sR} (${stR.safe.toLocaleString()})`,
        "v-safe",
      ],
      [
        "Did not get out",
        `${dL} (${stL.didNot.toLocaleString()})`,
        `${dR} (${stR.didNot.toLocaleString()})`,
        "v-unsafe",
      ],
      [
        "Average wait in queue",
        `${stL.meanWaitS.toFixed(1)} s`,
        `${stR.meanWaitS.toFixed(1)} s`,
        "v-wait",
      ],
    ];
    summaryBody.innerHTML = rows.map(([label, vL, vR, cls]) => `
      <tr>
        <td>${label}</td>
        <td class="num">${vL}</td>
        <td class="num ${cls}">${vR}</td>
      </tr>
    `).join("");
    summaryModal.classList.add("visible");
  }

  function restartAll() {
    tSim = 0.0;
    playing = true;
    modalShown = false;
    summaryModal.classList.remove("visible");
    btnPlay.textContent = "Pause";
    lastFrameMs = performance.now();
  }

  btnPlay.addEventListener("click", () => {
    if (tSim >= STOP_TIME_S) {
      restartAll();
      return;
    }
    playing = !playing;
    btnPlay.textContent = playing ? "Pause" : "Play";
  });
  btnRestart.addEventListener("click", restartAll);
  btnModalRestart.addEventListener("click", restartAll);
  btnViewMaps.addEventListener("click", () => summaryModal.classList.remove("visible"));

  // Full-run in-browser video recorder (captures 00:00 -> finish + final summary card)
  let recState = null;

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

  function drawRoundedRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(x, y, w, h, r);
    else ctx.rect(x, y, w, h);
  }

  function drawPresPanel(ctx, x, y, w, h, titleText, st, mapId, overlayId) {
    ctx.save();
    drawRoundedRect(ctx, x, y, w, h, 10);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#cbd5e1";
    ctx.stroke();
    ctx.clip();

    const headerH = 112;
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(x, y, w, headerH);

    // Title + Complete/Evacuating pill
    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 16px Inter, Segoe UI, sans-serif";
    ctx.fillText(titleText, x + 16, y + 26);

    const done = st.allDeparted && st.moving === 0 && st.queued === 0;
    const pillTxt = done ? "COMPLETE" : "EVACUATING";
    drawRoundedRect(ctx, x + w - 108, y + 10, 92, 22, 11);
    ctx.fillStyle = done ? "#dcfce7" : "#e0f2fe";
    ctx.fill();
    ctx.fillStyle = done ? "#047857" : "#0369a1";
    ctx.font = "bold 11px Inter, Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(pillTxt, x + w - 62, y + 25);
    ctx.textAlign = "left";

    // Three KPI boxes above map
    const [safeStr, didNotStr] = pairPcts(st.safe, st.didNot, st.total);
    const boxGap = 10;
    const boxW = (w - 32 - boxGap * 2) / 3;
    const kpis = [
      ["GOT OUT", safeStr, `${st.safe.toLocaleString()} / ${st.total.toLocaleString()}`, "#047857"],
      ["DID NOT GET OUT", didNotStr, `${st.didNot.toLocaleString()} / ${st.total.toLocaleString()}`, "#be123c"],
      ["AVERAGE WAIT IN QUEUE", `${st.meanWaitS.toFixed(1)} s`, done ? "final average" : "per vehicle so far", "#1e293b"],
    ];
    for (let i = 0; i < 3; i++) {
      const bx = x + 16 + i * (boxW + boxGap);
      const by = y + 38;
      drawRoundedRect(ctx, bx, by, boxW, 64, 7);
      ctx.fillStyle = "#f8fafc";
      ctx.fill();
      ctx.strokeStyle = "#e2e8f0";
      ctx.stroke();

      ctx.fillStyle = "#475569";
      ctx.font = "bold 10px Inter, Segoe UI, sans-serif";
      ctx.fillText(kpis[i][0], bx + 10, by + 16);
      ctx.fillStyle = kpis[i][3];
      ctx.font = "bold 22px Inter, Segoe UI, sans-serif";
      ctx.fillText(kpis[i][1], bx + 10, by + 42);
      ctx.fillStyle = "#475569";
      ctx.font = "600 11px Inter, Segoe UI, sans-serif";
      ctx.fillText(kpis[i][2], bx + 10, by + 57);
    }

    // Divider
    ctx.strokeStyle = "#e2e8f0";
    ctx.beginPath();
    ctx.moveTo(x, y + headerH);
    ctx.lineTo(x + w, y + headerH);
    ctx.stroke();

    // Map viewport
    const mapY = y + headerH;
    const mapH = Math.max(100, h - headerH);
    ctx.save();
    ctx.beginPath();
    ctx.rect(x, mapY, w, mapH);
    ctx.clip();
    ctx.fillStyle = "#f8fafc";
    ctx.fillRect(x, mapY, w, mapH);

    const mapEl = document.getElementById(mapId);
    const wrapEl = mapEl ? mapEl.parentElement : null;
    if (mapEl && wrapEl) {
      const wr = wrapEl.getBoundingClientRect();
      if (wr.width > 0 && wr.height > 0) {
        const sx = w / wr.width;
        const sy = mapH / wr.height;
        for (const img of mapEl.querySelectorAll(".leaflet-tile")) {
          if (!img.complete || img.naturalWidth === 0) continue;
          const ir = img.getBoundingClientRect();
          if (ir.width <= 0 || ir.height <= 0) continue;
          try {
            ctx.drawImage(img, x + (ir.left - wr.left) * sx, mapY + (ir.top - wr.top) * sy, ir.width * sx, ir.height * sy);
          } catch (_) {}
        }
      }
    }
    const ov = document.getElementById(overlayId);
    if (ov && ov.width > 0 && ov.height > 0) {
      try { ctx.drawImage(ov, x, mapY, w, mapH); } catch (_) {}
    }
    ctx.restore();
    ctx.restore();
  }

  function drawRecordedSummaryOverlay(ctx, w, h, stL, stR) {
    ctx.save();
    ctx.fillStyle = "rgba(15, 23, 42, 0.38)";
    ctx.fillRect(0, 0, w, h);

    const cw = Math.min(680, w - 80);
    const ch = 260;
    const cx = (w - cw) / 2;
    const cy = (h - ch) / 2;
    drawRoundedRect(ctx, cx, cy, cw, ch, 16);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 22px Inter, Segoe UI, sans-serif";
    ctx.fillText("Final Comparison — Evacuation Complete", cx + 28, cy + 40);
    ctx.fillStyle = "#475569";
    ctx.font = "14px Inter, Segoe UI, sans-serif";
    ctx.fillText("All 2,000 vehicles finished or stopped.", cx + 28, cy + 64);

    const [sL, dL] = pairPcts(stL.safe, stL.didNot, stL.total);
    const [sR, dR] = pairPcts(stR.safe, stR.didNot, stR.total);

    ctx.fillStyle = "#f8fafc";
    ctx.fillRect(cx + 28, cy + 84, cw - 56, 34);
    ctx.fillStyle = "#475569";
    ctx.font = "bold 11px Inter, Segoe UI, sans-serif";
    ctx.fillText("OUTCOME (2,000 VEHICLES)", cx + 38, cy + 105);
    ctx.fillText("WITHOUT COORDINATION", cx + 250, cy + 105);
    ctx.fillText("OUR ROUTER", cx + 470, cy + 105);

    const rows = [
      ["Got out", `${sL} (${stL.safe.toLocaleString()})`, `${sR} (${stR.safe.toLocaleString()})`, "#047857"],
      ["Did not get out", `${dL} (${stL.didNot.toLocaleString()})`, `${dR} (${stR.didNot.toLocaleString()})`, "#be123c"],
      ["Average wait in queue", `${stL.meanWaitS.toFixed(1)} s`, `${stR.meanWaitS.toFixed(1)} s`, "#1e293b"],
    ];
    let ry = cy + 148;
    for (const [lbl, vL, vR, col] of rows) {
      ctx.strokeStyle = "#e2e8f0";
      ctx.beginPath();
      ctx.moveTo(cx + 28, ry - 26);
      ctx.lineTo(cx + cw - 28, ry - 26);
      ctx.stroke();

      ctx.fillStyle = "#0f172a";
      ctx.font = "15px Inter, Segoe UI, sans-serif";
      ctx.fillText(lbl, cx + 38, ry);
      ctx.font = "bold 17px Inter, Segoe UI, sans-serif";
      ctx.fillText(vL, cx + 250, ry);
      ctx.fillStyle = col;
      ctx.fillText(vR, cx + 470, ry);
      ry += 40;
    }
    ctx.restore();
  }

  function renderRecordingFrame(stL, stR, showEndCard) {
    if (!recState) return;
    const { ctx, width, height, startedMs } = recState;
    ctx.fillStyle = "#f1f5f9";
    ctx.fillRect(0, 0, width, height);

    // Top bar
    const topH = 52;
    const legH = 40;
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, width, topH);
    ctx.strokeStyle = "#cbd5e1";
    ctx.beginPath();
    ctx.moveTo(0, topH);
    ctx.lineTo(width, topH);
    ctx.stroke();

    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 20px Inter, Segoe UI, sans-serif";
    ctx.fillText("Flood Evacuation: Tollygunge, 2,000 vehicles", 20, 33);

    // Shared clock + progress bar
    ctx.fillStyle = "#0284c7";
    ctx.font = "bold 18px Inter, Segoe UI, sans-serif";
    ctx.fillText(fmtTime(tSim), width - 290, 33);
    drawRoundedRect(ctx, width - 220, 22, 196, 8, 4);
    ctx.fillStyle = "#e2e8f0";
    ctx.fill();
    const progW = Math.max(0, Math.min(196, (196.0 * tSim) / Math.max(1, STOP_TIME_S)));
    if (progW > 0) {
      drawRoundedRect(ctx, width - 220, 22, progW, 8, 4);
      ctx.fillStyle = "#0284c7";
      ctx.fill();
    }

    // Two side-by-side panels
    const padX = 16, padY = 12, gap = 12;
    const panelW = Math.floor((width - padX * 2 - gap) / 2);
    const panelH = height - topH - legH - padY * 2;
    drawPresPanel(ctx, padX, topH + padY, panelW, panelH, "Without coordination (fixed routes)", stL, "mapLeft", "canvasLeft");
    drawPresPanel(ctx, padX + panelW + gap, topH + padY, panelW, panelH, "Our router", stR, "mapRight", "canvasRight");

    // Legend bar
    const legY = height - legH;
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, legY, width, legH);
    ctx.strokeStyle = "#cbd5e1";
    ctx.beginPath();
    ctx.moveTo(0, legY);
    ctx.lineTo(width, legY);
    ctx.stroke();

    const legItems = [
      ["arrow", "#059669", "Vehicle"],
      ["jam", "#ea580c", "Traffic jam"],
      ["flood", "rgba(59,130,246,0.5)", "Flooded road"],
      ["exit", "#059669", "Exit"],
    ];
    let lx = Math.floor(width / 2) - 245;
    const ly = legY + 20;
    ctx.font = "600 14px Inter, Segoe UI, sans-serif";
    for (const [kind, col, label] of legItems) {
      if (kind === "arrow") {
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.moveTo(lx + 12, ly);
        ctx.lineTo(lx, ly - 6);
        ctx.lineTo(lx, ly + 6);
        ctx.closePath();
        ctx.fill();
      } else if (kind === "jam") {
        drawRoundedRect(ctx, lx, ly - 4, 20, 8, 4);
        ctx.fillStyle = col;
        ctx.fill();
      } else if (kind === "flood") {
        drawRoundedRect(ctx, lx, ly - 5, 20, 10, 3);
        ctx.fillStyle = col;
        ctx.fill();
      } else {
        ctx.beginPath();
        ctx.arc(lx + 7, ly, 7, 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.fill();
      }
      ctx.fillStyle = "#0f172a";
      ctx.fillText(label, lx + 26, ly + 5);
      lx += 132;
    }

    if (showEndCard) {
      drawRecordedSummaryOverlay(ctx, width, height, stL, stR);
    }

    const elapsedSec = Math.floor((performance.now() - startedMs) / 1000);
    btnRecord.textContent = `Stop & Save (${Math.floor(elapsedSec / 60)}:${String(elapsedSec % 60).padStart(2, "0")})`;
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

  function startFullRunRecording() {
    const mime = pickVideoMime();
    const recCanvas = document.createElement("canvas");
    if (typeof recCanvas.captureStream !== "function" || mime === null) {
      alert("This browser does not support in-page video recording. Please open in Google Chrome or Microsoft Edge.");
      return;
    }

    const vw = window.innerWidth || 1600;
    const vh = window.innerHeight || 900;
    const scale = Math.min(1.0, 1920.0 / Math.max(1, vw));
    recCanvas.width = Math.max(960, Math.round(vw * scale / 2) * 2);
    recCanvas.height = Math.max(540, Math.round(vh * scale / 2) * 2);

    const stream = recCanvas.captureStream(30);
    const opts = mime ? { mimeType: mime, videoBitsPerSecond: 6_000_000 } : { videoBitsPerSecond: 6_000_000 };
    const recorder = new MediaRecorder(stream, opts);
    const chunks = [];
    recorder.ondataavailable = e => { if (e.data && e.data.size > 0) chunks.push(e.data); };
    recorder.onstop = () => {
      const actualMime = recorder.mimeType || mime || "video/webm";
      const ext = actualMime.includes("mp4") ? "mp4" : "webm";
      const blob = new Blob(chunks, { type: actualMime });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `flood_evacuation_tollygunge_2000.${ext}`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
    };

    restartAll();
    recState = {
      canvas: recCanvas,
      ctx: recCanvas.getContext("2d"),
      width: recCanvas.width,
      height: recCanvas.height,
      recorder,
      startedMs: performance.now(),
      finishedAtMs: null,
    };
    btnRecord.classList.add("recording");
    recorder.start(400);
  }

  btnRecord.addEventListener("click", () => {
    if (recState) stopRecording();
    else startFullRunRecording();
  });

  function tick(nowMs) {
    const dtReal = Math.min(0.1, Math.max(0.0, (nowMs - lastFrameMs) / 1000.0));
    lastFrameMs = nowMs;

    if (playing) {
      tSim += dtReal * simSpeed;
      if (tSim >= STOP_TIME_S) {
        tSim = STOP_TIME_S;
      }
    }

    const stL = renderLeft(tSim);
    const stR = renderRight(tSim);
    updateSideUI("left", stL);
    updateSideUI("right", stR);

    clockEl.textContent = fmtTime(tSim);
    progressFill.style.width = `${Math.min(100, (100.0 * tSim) / Math.max(1, STOP_TIME_S))}%`;

    const bothDone =
      stL.allDeparted && stR.allDeparted &&
      stL.moving === 0 && stL.queued === 0 &&
      stR.moving === 0 && stR.queued === 0;

    if (playing && (bothDone || tSim >= STOP_TIME_S)) {
      playing = false;
      btnPlay.textContent = "Play";
      showSummaryCard(stL, stR);
      if (recState && recState.finishedAtMs === null) {
        recState.finishedAtMs = performance.now();
      }
    }

    if (recState) {
      const showEndCard = recState.finishedAtMs !== null;
      renderRecordingFrame(stL, stR, showEndCard);
      if (showEndCard && (performance.now() - recState.finishedAtMs) >= 3000) {
        stopRecording();
      }
    }

    requestAnimationFrame(tick);
  }

  window.__renderFrameAt = function (t, showCard) {
    playing = false;
    tSim = Math.max(0, Math.min(STOP_TIME_S, Number(t) || 0));
    const stL = renderLeft(tSim);
    const stR = renderRight(tSim);
    updateSideUI("left", stL);
    updateSideUI("right", stR);
    clockEl.textContent = fmtTime(tSim);
    progressFill.style.width = `${Math.min(100, (100.0 * tSim) / Math.max(1, STOP_TIME_S))}%`;
    if (showCard) {
      modalShown = false;
      showSummaryCard(stL, stR);
    } else {
      modalShown = false;
      summaryModal.classList.remove("visible");
    }
    return {
      stopTimeS: STOP_TIME_S,
      safeL: stL.safe,
      safeR: stR.safe,
    };
  };

  requestAnimationFrame(tick);
})();
</script>
</body>
</html>
"""


def build_presentation_html(
    benchmark_html_path: str | Path,
    out_path: str | Path,
) -> tuple[Path, dict[str, Any]]:
    """Build the clean presentation HTML from the existing benchmark HTML payload."""
    full_payload = extract_benchmark_payload(benchmark_html_path)
    for required in ("static", "coordinated_online"):
        if required not in full_payload["routers"]:
            raise KeyError(f"Expected router {required!r} in {benchmark_html_path}")

    static_summary = compute_router_summary(full_payload["routers"]["static"])
    coord_summary = compute_router_summary(full_payload["routers"]["coordinated_online"])
    stop_time_s = math.ceil(max(static_summary["last_active_s"], coord_summary["last_active_s"]))

    trimmed_payload = {
        "meta": full_payload["meta"],
        "edges": full_payload["edges"],
        "exits": full_payload["exits"],
        "flood_grid": full_payload["flood_grid"],
        "routers": {
            "static": full_payload["routers"]["static"],
            "coordinated_online": full_payload["routers"]["coordinated_online"],
        },
    }
    payload_json = json.dumps(trimmed_payload, separators=(",", ":"))
    html = (
        _PRESENTATION_HTML
        .replace("__PAYLOAD_JSON__", payload_json)
        .replace("__STOP_TIME_S__", f"{stop_time_s:.1f}")
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out, {
        "static": static_summary,
        "coordinated_online": coord_summary,
        "stop_time_s": stop_time_s,
    }
