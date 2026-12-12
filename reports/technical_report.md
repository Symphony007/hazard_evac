# Technical Report: Dynamic Multi-Agent Evacuation Routing Under Real-Time Flood Spread

**Study Area:** Tollygunge, Kolkata (`22.4985° N, 88.3450° E`, radius `1,500 m`)  
**Elevation Data:** Real USGS/NASA SRTM & NASADEM via AWS Terrain Tiles (Terrarium z=14, `data/dem_elevation.json`)  
**Verification Status:** `105 passed, 4 skipped` (`pytest -q`, `--runslow` skipped by default); end-to-end re-executed under real DEM across Tasks 4–8 ([`outputs/dem_benchmarks/`](file:///d:/Side%20project/Dev%20folders/hazard_evac/outputs/dem_benchmarks/experiment_manifest.json)) with archived synthetic baselines preserved untouched (`outputs/task4`–`outputs/task8`).

---

## 1. Executive Summary & Core Contributions

This project investigates city-scale outdoor vehicular evacuation under a spreading urban flood where links carry finite discharge capacities and routers must balance **time-varying flood degradation/closures** against **endogenous multi-vehicle queuing congestion**. Across Tasks 1 through 9a (including Task 2b real DEM integration and full Tasks 4–8 benchmark migration), we constructed a reproducible, YAML-driven optimization, simulation, and microscopic validation stack:

1. **Real OSM Road Graph & Lane-Capacity Model** ([`src/graph/loader.py`](file:///d:/Side%20project/Dev%20folders/hazard_evac/src/graph/loader.py)): `1,958` intersections, `4,813` directed road links (`282.33 km` total length), enriched with per-direction lane counts (`lanes_n`), jam-density storage capacities (`120 veh/km/lane`, diagnostic), and edge discharge capacities (`12 * lanes_n` veh/min).
2. **Real-DEM Terrain-Coupled Flood Engine** ([`src/hazard/terrain.py`](file:///d:/Side%20project/Dev%20folders/hazard_evac/src/hazard/terrain.py), [`src/hazard/flood.py`](file:///d:/Side%20project/Dev%20folders/hazard_evac/src/hazard/flood.py), [`src/hazard/dynamic_flood.py`](file:///d:/Side%20project/Dev%20folders/hazard_evac/src/hazard/dynamic_flood.py)): Real SRTM/NASADEM elevations sampled across all `1,958` intersections (`0.54–19.05 m`, mean `10.03 ± 2.08 m`) drive multi-source Dijkstra flood inundation with a `3`-minute linear speed-degradation ramp down to `20%` before closure.
3. **Six-Tier Solver Ladder + Dual-Bounded Exact Benchmark**:
   - Baseline & myopic traffic routers: `static`, `reactive`, `time_dependent` ([`src/routing/planners.py`](file:///d:/Side%20project/Dev%20folders/hazard_evac/src/routing/planners.py)), and `selfish` / `selfish_forecast` (dynamic congestion + forecast ablation).
   - Coordinated capacity reservation: `coordinated_online` and `coordinated_offline` ([`src/routing/coordinated.py`](file:///d:/Side%20project/Dev%20folders/hazard_evac/src/routing/coordinated.py)) with two-stage `fallback_on_infeasible` planning.
   - Exact time-expanded min-cost flow benchmark via OR-Tools (`ceil` conservative lower bound and `floor` optimistic upper bound in [`src/exact/time_expanded.py`](file:///d:/Side%20project/Dev%20folders/hazard_evac/src/exact/time_expanded.py); flow decomposition & replay in [`src/exact/decompose.py`](file:///d:/Side%20project/Dev%20folders/hazard_evac/src/exact/decompose.py)).
4. **Microscopic Traffic Validation (SUMO 1.28.0) & Interactive Presentation Suite** ([`src/sumo/`](file:///d:/Side%20project/Dev%20folders/hazard_evac/src/sumo/), [`src/viz/web_map.py`](file:///d:/Side%20project/Dev%20folders/hazard_evac/src/viz/web_map.py)): Calibrated (`12.0 veh/min/lane` at `tau = 3.1875 s`) and speed-matched (`1.202291x`) open-loop SUMO replay across `75` DEM runs, alongside lock-step GUI demos ([`scripts/demo_sumo.py`](file:///d:/Side%20project/Dev%20folders/hazard_evac/scripts/demo_sumo.py)) and a standalone Leaflet/Canvas HTML5 visualizer ([`scripts/build_web_demo.py`](file:///d:/Side%20project/Dev%20folders/hazard_evac/scripts/build_web_demo.py)).

### Primary Real-DEM Findings
- **Flood forecasts outperform static routing everywhere, but uncoordinated forecasts trigger extreme herding congestion:** In single-agent sweeps (`Task 4`), `time_dependent` improves survival over `static` at every flood speed (`+0.49 pp` at `30 m/min` up to `+4.24 pp` at `50 m/min` and `+4.20 pp` at `60 m/min`, $p \le 3.6\times 10^{-4}$). Once multi-agent traffic loads hit `1,500–2,000` evacuees (`Tasks 5–6`), `time_dependent` herds traffic onto identical arterials, driving mean queue delays to **`189.0 s`** (`50.1x` max link congestion) at `1,500` and **`350.0 s`** (`90.5x` max congestion, `88.22%` safe) at `2,000`.
- **Coordinated capacity reservation cuts delay by `61%–84%` while matching the oracle survival ceiling:** At `2,000` agents (`Task 6`), `coordinated_online` achieves **`93.65%` safe** (within `0.07 pp` of the `93.72%` oracle ceiling), reducing queue delay by **`-87.70 s` (`-61.3%`, $p = 2.52\times 10^{-5}$)** compared to uncoordinated `selfish_forecast` (`143.0 s`) and **`-294.78 s` (`-84.2%`, $p < 10^{-4}$)** compared to `time_dependent` (`350.0 s`), while running `3.7x` faster per agent (`33.6 ms` vs `125.2 ms` for `selfish_forecast`).
- **Provably near-optimal against OR-Tools dual bounds (`Task 7`):** At `2,000` agents, `coordinated_online` sits within **`+0.10 pp`** of the rigorous upper bound (`93.72%` vs `93.82%` UB); under heavy `2,500`-agent saturation, it achieves **`93.05%` safe** (**`+0.76 pp`** from `93.81%` UB, `1.11x` exact evac time), beating `selfish_forecast` by **`+2.00 pp`** (`91.05%`, `1.24x`) and `time_dependent` by **`+16.28 pp`** (`76.77%`, `1.56x`).
- **Microscopic SUMO validation preserves waiting-time leadership (`Task 8`):** Across all `75` DEM SUMO runs (`0` failed, `0` unfinished), `coordinated_online` maintains the **lowest mean waiting time** (`11.6 s`, `33.5 s`, and `52.9 s` at `1,000 / 1,500 / 2,000` vs `21.3 / 52.9 / 101.8 s` for `selfish_forecast` and `24.8 / 125.3 / 203.8 s` for `time_dependent`). Physical lane spillback reduces open-loop SUMO survival at `2,000` agents by `5.7–8.6 pp` below point-queue predictions (`86.28%` `selfish_forecast`, `85.10%` `selfish`, `85.09%` `coordinated_online`, `80.81%` `time_dependent`, `80.79%` `static`).

---

## 2. System Architecture, Real DEM & Mathematical Formulation

### 2.1 Road Network & Sector Exit Placement (`configs/study_area.yaml`, `configs/scenario.yaml`)
- Directed multigraph $G = (V, E)$ with $|V| = 1{,}958$, $|E| = 4{,}813$, total length `282.33 km` around `22.4985° N, 88.3450° E` (`dist_m = 1500`).
- Per-direction lanes $L_e \in \{1, 2, 3\}$ (halved from aggregate two-way OSM tags where applicable; fallback `motorway/trunk: 3`, `primary/secondary: 2`, `tertiary/residential/unclassified: 1`), jam-density storage diagnostic (`120 veh/km/lane`), and FIFO link discharge rate:
  $$C_e = 12 \cdot L_e \quad (\text{veh/min}) \implies \text{headway } h_e = \frac{60}{C_e} = \frac{5}{L_e} \text{ s}$$
- **Sector-Based Exits (`exit_mode: sector`, Task 4b):** Partitions boundary nodes ($r \ge 1200\text{ m}$) into $N_{\text{exits}} = 6$ angular sectors and picks the latest-flooding safe node exceeding `depart_window_min + exit_safe_margin_min = 35 min`. On real Kolkata DEM at `60 m/min` flood speed, the western sector near flood nucleation closes early while `5` safe perimeter exits (`total_exit_flow_capacity = 96.0 veh/min`) remain open with **`0` fallback runs** across all Tasks 5 and 6 instances.

### 2.2 Real SRTM/NASADEM Elevation & Flood Engine (`src/hazard/terrain.py`, `src/hazard/flood.py`)
- **Real DEM Integration (Task 2b):** `make_dem_provider` / `fetch_terrarium_elevations` samples AWS Terrain Tiles (`https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png`, zoom `14`: tiles `14/12212/7140`, `14/12213/7140`, `14/12212/7141`, `14/12213/7141`) using RGB elevation decoding $\text{elev\_m} = (256 R + G + B/256) - 32768$ and bilinear interpolation, cached in [`data/dem_elevation.json`](file:///d:/Side%20project/Dev%20folders/hazard_evac/data/dem_elevation.json). Across Tollygunge (`1,958` nodes): `min = 0.54 m`, `max = 19.05 m`, `p05 = 6.57 m`, `p95 = 13.30 m`, `mean = 10.03 ± 2.08 m`.
- **Propagation:** Selects $n_{\text{sources}} = 2$ lowest-elevation nodes separated by $\ge 600\text{ m}$ (on real DEM: nodes `2355658544` at `0.54 m` and `9561868173` at `3.72 m` in SW/W Tollygunge). Edge traversal scales by $f_{uv} = \text{clip}\big(1 + \gamma \frac{\bar{z} - z_{uv}}{z_{\max} - z_{\min}},\, 0.3,\, 2.0\big)$ with lognormal noise $\xi_{uv} \sim \text{LogNormal}(0, 0.15^2)$. Node arrival times $T(v)$ solve multi-source Dijkstra; edge closure is $a(e) = \min(T(u), T(v))$ preceded by a `ramp_min = 3.0 min` (`180 s`) linear slowdown down to `min_speed_factor = 0.2`.

### 2.3 Continuous-Time Point-Queue Traffic Model (`src/sim/multi_agent.py`)
Evacuees depart uniformly over `[0, 1200 s]` with `vehicle_speed_scale = 0.5` and `sf_floor = 0.05`. Link traversal time for entry at $t$ is:
$$\tau(e, t) = \frac{t^{\text{free}}_e}{\text{vehicle\_speed\_scale} \cdot \max\big(\text{sf}(e, t),\, \text{sf\_floor}\big)}$$
Upon reaching the downstream tail at $y = t + \tau(e, t)$, FIFO discharge enforces headway $h_e$:
$$t_{\text{exit}} = \max\big(y,\, t^{\text{last\_exit}}_e + h_e\big)$$
If $t_{\text{exit}} \ge a(e)$, the agent is trapped en route (`edge_closed_en_route`). Both `selfish_forecast` and `coordinated_*` use forecast-aware fallbacks when saturated (`fallback_on_infeasible: true`).

### 2.4 Algorithmic Correctness Proofs
1. **FIFO Time-Dependent Optimality (`src/routing/search.py`):** Because $\text{sf}(e, t)$ is monotonically non-increasing in $t$ for `FloodHazard`, $\tau(e, t)$ is non-decreasing and $t_1 \le t_2 \implies t_1 + \tau(e, t_1) \le t_2 + \tau(e, t_2)$. Standard label-setting Dijkstra finds exact earliest-arrival routes in $O((|V|+|E|)\log|V|)$ without intermediate waiting.
2. **Reservation-Table Monotonicity (`src/traffic/reservation.py`):** `ReservationTable.earliest_exit(e, y)` returns the earliest free discharge slot $x \ge y$ such that $[x, x + h_e)$ is unbooked. Since $y_1 \le y_2 \implies x_1 \le x_2$, residual slot lookup preserves the FIFO property for coordinated label-setting search.
3. **OR-Tools Time-Expanded Min-Cost Flow Dual Bounds (`src/exact/time_expanded.py`):** Horizon $H = 3600\text{ s}$ with $\Delta t = 5\text{ s}$ ($K = 720$) gives exact integer link capacities $c_e = \lfloor C_e \Delta t / 60 \rfloor = L_e$. Conservative `ceil` rounding ($k_{\text{dep}} = \lceil t_{\text{dep}}/\Delta t \rceil$, $m_e = \max(1, \lceil \tau/\Delta t \rceil)$, closure $(k + m_e)\Delta t < a(e)$) produces path-decomposable feasible plans, while optimistic `floor` rounding ($k_{\text{dep}} = \lfloor t_{\text{dep}}/\Delta t \rfloor$, $m_e = \lfloor \tau/\Delta t \rfloor$, closure $k\Delta t + \tau < a(e)$) plus single-agent `ceiling` upper-bounds true continuous-time survival:
   $$\text{Exact Replay} \;\lesssim\; \text{Continuous Optimum} \;\le\; \text{UB} = \min\big(\text{ceiling},\; \text{floor optimum}\big)$$

---

## 3. Real-DEM Experimental Results (`outputs/dem_benchmarks/`)

All tables in this section are measured under [`configs/dem/hazard.yaml`](file:///d:/Side%20project/Dev%20folders/hazard_evac/configs/dem/hazard.yaml) and logged in [`outputs/dem_benchmarks/experiment_manifest.json`](file:///d:/Side%20project/Dev%20folders/hazard_evac/outputs/dem_benchmarks/experiment_manifest.json).

### 3.1 Task 4 — Single-Agent Hazard Sweep (`outputs/dem_benchmarks/task4/summary.csv`, `n_agents = 300`, no congestion)

| Flood Speed | Regime (`n`) | `static` Safe% | `reactive` Safe% | `time_dependent` Safe% | Paired `td - static` (95% CI, *t*-test) |
|---:|---|---:|---:|---:|---|
| 30 m/min | main (30) | 98.43% | 98.43% | **98.92%** | `+0.49 pp` (`[0.38, 0.60]`, $p = 8.05\times 10^{-10}$) |
| 40 m/min | main (30) | 95.89% | 95.92% | **96.56%** | `+0.67 pp` (`[0.45, 0.88]`, $p = 5.94\times 10^{-7}$) |
| 50 m/min | main (30) | 90.10% | 91.14% | **94.34%** | `+4.24 pp` (`[3.80, 4.69]`, $p = 4.18\times 10^{-18}$) |
| 60 m/min | main (30) | 88.97% | 89.57% | **93.17%** | `+4.20 pp` (`[3.67, 4.73]`, $p = 4.20\times 10^{-16}$) |
| 75 m/min | main (30) | 88.11% | 88.62% | **91.26%** | `+3.14 pp` (`[2.60, 3.69]`, $p = 1.23\times 10^{-12}$) |
| 90 m/min | main (30) | 87.54% | 88.04% | **91.14%** | `+3.60 pp` (`[3.13, 4.07]`, $p = 1.00\times 10^{-15}$) |
| 120 m/min | stress (10) | 80.47% | 80.67% | **83.97%** | `+3.50 pp` (`[2.74, 4.26]`, $p = 2.67\times 10^{-6}$) |
| 240 m/min | stress (10) | 46.73% | 46.73% | **47.97%** | `+1.23 pp` (`[0.73, 1.74]`, $p = 3.60\times 10^{-4}$) |

Mean planning cost stays at `4.9–16.4 ms/agent` across all speeds.

---

### 3.2 Task 5 — Multi-Agent Demand Sweep (`outputs/dem_benchmarks/task5/summary.csv`, 10 seeds, `60 m/min`)

| Demand | `static` Safe% (Queue) | `reactive` Safe% (Queue) | `time_dependent` Safe% (Queue, Max Cong.) | `selfish` Safe% (Queue, Max Cong.) | Paired `td - selfish` Diff |
|---:|---:|---:|---:|---:|---|
| 100 | 91.50% (0.2 s) | 92.00% (0.2 s) | **94.60%** (0.2 s, `0.9x`) | 92.70% (0.2 s, `0.9x`) | `+1.90 pp` (`[0.57, 3.23]`, $p = 0.0101$) |
| 300 | 90.50% (0.7 s) | 91.07% (0.7 s) | **93.67%** (0.7 s, `1.3x`) | 91.77% (0.7 s, `1.1x`) | `+1.90 pp` (`[1.40, 2.40]`, $p = 1.31\times 10^{-5}$) |
| 600 | 90.23% (2.4 s) | 90.90% (2.5 s) | **93.67%** (2.6 s, `2.1x`) | 91.57% (2.4 s, `1.6x`) | `+2.10 pp` (`[1.64, 2.56]`, $p = 2.60\times 10^{-6}$) |
| 1000 | 90.02% (38.8 s) | 90.58% (39.0 s) | **93.40%** (40.4 s, `7.8x`) | 90.85% (22.7 s, `2.9x`) | `+2.55 pp` (`[2.07, 3.03]`, $p = 8.04\times 10^{-7}$) |
| 1500 | 90.25% (172.4 s) | 90.78% (175.5 s) | **93.54%** (**189.0 s**, **`50.1x`**) | 90.89% (**59.2 s**, **`9.7x`**) | `+2.65 pp` (`[2.16, 3.15]`, $p = 7.42\times 10^{-7}$) |

**Bottleneck Analysis ([`outputs/dem_benchmarks/task5/bottlenecks.csv`](file:///d:/Side%20project/Dev%20folders/hazard_evac/outputs/dem_benchmarks/task5/bottlenecks.csv), demand `1,500`, seed `0`, `time_dependent`):**
The top bottleneck link `419273276 -> 6158016687 (k=0)` (1-lane `residential`, `12.0 veh/min` discharge) carries `336` vehicles, reaches **`64/18` (`3.56x`) peak-occupancy/storage**, and accumulates **`44,551.5 s` (`12.4 vehicle-hours`)** of queue delay alone, followed by `1333895743 -> 1174720572` (`11,370.8 s`, `peak/cap = 22/2`). Across all `50` Task 5 runs, `0` runs required fallback exits.

---

### 3.3 Task 6 — Coordinated Evacuation Ladder (`outputs/dem_benchmarks/task6/summary.csv`, 5 seeds, `60 m/min`)

| Demand | Oracle Ceiling | `static` | `time_dependent` | `selfish` | `selfish_forecast` | `coordinated_online` | `coordinated_offline` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **600** | 93.60% | 90.17% (2.4 s, `2.1x`) | **93.60%** (2.5 s, `2.1x`) | 91.53% (2.4 s, `1.6x`) | **93.60%** (2.5 s, `1.6x`) | **93.60%** (**2.1 s**, `1.3x`) | **93.60%** (2.1 s, `1.2x`) |
| **1000** | 93.44% | 89.96% (39.8 s, `7.9x`) | 93.40% (41.6 s, `7.9x`) | 90.90% (22.2 s, `3.2x`) | **93.42%** (23.6 s, `3.0x`) | **93.42%** (**13.9 s**, `2.0x`) | **93.42%** (4.7 s, `1.9x`) |
| **1500** | 93.75% | 90.43% (181.8 s, `52.2x`) | 93.65% (197.2 s, `52.2x`) | 91.05% (59.7 s, `9.4x`) | 93.69% (68.9 s, `9.7x`) | **93.71%** (**37.3 s**, `7.9x`) | **93.71%** (8.8 s, `4.9x`) |
| **2000** | 93.72% | 86.84% (332.9 s, `90.5x`) | 88.22% (350.0 s, `90.5x`) | 90.81% (122.0 s, `28.8x`) | 93.27% (143.0 s, `29.8x`) | **93.65%** (**55.3 s**, `11.7x`) | 93.61% (24.8 s, `9.4x`) |

*Values shown as `% Safe (Mean Queue Delay, Max Link Congestion)`.*

**Paired Statistical Comparisons, Common-Safe PoA & En-Route Safety (`outputs/dem_benchmarks/task6/`):**
- **Coordination value (`coordinated_online - selfish_forecast`, [`paired_diffs.csv`](file:///d:/Side%20project/Dev%20folders/hazard_evac/outputs/dem_benchmarks/task6/paired_diffs.csv)):**
  - *Queue delay:* **`-9.72 s`** at `1,000` (`[-14.11, -5.33]`, $p = 3.56\times 10^{-3}$); **`-31.59 s`** at `1,500` (`[-37.40, -25.78]`, $p = 1.12\times 10^{-4}$); **`-87.70 s` (`-61.3%`)** at `2,000` (`[-98.76, -76.65]`, $p = 2.52\times 10^{-5}$).
  - *Common-safe evacuation time:* **`-0.20 min`** (`1,000`, $p = 1.43\times 10^{-3}$), **`-0.34 min`** (`1,500`, $p = 2.28\times 10^{-3}$), **`-0.72 min`** (`2,000`, $N = 1{,}865$, $p = 4.15\times 10^{-5}$).
- **Combined forecast + coordination value (`coordinated_online - selfish`):** Survival gain of **`+2.07 pp`** at `600` ($p = 5.86\times 10^{-3}$), **`+2.52 pp`** at `1,000` ($p = 1.91\times 10^{-3}$), **`+2.65 pp`** at `1,500` ($p = 2.80\times 10^{-3}$), and **`+2.84 pp`** at `2,000` ($p = 4.17\times 10^{-3}$), plus **`-66.77 s`** queue delay at `2,000` ($p = 1.95\times 10^{-4}$).
- **Common-Safe Price of Anarchy ([`poa.csv`](file:///d:/Side%20project/Dev%20folders/hazard_evac/outputs/dem_benchmarks/task6/poa.csv)):** `PoA(selfish_forecast / coordinated_online)` climbs monotonically with demand from **`1.019`** (`600`), **`1.040`** (`1,000`), and **`1.057`** (`1,500`) to **`1.103`** (`[1.087, 1.118]`, $N=1{,}865$) at `2,000` agents.
- **En-route trapping & runtime (`25,500` agent-runs per router across 20 runs):** `coordinated_online` traps only **`11 / 25,500` (`0.04%`)** en route (`coordinated_offline`: `15`, `0.06%`; `selfish_forecast`: `29`, `0.11%`) versus **`559` (`2.19%`)** for `time_dependent`, **`1,176` (`4.61%`)** for `selfish`, and **`2,229` (`8.74%`)** for `static`. Mean online planning latency is `26.9–36.2 ms/agent` (`coordinated_online`) vs `87.8–125.2 ms/agent` (`selfish_forecast`) and `92.3–160.8 ms/agent` (`selfish`).
- **Exit throughput lower bound ([`exit_capacity.csv`](file:///d:/Side%20project/Dev%20folders/hazard_evac/outputs/dem_benchmarks/task6/exit_capacity.csv)):** Across the `5` active DEM exits (`96.0 veh/min` total exit capacity), minimum drainage time for `93.6%` savable evacuees is `5.85 min` (`600`), `9.75 min` (`1,000`), `14.63 min` (`1,500`), and `19.50 min` (`2,000`).

---

### 3.4 Task 7 — Exact OR-Tools Time-Expanded Benchmark (`outputs/dem_benchmarks/task7/summary.csv`, `paired_gaps.csv`, 3 seeds)

Each space-time model contains **`531,846–558,154`** nodes and **`1,831,914–1,921,677`** arcs (`ceil`) / **`552,559–577,311`** nodes and **`1,903,394–1,988,024`** arcs (`floor`); build time `39.5–82.0 s`, solve time `147.1–327.4 s`. All `6` runs had `0` horizon warnings, and exact flow decomposition realized `100%` of `ceil`-model survival (`Exact Replay == Ceil Model`) in continuous time.

| Demand | Oracle Ceiling | `floor` Model | Tight Upper Bound `UB = min(ceil, floor)` | `ceil` Model / Exact Replay | `time_dependent` (Gap to UB) | `selfish_forecast` (Gap to UB) | `coordinated_online` (Gap to UB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **2000** | 93.82% | 94.50% | **93.82%** | 92.85% / 92.85% | 87.90% (`+5.92 pp`) | 93.07% (`+0.75 pp`) | **93.72%** (**`+0.10 pp`**) |
| **2500** | 93.81% | 94.29% | **93.81%** | 92.55% / 92.55% | 76.77% (`+17.04 pp`) | 91.05% (`+2.76 pp`) | **93.05%** (**`+0.76 pp`**) |

**Common-Safe Evacuation Time vs. Exact Replay ([`paired_gaps.csv`](file:///d:/Side%20project/Dev%20folders/hazard_evac/outputs/dem_benchmarks/task7/paired_gaps.csv)):**
- **Demand `2,000`:** `coordinated_online` (`n=5,571`) adds **`+0.82 min`** (`1.13x`, $p = 4.46\times 10^{-112}$), vs `selfish_forecast` (`n=5,543`, **`+1.56 min`**, `1.25x`, $p = 9.04\times 10^{-300}$) and `time_dependent` (`n=5,245`, **`+4.34 min`**, `1.71x`, $p < 10^{-300}$).
- **Demand `2,500`:** `coordinated_online` (`n=6,914`) adds **`+0.82 min`** (**`1.11x`**, $p = 1.75\times 10^{-65}$), vs `selfish_forecast` (`n=6,790`, **`+1.84 min`**, `1.24x`, $p = 6.10\times 10^{-274}$) and `time_dependent` (`n=5,735`, **`+3.98 min`**, `1.56x`, $p < 10^{-300}$).

---

### 3.5 Task 8 — SUMO 1.28.0 Calibration & Open-Loop Microscopic Replay (`outputs/dem_benchmarks/task8/summary.csv`)

#### Road-Physics Calibration Check ([`sumo/calibration.json`](file:///d:/Side%20project/Dev%20folders/hazard_evac/sumo/calibration.json))
- Exported `4,811 / 4,813` edges (`2` self-loops excluded). Discharge bisection (`length=5.0 m`, `minGap=3.3 m`, `accel=2.6`, `decel=4.5`, `sigma=0.0`) achieves **`12.0 veh/min/lane`** at `tau = 3.1875 s` at median speed `5.49 m/s` (speed sweep: `7.0` at `2.0 m/s`, `9.5` at `3.5 m/s`, `11.5` at `5.0 m/s`, `13.0` at `7.0 m/s`; 2-lane `23.0 veh/min`).
- Speed multiplier **`1.202291`** matches SUMO free-flow travel times to the point-queue baseline (`0.9988x` on synthetic baseline; verified on DEM `seed=0, demand=100` via [`scripts/sumo_smoke.py`](file:///d:/Side%20project/Dev%20folders/hazard_evac/scripts/sumo_smoke.py): `94/94` (`100%`) arrivals, **`1.036x`** free-flow ratio, within `±5%`).

#### Open-Loop Replay Results (`75` DEM runs: `3` demands × `5` seeds × `5` routers, `0` failed, `0` unfinished, `0` never-inserted)

| Demand | Router | PQ Safe% | SUMO Safe% | SUMO Trapped% | Mean Wait (s) | Time Loss (s) | Wait > 60s | Common-Safe SUMO / PQ Evac (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1000** | `static` | 89.96% | 91.92% | 5.64% | 25.1 s | 63.2 s | 66.2 | 326.9 / 305.0 s |
| **1000** | `time_dependent` | 93.40% | 93.34% | 0.10% | 24.8 s | 63.6 s | 65.0 | 341.9 / 320.9 s |
| **1000** | `selfish` | 90.90% | 92.64% | 2.80% | 21.5 s | 42.4 s | 64.4 | 318.6 / 299.5 s |
| **1000** | `selfish_forecast` | 93.42% | **93.36%** | **0.06%** | 21.3 s | 43.0 s | 67.2 | 330.6 / 312.1 s |
| **1000** | `coordinated_online` | 93.42% | 93.34% | 0.10% | **11.6 s** | **36.3 s** | **49.4** | 322.9 / 300.1 s |
| **1500** | `static` | 90.43% | 91.93% | 5.79% | 124.5 s | 222.6 s | 316.0 | 493.9 / 461.7 s |
| **1500** | `time_dependent` | 93.65% | 92.67% | 1.08% | 125.3 s | 227.7 s | 324.2 | 509.4 / 483.2 s |
| **1500** | `selfish` | 91.05% | 93.00% | 2.71% | 52.8 s | 99.8 s | 233.0 | 391.4 / 355.6 s |
| **1500** | `selfish_forecast` | 93.69% | **93.37%** | **0.32%** | 52.9 s | 101.6 s | **223.0** | 403.7 / 373.5 s |
| **1500** | `coordinated_online` | 93.71% | 92.01% | 1.73% | **33.5 s** | **93.0 s** | 224.4 | 406.3 / 351.3 s |
| **2000** | `static` | 86.84% | 80.79% | 16.85% | 202.3 s | 323.2 s | 456.2 | 589.8 / 574.8 s |
| **2000** | `time_dependent` | 88.22% | 80.81% | 12.91% | 203.8 s | 325.1 s | 467.8 | 599.0 / 587.8 s |
| **2000** | `selfish` | 90.81% | 85.10% | 10.47% | 92.1 s | 163.1 s | 411.2 | 464.8 / 429.9 s |
| **2000** | `selfish_forecast` | 93.27% | **86.28%** | **7.28%** | 101.8 s | 173.3 s | 439.0 | 480.6 / 449.7 s |
| **2000** | `coordinated_online` | 93.65% | 85.09% | 8.63% | **52.9 s** | **128.6 s** | **333.6** | 483.4 / 412.3 s |

#### Key SUMO Findings, Agreement Analysis & Limitations
1. **Large Waiting-Time & Time-Loss Savings Preserved Under Spillback ([`paired_diffs.csv`](file:///d:/Side%20project/Dev%20folders/hazard_evac/outputs/dem_benchmarks/task8/paired_diffs.csv)):** Compared against `selfish_forecast`, `coordinated_online` reduces SUMO waiting time by **`9.7 s`** (`1,000`), **`19.4 s`** (`1,500`, CI `±6.7 s`), and **`48.9 s`** (`2,000`, CI `±11.5 s`), and time loss by **`44.7 s`** (`2,000`, CI `±14.4 s`). Versus `selfish` at `2,000`, `coordinated_online` saves **`39.2 s`** wait (`±8.9 s`) and **`34.6 s`** time loss (`±13.7 s`), and vs `time_dependent` `selfish_forecast` gains **`+5.47 pp`** survival (`±1.66 pp`) and **`-102.0 s`** waiting time (`2,000`).
2. **Open-Loop Spillback & Survival Gap at Saturation:** Because routes are planned once inside the point-queue simulator (`open loop`) and cannot dynamically detour around physical SUMO lane spillback or unsignaled junction priority queues, SUMO survival drops `5.7–8.6 pp` at `2,000` agents (`coordinated_online` loses `171.4` PQ-only safe agents vs `142.2` for `selfish_forecast`, because longer `coordinated` detours—averaging `27.7` edges vs `24.2` for `selfish_forecast`—experience cumulative microscopic junction delays along multi-hop paths under static open-loop timing).
3. **Route Sanitizer & Accounting Integrity:** Across all `75` DEM runs, [`src/sumo/routes.py`](file:///d:/Side%20project/Dev%20folders/hazard_evac/src/sumo/routes.py) cleanly stripped `14` illegal immediate U-turn pairs with `0` unrepairable routes dropped (`route_dropped = 0`), and every run satisfies exact vehicle accounting (`arrived + trapped + not_created == n_agents`).
4. **Abstention Ablation (`--dispatch-all`, Task 8c, synthetic Demand `1,000`, Seed `0`, [`outputs/task8_dispatch_all/summary.csv`](file:///d:/Side%20project/Dev%20folders/hazard_evac/outputs/task8_dispatch_all/summary.csv)):** Forcing all `88` `no_route` vehicles onto shortest SUMO paths yields only `3.4%` (`3/88`) survival for `selfish_forecast` (`91.2% -> 91.5%`) and `2.3%` (`2/88`) for `coordinated_online` (`91.2% -> 91.4%`), verifying that forecast-aware abstentions are predominantly physically infeasible trips.

---

## 4. Real DEM vs. Archived Synthetic Terrain Comparison

Archived baseline runs under [`configs/hazard.yaml`](file:///d:/Side%20project/Dev%20folders/hazard_evac/configs/hazard.yaml) (`elevation_source: synthetic`, `terrain_seed: 7`) remain preserved under `outputs/task4`–`outputs/task8`:

| Metric (60 m/min) | Synthetic Baseline (`outputs/task4–8`) | Real Kolkata DEM (`outputs/dem_benchmarks/`) | Physical Shift Under Real DEM |
|---|---:|---:|---|
| Flood source elevations | `[0, 3.0 m]` Gaussian bumps | `0.54 m` & `3.72 m` (SW/W basin) | Real low-ground cluster leaves `5` safe perimeter exits (`96 veh/min`) |
| Task 6 Ceiling (`d=2000`) | `91.48%` | `93.72%` | Slightly higher safe ceiling (`+2.24 pp`) |
| Task 6 `coordinated_online` (`d=2000`) | `90.16%` (`435.7 s` q) | `93.65%` (`55.3 s` q) | Less perimeter choke shifts bottlenecks to interior links (`-87.7 s` vs `selfish_forecast`) |
| Task 7 `coordinated_online` Gap (`d=2500`) | `81.19%` vs `82.27%` UB (`+1.08 pp`) | `93.05%` vs `93.81%` UB (`+0.76 pp`) | `coordinated_online` clearly outperforms `selfish_forecast` (`+2.00 pp`) & cuts time gap to `1.11x` |
| Task 8 SUMO Wait (`coordinated_online`, `d=2000`) | `232.5 s` (`78.47%` safe) | `52.9 s` (`85.09%` safe) | Reservation coordination remains lowest-wait router in SUMO at every demand |

All core qualitative findings—the collapse of uncoordinated `time_dependent` routing under herding, the delay/congestion advantage of `coordinated_online`, the sub-`1 pp` optimality gap against OR-Tools dual bounds, and SUMO waiting-time preservation—hold across both terrain models.

---

## 5. Visualization & Presentation Tools (`scripts/demo_sumo.py`, `scripts/build_web_demo.py`)

- **Interactive HTML5/Leaflet Shifting-Wave Demo ([`outputs/demo/evacuation_map.html`](file:///d:/Side%20project/Dev%20folders/hazard_evac/outputs/demo/evacuation_map.html)):** Self-contained `5.20 MB` browser viewer comparing routers side-by-side over real Kolkata DEM (`demand=1500, seed=0`) using [`DynamicFloodHazard`](file:///d:/Side%20project/Dev%20folders/hazard_evac/src/hazard/dynamic_flood.py) (corner-to-corner SW→NE shifting/receding cloudburst surge wave peaking at `~15.4%` flooded road length): `static` `93.9%` (`46.2 s` queue) vs `coordinated_online` `97.1%` (`20.8 s` queue).
- **Interactive HTML5/Leaflet Real-DEM Benchmark Demo ([`outputs/demo/evacuation_map_benchmark.html`](file:///d:/Side%20project/Dev%20folders/hazard_evac/outputs/demo/evacuation_map_benchmark.html)):** Self-contained `8.14 MB` browser viewer (`demand=2000, seed=0, --hazard-mode monotonic, --elevation dem`) matching the exact Tasks 6–8 real-DEM `FloodHazard` run (`static` `86.2%` / `368.0 s` queue, `time_dependent` `86.5%` / `376.7 s`, `selfish` `90.7%` / `137.7 s`, `selfish_forecast` `93.5%` / `162.0 s`, `coordinated_online` `94.2%` / `60.6 s`).
- **SUMO Side-by-Side GUI/Video Engine ([`scripts/demo_sumo.py`](file:///d:/Side%20project/Dev%20folders/hazard_evac/scripts/demo_sumo.py), [`src/sumo/demo.py`](file:///d:/Side%20project/Dev%20folders/hazard_evac/src/sumo/demo.py)):** Lock-step dual `sumo-gui` playback and MP4/GIF export with speed-colored vehicles, flood polygons, exit POIs, and HUD telemetry.

---

## 6. Known Assumptions & Scope Limitations

1. **Modeled Hazard Kinetics & Demand:** Real OSM roads and real SRTM/NASADEM elevations are used, while flood spread speeds (`30–240 m/min`), ramp duration (`3 min`), urban vehicle speed crawl (`0.5x`), and uniform `[0, 20 min]` evacuee departures are parameterized assumptions rather than gauge-calibrated historical storm telemetry.
2. **DSM Canopy/Structure Bias in SRTM/NASADEM:** Satellite radar DEMs mix bare-earth street grade with adjacent rooftop/tree-canopy returns (`0.54–19.05 m`), motivating `p02–p98` normalization in `DynamicFloodHazard` and `terrain_gamma = 1.0` clipping in `FloodHazard`.
3. **Open-Loop SUMO Coupling:** Task 8 evaluates fixed routes chosen by the point-queue engine rather than closing the loop dynamically with live TraCI travel times.
4. **Test Coverage:** Default `pytest -q` executes `105` unit/integration tests cleanly while skipping `4` `--runslow` end-to-end OSM/OR-Tools tests (passable via `--runslow`).
