# Plain-Language Project Guide: Smart Flood Evacuation Routing for Kolkata

> **Companion document:** This guide explains our project in everyday language for presentations, non-technical readers, and quick project pitches. For formulas, statistical confidence intervals, *p*-values, and exact code references, see [`reports/technical_report.md`](file:///d:/Side%20project/Dev%20folders/hazard_evac/reports/technical_report.md).

---

## 1. What Is This Project About?

Imagine a sudden cloudburst floods streets in **Tollygunge, Kolkata**, and `1,500` to `2,500` drivers have to leave the neighborhood for safety within 20 minutes.

Most navigation apps fail badly in this situation for two opposite reasons:
1. **Standard GPS (`static`)** plans your route once at the start assuming roads stay dry — so minutes later, drivers run straight into submerged streets.
2. **Smart Flood-Only GPS (`time_dependent`)** knows where the water will spread next, so it sends *everyone* onto the exact same handful of dry main roads. Those narrow streets instantly turn into parking lots — and people stuck in gridlock get overtaken by rising water anyway.

**Our goal:** Build, test, and prove a **coordinated evacuation planner** (`coordinated_online`) that works like *air-traffic control for cars* — spreading evacuees across multiple safe roads ahead of time so nobody piles into the same bottleneck while still dodging the rising flood.

---

## 2. How Our Virtual Kolkata Testbed Works

Instead of testing only on made-up grids, we built a realistic digital model of **Tollygunge** (`22.4985° N, 88.3450° E`, roughly `1.5 km` radius):

- **Real Street Map (`OpenStreetMap`):** `1,958` real intersections and `4,813` road segments totaling **`282.33 km`** of drivable streets, complete with lane counts (`1` to `4` lanes per direction) and realistic city traffic speeds (`half` of free-flow speed limits to reflect evacuation crawl).
- **Real Ground Elevation (`USGS/NASA SRTM & NASADEM`):** Real height measurements at every intersection across Tollygunge (`0.54 m` in the lowest southwest pockets near Adi Ganga up to `19.05 m`, averaging `10.03 m`). Water naturally starts in the lowest pockets (`0.54 m` and `3.72 m`) and spreads faster through low-lying streets.
- **Safe Perimeter Exits:** Five exit gates spaced evenly around the dry outer boundary of the neighborhood (with combined exit road capacity of `96 vehicles/minute`).

> **Honest note on what is real vs. simulated:** The **street layout** and **terrain elevations** are real-world datasets. However, flood speed (`30–240 m/min`), storm timing, and how many cars depart (`100–2,500` over `20` minutes) are controlled simulation settings so we can stress-test emergencies safely and repeatably.

---

## 3. Seven Ways to Guide Evacuees (Tested Head-to-Head)

We tested seven progressively smarter strategies inside the exact same flood scenarios:

| Strategy | Everyday Analogy | What It Misses |
|---|---|---|
| **1. `static`** | Printed paper map checked once at `00:00` | Ignores both future flooding and traffic jams |
| **2. `reactive`** | Driver only turns around after hitting a flooded street | Often trapped on dead-ends with no dry detour left |
| **3. `selfish`** | Standard live traffic app (like Google Maps) | Sees current traffic jams, but doesn't predict where floodwater will be 10 minutes later |
| **4. `time_dependent`** | Flood-forecast GPS | Knows future closures, but sends everyone onto the same "best" road and creates massive jams |
| **5. `selfish_forecast`** | Smart live traffic + flood forecast app | Knows both jams and future floods, *but drivers don't coordinate with each other* |
| **6. `coordinated_online`** *(Our main method)* | **Air-traffic control for cars** — books road exit time-slots as each driver leaves | Doesn't know future departures in advance, though still coordinates everyone who already left |
| **7. Mathematical Ceiling (`OR-Tools`)** | All-knowing scorekeeper with hindsight over every car and second | Not usable in real life (needs future knowledge), so it serves as our **gold-standard benchmark** |

---

## 4. Key Discoveries & Numbers (Why Coordination Matters)

### Finding A: Flood Forecasts Alone Backfire in Crowds
- **When roads are empty** (single-car tests across `200` runs), flood forecasting (`time_dependent`) clearly beats blind GPS (`static`) by `+4.2 percentage points` (`93.2%` vs `89.0%` safe at `60 m/min` flood speed).
- **When `1,500–2,000` cars evacuate together,** `time_dependent` causes massive bottlenecks (`90.5x` peak crowding on narrow `1`-lane streets!). At `2,000` cars, average queue wait hits **`350 seconds` (nearly 6 minutes)** and survival drops to **`88.22%`** — worse than basic live traffic (`selfish` at `90.81%`).

### Finding B: Coordinated Booking Cuts Delays by 60%–84%
At **`2,000` evacuees** (averaged across multiple random scenarios on real Kolkata elevation):
- **`coordinated_online` rescues `93.65%`** of evacuees — virtually tying the theoretical single-car ceiling (`93.72%`), and saving **`+6.8 percentage points` more people** than `static` (`86.84%`).
- Average time stuck in traffic queues drops to **`55.3 seconds`**:
  - **`61%` faster** than uncoordinated smart routing (`selfish_forecast`: `143.0 s`)
  - **`84%` faster** than flood-only routing (`time_dependent`: `350.0 s`)
- Only **`0.04%`** (`11` out of `25,500` car-trips) get caught on a closing road mid-trip, compared to **`8.74%`** (`2,229` cars) under `static` routing.

### Finding C: Proven Nearly Mathematically Optimal (`OR-Tools`)
Even against an all-knowing mathematical optimizer solved over `~1.9 million` time-expanded road links:
- At `2,000` cars, `coordinated_online` (`93.72%`) is within **`0.10 percentage points`** of the mathematical upper limit (`93.82%`).
- Even under extreme **`2,500`-car overload**, `coordinated_online` (`93.05%`) stays within **`0.76 percentage points`** of the mathematical ceiling (`93.81%`), beats `selfish_forecast` (`91.05%`), and finishes trips only **`1.11x`** slower than the theoretical optimum.

### Finding D: Realistic Bumper-to-Bumper Stress Check (`SUMO`)
Our fast Python simulator stacks waiting cars neatly at road exits ("point queues"), which ignores physical street lengths. To check whether real physical **gridlock and intersection blocking** breaks our findings, we replayed `75` full runs inside **SUMO 1.28.0**, a microscopic traffic simulator where cars brake, accelerate, yield at intersections, and physically fill up streets:
- **Wait times stay dramatically lower:** `coordinated_online` still cuts average waiting time roughly in **half** at every demand level (`11.6 s` vs `21.3 s` at `1,000` cars; `33.5 s` vs `52.9 s` at `1,500`; `52.9 s` vs `101.8 s` at `2,000`, and `~4x` lower than `static`/`time_dependent` at `202–204 s`).
- **Physical spillback reduces survival everywhere at peak crowding:** Because vehicles in this SUMO test cannot change routes mid-drive (`open-loop replay`) when an intersection backs up, survival at `2,000` cars drops `~6–9 percentage points` across all methods (`selfish_forecast` `86.3%`, `selfish` `85.1%`, `coordinated_online` `85.1%`, vs `time_dependent`/`static` `80.8%`).

---

## 5. Interactive Visual Demos You Can Open & Record

You can open any of these self-contained HTML map files directly in Chrome or Edge (no server or coding needed) and click **`Record Video`** in the top bar to save an `.mp4` / `.webm` clip:

1. **Main Benchmark Demo — [`outputs/demo/evacuation_map_benchmark.html`](file:///d:/Side%20project/Dev%20folders/hazard_evac/outputs/demo/evacuation_map_benchmark.html):**
   Shows the exact `2,000`-car real-DEM benchmark (`static` `86.2%` / `368 s` wait vs `coordinated_online` `94.2%` / `60.6 s` wait). *(Best viewed between `00:00` and `25:00`, while cars are actively evacuating.)*
2. **Realistic Moving Cloudburst (`2,000` cars) — [`outputs/demo/evacuation_map_dynamic_2000.html`](file:///d:/Side%20project/Dev%20folders/hazard_evac/outputs/demo/evacuation_map_dynamic_2000.html):**
   Shows a bounded flood wave starting in the low-lying SW corner, slowly drifting NE across real Kolkata topography, and draining away (`static` `94.5%` / `160.4 s` wait vs `coordinated_online` `97.4%` / `30.6 s` wait).
3. **Moving Cloudburst (`1,500` cars) — [`outputs/demo/evacuation_map.html`](file:///d:/Side%20project/Dev%20folders/hazard_evac/outputs/demo/evacuation_map.html):**
   Lighter `1,500`-car version of the shifting & draining storm demo (`static` `93.9%` vs `coordinated_online` `97.1%`).

---

## 6. What Is Still Missing & Future Next Steps

1. **AI / Reinforcement Learning Router (`Method #6`):** A machine-learning agent trained in Gymnasium + Stable-Baselines3 was part of the long-term plan and has not been built yet.
2. **Live Detouring Inside SUMO (`Closed-Loop`):** Currently cars follow pre-planned routes inside SUMO; letting `coordinated_online` and `selfish_forecast` adapt live to physical bumper-to-bumper spillback is the next natural engineering step.
3. **Real Drainage & Rainfall Calibration:** Pairing our real street map + real NASA terrain with actual Kolkata rainfall/drainage depth data (or bare-earth LiDAR ground filtering to strip building heights out of satellite elevation).
4. **Imperfect Weather Forecasts & Partial Driver Compliance:** Testing what happens when flood predictions are noisy/late or when `20%–30%` of drivers ignore coordinated routing advice.
5. **Traffic Lights, Contraflow Lanes & Two-Wheelers:** Modeling traffic signals, opening opposite lanes outward for emergency contraflow, and mixing buses/motorcycles/pedestrians.
