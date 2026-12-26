# Algorithm Explanation

This document explains the core computer vision, traffic density, fairness, and adaptive signal scheduling algorithms implemented in the system in clear academic terms.

---

## 1. Vehicle Detection & Class Filtering (YOLOv8n)

The detector runs pretrained **YOLOv8n** (`models/yolov8n.pt`) on each image/video frame using PyTorch.
- Device selection automatically chooses **CUDA GPU** when available and falls back safely to **CPU**.
- Predictions are filtered to four COCO vehicle classes:
  - `2` → `car`
  - `3` → `motorcycle`
  - `5` → `bus`
  - `7` → `truck`
- Any detection whose confidence falls below the configurable `confidence_threshold` (default `0.35`) is discarded.

---

## 2. Multi-Object Tracking & Duplicate-Free Counting

To avoid counting the same vehicle repeatedly on every video frame:
1. When Ultralytics **ByteTrack** is available, persistent track IDs are passed to `VehicleTracker`.
2. When running without ByteTrack (or with mocked detections), `VehicleTracker` executes a deterministic **IoU + Centroid** matching fallback:
   - Compute Intersection-over-Union (IoU) between each existing track box and every new detection box.
   - If `IoU >= iou_threshold`, assign a match score `1.0 + IoU`.
   - Otherwise, if Euclidean centroid distance `<= max_distance` and classes match, assign a distance-decayed score.
   - Greedily match highest-scoring pairs; unmatched detections start new unique IDs.
3. A vehicle ID is added to `_counted_ids` **once per session**, and `(track_id, direction)` is added to `_counted_dir_pairs` **once per direction**.

---

## 3. Lane Assignment (Point-in-Polygon ROI)

The frame is divided into four configurable normalized polygons (`NORTH`, `EAST`, `SOUTH`, `WEST`) with coordinates in `[0.0, 1.0]` so they work identically at any video resolution.

For each detected vehicle bounding box `(x1, y1, x2, y2)`:
- Compute its ground-contact **anchor point**: `((x1 + x2) / 2, y2)`.
- Test membership inside each lane polygon using the **ray-casting** algorithm.
- Vehicles passing through the central conflict zone fall back to the nearest polygon centroid.

Preset perspectives include `four_way_intersection`, `split_quadrants`, `top_down`, and `single_road_vertical`.

---

## 4. Traffic Density Estimation

For each direction $d \in \{\text{NORTH}, \text{EAST}, \text{SOUTH}, \text{WEST}\}$:

$$\text{density\_percent}(d) = \min\left(100,\; \frac{\text{vehicle\_count}(d)}{\text{lane\_capacity}} \times 100\right)$$

Default congestion thresholds (all configurable in Settings):
- **LOW**: `< 25%`
- **MEDIUM**: `25% – 50%`
- **HIGH**: `50% – 75%`
- **CRITICAL**: `>= 75%`

The overall intersection density is the arithmetic mean across all four approaches.

---

## 5. Waiting-Time Tracking & Anti-Starvation Fairness

If a signal controller used *only* vehicle density, a busy main road could starve a quieter side street indefinitely. To prevent this, `WaitingTimeManager` tracks continuous waiting time $W(d)$ for every direction since its last green phase ended:
- While direction $d$ is **GREEN**, $W(d)$ resets to `0`.
- While direction $d$ is **not GREEN** and vehicles are waiting, $W(d)$ increments by elapsed time $\Delta t$.
- When $W(d) \ge \text{max\_wait\_seconds}$ (default `90 s`), direction $d$ is marked **overdue** and promoted immediately on the next safe transition.

---

## 6. Adaptive Priority Scoring & Dynamic Green Duration

At every phase transition, each candidate direction $d$ receives a composite priority score:

$$S(d) = w_{\text{density}} \cdot \frac{\text{density\_percent}(d)}{100} + w_{\text{count}} \cdot \min\left(\frac{\text{waiting\_count}(d)}{\text{lane\_capacity}},\, 1.0\right) + w_{\text{wait}} \cdot \min\left(\frac{W(d)}{\text{max\_wait\_seconds}},\, 1.5\right)$$

Default weights: $w_{\text{density}} = 0.45$, $w_{\text{count}} = 0.25$, $w_{\text{wait}} = 0.30$.

If $W(d) \ge \text{max\_wait\_seconds}$, an anti-starvation boost of $+2.0 + \frac{W(d) - T_{\max}}{T_{\max}}$ guarantees the overdue lane wins the next cycle.

Once direction $d^*$ is selected, its dynamic green duration is bounded within $[T_{\min}, T_{\max}]$:

$$T_{\text{green}}(d^*) = \text{clamp}\!\left(T_{\min} + \text{round}\big((T_{\max} - T_{\min}) \cdot \text{demand}(d^*)\big),\; T_{\min},\; T_{\max}\right)$$

where:

$$\text{demand}(d^*) = 0.55 \cdot D_{\text{norm}} + 0.30 \cdot C_{\text{norm}} + 0.15 \cdot W_{\text{norm}}$$

---

## 7. Safety State Machine

All transitions operate in **simulation mode only** and enforce:
1. **Mutual Exclusion**: At most one direction may hold `GREEN` or `YELLOW` at any moment.
2. **Mandatory Clearance**: Every switch follows `GREEN → YELLOW → ALL_RED → GREEN`. Even manual overrides transition through yellow and all-red clearance before releasing conflicting traffic.
3. **Safe Stop**: Immediately holds all four signal heads at `RED` until the operator explicitly resumes adaptive mode (which also passes through an `ALL_RED` clearance interval).
