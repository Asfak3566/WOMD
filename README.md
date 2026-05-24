# Waymo Open Motion Dataset — Extraction, Visualization & Verification

<div align="center">

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Dataset: WOMD](https://img.shields.io/badge/Dataset-Waymo%20Open%20Motion-4285F4)](https://waymo.com/open/data/motion/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Thesis: THI](https://img.shields.io/badge/Thesis-THI%202026-orange)](https://github.com/Asfak3566)

**Part of the ZS-Infra 3D Thesis Project — Technische Hochschule Ingolstadt (THI)**

</div>

---

## Overview

This repository documents the complete pipeline for **downloading, extracting, and visualizing** the [Waymo Open Motion Dataset (WOMD)](https://waymo.com/open/data/motion/) as used in the ZS-Infra 3D thesis project.

The pipeline converts raw Waymo `.tfrecord` scenario shards into structured NumPy arrays that feed the monocular 3D localization models (A → D).

---

## Dataset Illustration

<div align="center">
<img src="WOMD.png" alt="Waymo Open Motion Dataset — top-down scene map" width="800"/>

*Top-down Bird's-Eye View of a WOMD scenario: vehicle (blue), pedestrian (green), and cyclist (orange) tracks overlaid on the road graph (lane lines, crosswalks, stop signs).*
</div>

---

## Comprehensive Verification Video

The video below shows the **end-to-end verification pipeline**: raw WOMD scenario parsing → road-graph rendering → per-agent trajectory animation → occlusion scoring → traffic-signal state overlay.

> **[comprehensive_verification.mp4](comprehensive_verification.mp4)** — click to play (45 MB, rendered at 10 Hz)

> GitHub renders the video inline on the file page. To play locally:
> ```bash
> mpv comprehensive_verification.mp4
> ```

---

## Pipeline Overview

```
WOMD .tfrecord shards
        │
        ▼
 src/process_scenario_shards.py
   • Parses protobuf with waymo_minimal_pb2 (no full SDK needed)
   • Extracts per-track: position, heading, velocity, acceleration,
     size, occlusion score, traffic-signal state, lane context
   • Output: training_json.npy  (327 scenes × N tracks × T frames)
        │
        ▼
 src/generate_scenewise_data.py
   • Sliding-window segmentation (T=12 frames, stride=1)
   • Virtual overhead camera projection
   • ShapeNet mesh alignment per agent
   • Output: dataset_cache/  (.npy shards)
        │
        ▼
 src/extract_waymo_multi_agent.py
   • Multi-agent sample builder
   • 29D per-agent feature vector (position, heading, velocity,
     bbox 2D, BEV grid coords, occlusion, traffic context)
   • Output: agent tensors + BEV grid for Model D training
        │
        ▼
 src/visualize_scenes.py
   • Full scene renderer: road lines, crosswalks, stop signs,
     traffic signals, occlusion overlay, per-class colour coding
   • Produces per-frame PNG + stitches to verification video
```

---

## Extracted Feature Layout

### Per-agent feature vector (`extract_waymo_multi_agent.py`, D_a = 29)

| Index | Feature | Description |
|-------|---------|-------------|
| 0–1 | `x_ego, y_ego` | BEV position relative to scene centroid (m) |
| 2–3 | `cos_h, sin_h` | Heading decomposed (no ±π jump) |
| 4–5 | `vx, vy` | Velocity components (m/s) |
| 6–7 | `ax, ay` | Acceleration components (m/s²) |
| 8–10 | `l, w, h` | Object dimensions (m) |
| 11–13 | `c_veh, c_ped, c_cyc` | One-hot class label |
| 14 | `visibility` | 1 = visible, 0 = occluded |
| 15 | `occ_score` | 0 = clear → 1 = fully occluded (Waymo label) |
| 16 | `dist_sdc_norm` | Distance to SDC / 100 m |
| 17 | `speed_norm` | Scalar speed / 30 m/s |
| 18–19 | `u_norm, v_norm` | Projected image centre, normalised |
| 20–23 | `x1n,y1n,x2n,y2n` | 2D bbox corners, normalised |
| 24–25 | `bc_x_n, bc_y_n` | Ground contact point / 100 m (depth cue) |
| 26–27 | `bev_r_n, bev_c_n` | BEV grid cell (row, col) / (R, C) |
| 28 | `in_fov` | 1 = agent inside camera FOV |

### Per-track shard fields (`process_scenario_shards.py`)

| Field | Shape | Description |
|-------|-------|-------------|
| `position` | (T, 3) | Global x, y, z (m) |
| `heading` | (T,) | Global yaw (rad) |
| `velocity` | (T, 2) | Global vx, vy (m/s) — SG-smoothed |
| `occlusion_score` | (T,) | Causal occlusion 0→1 |
| `traffic_light_state` | (T,) | TrafficSignalLaneState enum |
| `dist_to_crosswalk` | (T,) | Nearest crosswalk (m) |
| `lane_type` | (T,) | 0=undef / 1=freeway / 2=surface / 3=bike |

---

## Dataset Statistics

| Split | Scenarios | Tracks |
|-------|-----------|--------|
| Training set used | 327 scenes → 64 k samples | ~80 k tracks |
| Urban scenes | ~32 000 samples | — |
| Vehicles | — | ~45 k |
| Pedestrians | — | ~16 k |
| Cyclists | — | ~10 k |

---

## Project Structure

```
WOMD/
├── README.md
├── WOMD.png                          ← dataset illustration
├── comprehensive_verification.mp4    ← end-to-end verification video
├── src/
│   ├── process_scenario_shards.py    ← TFRecord → numpy (main extractor)
│   ├── generate_scenewise_data.py    ← scene segmentation + projection
│   ├── extract_waymo_multi_agent.py  ← multi-agent 29D feature builder
│   ├── extract_driving_multi_agent.py← driving-mode variant
│   ├── visualize_scenes.py           ← BEV renderer + video stitcher
│   ├── validate_dataset.py           ← shard integrity checks
│   ├── waymo_minimal_pb2.py          ← protobuf bindings (no SDK needed)
│   ├── waymo_scene_pb2.py            ← scene protobuf bindings
│   └── waymo_scene.proto             ← .proto schema
└── requirements.txt
```

---

## Quickstart

### 1. Install dependencies

```bash
git clone https://github.com/Asfak3566/WOMD.git
cd WOMD
pip install -r requirements.txt
```

> The extraction scripts use a **custom minimal protobuf** (`waymo_minimal_pb2.py`) — the full Waymo Open Dataset SDK is NOT required for most scripts.  
> Only `generate_scenewise_data.py` uses `waymo_open_dataset`; install it separately if needed.

### 2. Download WOMD shards

Register and download `.tfrecord` shards from the [Waymo Open Dataset portal](https://waymo.com/open/data/motion/).  
Place shards in `downloaded_shards/`.

### 3. Extract trajectories

```bash
# Parse TFRecord shards → training_json.npy
python src/process_scenario_shards.py --shard_dir downloaded_shards/ --out training_json.npy

# Generate scene-wise dataset shards
python src/generate_scenewise_data.py --input training_json.npy --out_dir dataset_cache/

# Build multi-agent feature tensors (for Model D)
python src/extract_waymo_multi_agent.py --input training_json.npy --out_dir dataset_cache/multi_agent/
```

### 4. Visualize a scene

```bash
# Renders all scenes as top-down BEV frames + stitches to MP4
python src/visualize_scenes.py --shard_dir downloaded_shards/ --out_dir outputs/
```

### 5. Validate dataset shards

```bash
python src/validate_dataset.py --shard_dir dataset_cache/master_train_64k_v2/
```

---

## Visualization Features

`visualize_scenes.py` renders:
- **Road graph** — solid / dashed lane lines (yellow = oncoming, white = same-direction), crosswalks, stop signs
- **Agent tracks** — vehicle (blue), pedestrian (green), cyclist (orange) with heading arrows
- **Occlusion overlay** — per-agent occlusion score shaded from clear → red
- **Traffic-signal state** — green / yellow / red circle at each controlled lane
- **Social neighbours** — nearest-5 neighbours highlighted per ego frame

---

## Related Repository

The extracted dataset feeds directly into the **Zero-Shot Monocular 3D** model training pipeline:  
→ [github.com/Asfak3566/Zero-Shot-Monocular-3D-perception-system](https://github.com/Asfak3566/Zero-Shot-Monocular-3D-perception-system)

---

## Citation

```bibtex
@thesis{ashfaq2026zeroshotthi,
  title  = {Zero-Shot Monocular 3D Object Localization from Infrastructure Cameras},
  author = {Ashfaq},
  school = {Technische Hochschule Ingolstadt (THI)},
  year   = {2026},
  note   = {https://github.com/Asfak3566/WOMD}
}
```

---

## License

MIT — see [LICENSE](LICENSE).
