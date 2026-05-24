"""
Waymo Multi-Agent Sample Extractor
====================================
Extracts training samples directly from Waymo trajectory data (training_json.npy)
for a multi-agent transformer with BEV grid.

Data contract
─────────────
Input : training_json.npy
        → 327 scenes
        → each scene: dict of {track_id: track_dict}
        → each track: 15-200 frames at ~10 Hz (stride=2 from 20 Hz Waymo)

Output per sample
─────────────────
  agent_tensor  : float32 (N_max, T, D_a=29)   ← per-agent per-frame features
  target_tensor : float32 (N_max, P,  D_t=8)   ← future P frames to predict
  bev_grid      : float32 (T, R, C, D_g=8)     ← Tesla-style BEV occupancy
  agent_mask    : float32 (N_max,)              ← 1=real agent, 0=padded
  camera        : dict                          ← virtual camera params
  meta          : dict                          ← scene_id, start_t, agent_ids

Agent feature vector layout  D_a = 29
────────────────────────────────────────────────────────────────────────────────
  [0:2]   x_ego, y_ego       BEV position relative to scene centroid  (metres)
  [2:4]   cos_h, sin_h       heading decomposed (smooth, no ±π jump)
  [4:6]   vx, vy             velocity components                       (m/s)
  [6:8]   ax, ay             acceleration components                   (m/s²)
  [8:11]  l, w, h            object dimensions                         (metres)
  [11:14] c_veh,c_ped,c_cyc  one-hot class label
  [14]    visibility         1=visible, 0=occluded   (Waymo label)
  [15]    occ_score          0=clear → 1=heavy occlusion (Waymo label)
  [16]    dist_sdc_norm      distance to SDC, normalised by 100 m
  [17]    speed_norm         scalar speed / 30 m/s
  [18:20] u_norm, v_norm     projected image centre, normalised by (W, H)
  [20:24] x1n,y1n,x2n,y2n   2D bbox corners, normalised by (W, H, W, H)
  [24:26] bc_x_n, bc_y_n    BCinG ground point / 100 m  (depth cue)
  [26:28] bev_r_n, bev_c_n  BEV cell (row, col) / (R, C)  (grid position)
  [28]    in_fov             1=agent inside camera FOV trapezoid

Target vector layout  D_t = 8  (per future frame)
────────────────────────────────────────────────────────────────────────────────
  [0:2]   x_ego, y_ego       future BEV position relative to centroid (metres)
  [2:4]   cos_h, sin_h       future heading
  [4:6]   vx, vy             future velocity                           (m/s)
  [6]     occ_score          future occlusion score
  [7]     visibility         future visibility flag

BEV grid cell layout  D_g = 8
────────────────────────────────────────────────────────────────────────────────
  [0] occupancy     0=free, 1=occupied
  [1] class         0=free, 1=vehicle, 2=pedestrian, 3=cyclist
  [2] vx            agent velocity x at this cell
  [3] vy            agent velocity y at this cell
  [4] state         1=OBSERVED, 2=PREDICTED(tiger), 3=FREE
  [5] confidence    observation confidence (decays 0.85^k under PREDICTED)
  [6] alpha         visibility fraction = 1 - occ_score
  [7] danger        PENTA-GRID danger rung 0-5
"""

import os
import sys
import warnings
import random
import copy
from multiprocessing import Pool, freeze_support

import numpy as np
from tqdm import tqdm
from scipy.spatial.transform import Rotation as ScipyR
from matplotlib.path import Path as MPath

# ── project paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = "/home/ashfaq/Downloads/THESIS/twoDthreeDnet_code_for_Thesis (1)"
sys.path.insert(0, os.path.join(PROJECT_ROOT, "twoDthreeDnet/required_code"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "twoDthreeDnet/dataset_generation"))

# ── global config ──────────────────────────────────────────────────────────────
WAYMO_NPY  = os.path.join(PROJECT_ROOT,
             "twoDthreeDnet/dataset_generation/from_waymo/training_json.npy")
OUTPUT_DIR = os.path.join(PROJECT_ROOT,
             "twoDthreeDnet/required_code/dataset_cache/waymo_multi_agent")

T           = 12        # observation frames
P           = 4         # prediction frames
STRIDE      = 2         # downsample from 20Hz → 10Hz
N_MAX       = 16        # max agents per sample (pad to this)
D_A         = 29        # agent feature dim
D_T         = 8         # target feature dim
D_G         = 8         # BEV grid feature dim

CELL_M      = 3.0       # BEV cell size in metres
DEPTH_M     = 90.0      # BEV depth  (y direction, metres in front of camera)
LAT_M       = 90.0      # BEV lateral (x direction, ±45 m)
BEV_R       = int(np.ceil(DEPTH_M / CELL_M))   # 30 rows
BEV_C       = int(np.ceil(LAT_M   / CELL_M))   # 30 cols

CONF_DECAY  = 0.85      # tiger confidence decay per frame
WINDOW_STRIDE = 6       # slide window every N frames to create samples
TOTAL_SAMPLES = 64_000
NUM_WORKERS   = 4
SHARD_SIZE    = 1_000
SEED          = 42

# BEV state codes
OBS, PRED, FREE_STATE = 1, 2, 3

# Class mapping: Waymo 0=vehicle 1=ped 2=cyclist
CLASS_NAME = {0: 'vehicle', 1: 'pedestrian', 2: 'cyclist'}


# ══════════════════════════════════════════════════════════════════════════════
# Camera helpers
# ══════════════════════════════════════════════════════════════════════════════

def build_camera(rng,
                 image_size=(1920, 1080),
                 pitch_range=(20.0, 35.0),
                 roll_range=(-4.0, 4.0),
                 height_range=(6.5, 9.0),
                 focal_range=(930.0, 1000.0),
                 x_range=90.0):
    """
    Sample a virtual pinhole camera.

    Returns dict with:
        iTc    : (3,3) intrinsic matrix
        cTg    : (4,4) camera-from-ground extrinsic
        gTc    : (4,4) inverse — ground-from-camera
        W, H   : image dimensions
        focal, pitch, roll, height
        ground_fov : (4,2) trapezoid corners on ground plane
    """
    W, H   = image_size
    pitch  = rng.uniform(*pitch_range)
    roll   = rng.uniform(*roll_range)
    height = rng.uniform(*height_range)
    focal  = rng.uniform(*focal_range)

    iTc = np.array([[focal, 0.0, W / 2.0],
                    [0.0, focal, H / 2.0],
                    [0.0,   0.0,     1.0]], dtype=np.float64)

    camera_iso = ScipyR.from_euler('XZY', [-90, 0, 90], degrees=True)
    rot = ScipyR.from_euler('ZYX', [0, pitch, roll], degrees=True)
    gTc = np.eye(4, dtype=np.float64)
    gTc[:3, :3] = (rot * camera_iso).as_matrix()
    gTc[2, 3]   = height
    cTg = np.linalg.inv(gTc)

    # Ground trapezoid — 4 image corners projected to Z=0
    image_corners = np.array([[0,     0,     1],
                               [W - 1, 0,     1],
                               [W - 1, H - 1, 1],
                               [0,     H - 1, 1]], dtype=np.float64)
    ground_fov = _project_corners_to_ground(iTc, gTc, image_corners, x_range)

    return dict(iTc=iTc, cTg=cTg, gTc=gTc,
                W=W, H=H, focal=focal,
                pitch=pitch, roll=roll, height=height,
                ground_fov=ground_fov)


def _project_corners_to_ground(iTc, gTc, image_corners, x_range):
    """Project 4 image corners to the Z=0 ground plane."""
    rays_cam   = (np.linalg.inv(iTc) @ image_corners.T).T       # (4, 3)
    rays_world = (gTc[:3, :3] @ rays_cam.T).T                   # (4, 3)
    cam_origin = gTc[:3, 3]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = -cam_origin[2] / rays_world[:, 2]
    ground = cam_origin + rays_world * t[:, None]
    pts = ground[:, :2].copy()

    # clamp far points
    for idx, other in [(0, 3), (1, 2)]:
        x0, y0 = pts[idx]
        if x0 < 0 or x0 > x_range:
            dx = pts[other, 0] - x0
            dy = pts[other, 1] - y0
            if abs(dx) > 1e-9:
                t_clamp = (x_range - x0) / dx
                pts[idx] = [x_range, y0 + t_clamp * dy]
    return pts


def project_point_to_image(xyz_world, camera):
    """
    Project one 3-D world point (x,y,z) → normalised image (u,v).
    Returns (u_norm, v_norm, in_front) where in_front=True if z_cam > 0.

    NOTE: u_norm/v_norm may be outside [0,1] for points outside image bounds.
    The caller decides whether to clip or discard.
    """
    h = np.array([xyz_world[0], xyz_world[1], xyz_world[2], 1.0])
    cp = (camera['cTg'] @ h)[:3]           # camera-frame coords
    if cp[2] <= 0:
        return 0.0, 0.0, False             # behind camera
    px = camera['iTc'] @ cp
    u  = px[0] / px[2]
    v  = px[1] / px[2]
    return u / camera['W'], v / camera['H'], True   # always valid if in front


def project_box_to_image(pos, heading, size, camera):
    """
    Project the 8 corners of a 3-D oriented bounding box to image.

    Fix: collect ALL corners that are in front of the camera (z_cam > 0),
    regardless of whether they fall inside the image frame.  Then clip the
    resulting 2-D bbox to [0,1].  This handles tall/close objects whose
    corners extend beyond the image boundary — common in traffic cameras.

    Returns:
        bbox2d   : (4,)  [x1_norm, y1_norm, x2_norm, y2_norm]  clipped [0,1]
        center_uv: (2,)  [u_norm, v_norm]   of box centre
        valid    : bool  True if the centre is in front of camera (z_cam > 0)
    """
    l, w, h = size
    l2, w2, h2 = l / 2, w / 2, h / 2
    corners_obj = np.array([
        [ l2,  w2,  h2], [ l2, -w2,  h2], [-l2, -w2,  h2], [-l2,  w2,  h2],
        [-l2,  w2, -h2], [-l2, -w2, -h2], [ l2, -w2, -h2], [ l2,  w2, -h2],
    ], dtype=np.float64)

    c, s = np.cos(heading), np.sin(heading)
    R2d  = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
    corners_world = (R2d @ corners_obj.T).T + pos[:3]

    # Collect corners in front of camera — do NOT filter by image bounds
    us, vs = [], []
    for cr in corners_world:
        u_n, v_n, in_front = project_point_to_image(cr, camera)
        if in_front:
            us.append(u_n)
            vs.append(v_n)

    # Project centre
    u_c, v_c, centre_valid = project_point_to_image(pos[:3], camera)
    if not centre_valid:
        return np.zeros(4, np.float32), np.zeros(2, np.float32), False

    if not us:
        # Centre is valid but all corners behind camera — use centre as degenerate box
        us, vs = [u_c], [v_c]

    # Clip to [0, 1] — points outside image are clamped, not discarded
    x1n = float(np.clip(min(us), 0.0, 1.0))
    y1n = float(np.clip(min(vs), 0.0, 1.0))
    x2n = float(np.clip(max(us), 0.0, 1.0))
    y2n = float(np.clip(max(vs), 0.0, 1.0))

    return (np.array([x1n, y1n, x2n, y2n], np.float32),
            np.array([u_c, v_c],            np.float32),
            True)


def bcing_ground_point(bbox2d_norm, camera):
    """
    BCinG: cast the bottom-centre pixel of the 2-D box onto the Z=0 ground.
    Returns (bc_x, bc_y) in metres (ego-frame).

    Formula:
        pixel (u,v) → ray in camera frame → rotate to world → intersect Z=0
    """
    W, H = camera['W'], camera['H']
    u = ((bbox2d_norm[0] + bbox2d_norm[2]) / 2.0) * W
    v = bbox2d_norm[3] * H                         # bottom edge

    pixel_h = np.array([u, v, 1.0])
    ray_cam  = np.linalg.inv(camera['iTc']) @ pixel_h
    ray_w    = camera['gTc'][:3, :3] @ ray_cam
    cam_orig = camera['gTc'][:3, 3]

    if abs(ray_w[2]) < 1e-8:
        return 0.0, 0.0
    t = -cam_orig[2] / ray_w[2]
    if t < 0:
        return 0.0, 0.0
    gp = cam_orig + t * ray_w
    return float(gp[0]), float(gp[1])


# ══════════════════════════════════════════════════════════════════════════════
# BEV grid
# ══════════════════════════════════════════════════════════════════════════════

def xy_to_cell(x, y):
    """BEV (x,y) in metres → (row, col) or None if outside grid."""
    r = int(y / CELL_M)
    c = int((x + LAT_M / 2.0) / CELL_M)
    if 0 <= r < BEV_R and 0 <= c < BEV_C:
        return r, c
    return None


def rasterize_box(x, y, l, w, theta):
    """
    Return list of unique (r, c) cells covered by the oriented box.
    Uses tight AABB of rotated corners (fast, conservative).
    """
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    pts = np.array([
        [cos_t * hx - sin_t * hy + x, sin_t * hx + cos_t * hy + y]
        for hx, hy in [(l/2, w/2), (l/2, -w/2), (-l/2, -w/2), (-l/2, w/2)]
    ])
    xmn, ymn = pts.min(0)
    xmx, ymx = pts.max(0)
    cells = []
    for xi in np.arange(xmn, xmx + CELL_M, CELL_M):
        for yi in np.arange(ymn, ymx + CELL_M, CELL_M):
            rc = xy_to_cell(xi, yi)
            if rc is not None and rc not in cells:
                cells.append(rc)
    return cells


def build_bev_grid(agents_for_grid):
    """
    Build BEV grid (T, R, C, D_G) from a list of per-agent state dicts.

    agents_for_grid: list of dicts, each with keys:
        position   : (T, 3)   ego-frame BEV position
        velocity   : (T, 2)   vx, vy
        size       : (3,)     l, w, h
        heading    : (T,)     yaw angle
        in_fov     : (T,)     bool
        occ_score  : (T,)     [0,1]
        cls        : int      0=veh 1=ped 2=cyc
        confidence : (T,)     [0,1]
    """
    grid = np.zeros((T, BEV_R, BEV_C, D_G), dtype=np.float32)
    grid[..., 4] = FREE_STATE   # default: FREE

    for t in range(T):
        # Sudoku: sort by confidence descending — high-conf agent claims first
        agents_sorted = sorted(agents_for_grid,
                               key=lambda a: a['confidence'][t], reverse=True)

        for a in agents_sorted:
            x, y    = a['position'][t, 0], a['position'][t, 1]
            l, w    = a['size'][0], a['size'][1]
            theta   = a['heading'][t]
            vel     = a['velocity'][t, :2]
            conf    = float(a['confidence'][t])
            occ     = float(a['occ_score'][t])
            cls     = int(a['cls'])
            state   = OBS if a['in_fov'][t] else PRED

            # PENTA-GRID danger rung (Game 5)
            danger = 0
            if not a['in_fov'][t]:          danger += 1
            if occ > 0.5:                   danger += 1
            if occ > 0.8:                   danger += 1

            for r, c in rasterize_box(x, y, l, w, theta):
                # Sudoku conflict resolution: only overwrite if cell is free
                # or incoming agent has higher confidence
                if grid[t, r, c, 4] == FREE_STATE or conf > grid[t, r, c, 5]:
                    grid[t, r, c, 0] = 1.0
                    grid[t, r, c, 1] = float(cls + 1)  # 0=free → shift by 1
                    grid[t, r, c, 2] = float(vel[0])
                    grid[t, r, c, 3] = float(vel[1])
                    grid[t, r, c, 4] = float(state)
                    grid[t, r, c, 5] = conf
                    grid[t, r, c, 6] = 1.0 - occ       # alpha = 1 - occ_score
                    grid[t, r, c, 7] = float(min(danger, 5))
    return grid


# ══════════════════════════════════════════════════════════════════════════════
# Scene-level sample builder
# ══════════════════════════════════════════════════════════════════════════════

def _build_scene_sample(scene, t_start, camera, rng):
    """
    Core extraction function: one scene + one time window → one sample.

    Steps
    ─────
    1.  Collect agents active for the full [T+P] window.
    2.  Centre all positions at scene centroid (mid-frame).
    3.  Apply ONE shared random rotation (preserves inter-agent distances).
    4.  Project each agent's box to the virtual camera → 2D bbox + BCinG.
    5.  Compute per-agent BEV state with tiger confidence decay.
    6.  Build BEV grid (Sudoku + PENTA-GRID danger).
    7.  Pack into fixed-size padded tensors.
    """
    needed  = (T + P) * STRIDE
    indices = [t_start + i * STRIDE for i in range(T + P)]

    # ── 1. collect active agents ───────────────────────────────────────────────
    agents_raw = []
    for tid, track in scene.items():
        pos = np.array(track['position'])
        if all(idx < len(pos) for idx in indices):
            agents_raw.append({
                'tid':       tid,
                'position':  pos[indices].copy(),          # (T+P, 3)
                'heading':   np.array(track['heading'])[indices].copy(),
                'velocity':  np.array(track['velocity'])[indices].copy(),
                'accel':     np.array(track['acceleration'])[indices].copy(),
                'size':      np.array(track['size']).copy(),
                'cls':       int(track['class']),
                'vis':       np.array(track['visibility_mask'])[indices].copy(),
                'occ':       np.array(track['occlusion_score'])[indices].copy(),
                'dist_sdc':  np.array(track['distance_to_sdc'])[indices].copy(),
                'speed':     np.linalg.norm(
                                 np.array(track['velocity'])[indices], axis=1),
            })
    if len(agents_raw) < 2:
        return None

    # ── 2. compute scene centroid at mid-frame (observation window only) ───────
    mid = T // 2
    positions_mid = np.stack([a['position'][mid] for a in agents_raw])   # (N,3)
    centroid = positions_mid.mean(axis=0)
    centroid[2] = 0.0

    for a in agents_raw:
        a['position'] = a['position'] - centroid[None, :]

    # ── 3. shared random rotation ──────────────────────────────────────────────
    angle = rng.uniform(0, 2 * np.pi)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    R2d = np.array([[cos_a, -sin_a], [sin_a, cos_a]])

    for a in agents_raw:
        a['position'][:, :2] = (R2d @ a['position'][:, :2].T).T
        a['heading'] = np.arctan2(
            np.sin(a['heading'] + angle),
            np.cos(a['heading'] + angle)
        )

    # ── 4. find camera offset so scene centre lands in FOV ────────────────────
    fov_path = MPath(camera['ground_fov'])
    mn, mx   = camera['ground_fov'].min(0), camera['ground_fov'].max(0)
    offset   = None
    for _ in range(60):
        ox = rng.uniform(mn[0], mx[0])
        oy = rng.uniform(mn[1], mx[1])
        if fov_path.contains_points(np.array([[ox, oy]]))[0]:
            offset = np.array([ox, oy, 0.0])
            break
    if offset is None:
        return None

    for a in agents_raw:
        a['position'] = a['position'] + offset[None, :]

    # sort agents by distance at mid-frame (nearest first → most important)
    agents_raw.sort(key=lambda a: np.linalg.norm(a['position'][mid, :2]))
    agents_raw = agents_raw[:N_MAX]
    N = len(agents_raw)

    # ── 5. per-agent camera projection + BEV state ────────────────────────────
    W, H = camera['W'], camera['H']

    for a in agents_raw:
        # in_fov: is the agent's BEV position inside the camera trapezoid?
        in_fov = fov_path.contains_points(a['position'][:T, :2])  # (T,)
        a['in_fov'] = in_fov.astype(np.float32)

        # project 3D box to image for each frame
        bbox2d_frames  = np.zeros((T, 4), np.float32)
        center_frames  = np.zeros((T, 2), np.float32)
        bc_frames      = np.zeros((T, 2), np.float32)

        for t in range(T):
            bb, ctr, valid = project_box_to_image(
                a['position'][t], a['heading'][t], a['size'], camera)
            if valid:
                bbox2d_frames[t]  = bb
                center_frames[t]  = ctr
                bc_x, bc_y = bcing_ground_point(bb, camera)
                bc_frames[t] = [bc_x, bc_y]

        a['bbox2d']  = bbox2d_frames   # (T, 4)
        a['center']  = center_frames   # (T, 2)  u_norm, v_norm
        a['bc']      = bc_frames       # (T, 2)  BCinG ground point

        # BEV state + confidence decay (PENTA-GRID tiger token)
        bev_state  = np.full(T, FREE_STATE, np.float32)
        confidence = np.zeros(T, np.float32)
        last_conf  = 1.0
        ever_seen  = False
        frames_pred = 0

        for t in range(T):
            if in_fov[t]:
                bev_state[t]  = OBS
                confidence[t] = 1.0
                last_conf     = 1.0
                ever_seen     = True
                frames_pred   = 0
            elif ever_seen:
                bev_state[t]  = PRED
                frames_pred  += 1
                last_conf    *= CONF_DECAY
                confidence[t] = last_conf
            else:
                bev_state[t]  = FREE_STATE
                confidence[t] = 0.0

        a['bev_state']  = bev_state
        a['confidence'] = confidence

    # ── 6. build BEV grid ──────────────────────────────────────────────────────
    grid_inputs = [{
        'position':  a['position'][:T],
        'velocity':  a['velocity'][:T],
        'size':      a['size'],
        'heading':   a['heading'][:T],
        'in_fov':    a['in_fov'].astype(bool),
        'occ_score': a['occ'][:T],
        'cls':       a['cls'],
        'confidence':a['confidence'],
    } for a in agents_raw]

    bev_grid = build_bev_grid(grid_inputs)   # (T, R, C, D_G)

    # ── 7. build agent tensor  (N_max, T, D_A) ───────────────────────────────
    agent_tensor  = np.zeros((N_MAX, T, D_A),  np.float32)
    target_tensor = np.zeros((N_MAX, P, D_T),  np.float32)
    agent_mask    = np.zeros(N_MAX,             np.float32)

    for i, a in enumerate(agents_raw):
        agent_mask[i] = 1.0

        # one-hot class
        c_oh = np.zeros(3, np.float32)
        if 0 <= a['cls'] <= 2:
            c_oh[a['cls']] = 1.0

        bev_rc = np.zeros((T, 2), np.float32)
        for t in range(T):
            rc = xy_to_cell(a['position'][t, 0], a['position'][t, 1])
            if rc is not None:
                bev_rc[t, 0] = rc[0] / BEV_R   # normalised row
                bev_rc[t, 1] = rc[1] / BEV_C   # normalised col

        for t in range(T):
            feat = np.concatenate([
                a['position'][t, :2],               # [0:2]  x_ego, y_ego
                [np.cos(a['heading'][t]),
                 np.sin(a['heading'][t])],           # [2:4]  cos_h, sin_h
                a['velocity'][t, :2],               # [4:6]  vx, vy
                a['accel'][t, :2],                  # [6:8]  ax, ay
                a['size'],                          # [8:11] l, w, h
                c_oh,                               # [11:14] class
                [a['vis'][t]],                      # [14]   visibility
                [a['occ'][t]],                      # [15]   occ_score
                [a['dist_sdc'][t] / 100.0],         # [16]   dist_sdc_norm
                [a['speed'][t] / 30.0],             # [17]   speed_norm
                a['center'][t],                     # [18:20] u_norm, v_norm
                a['bbox2d'][t],                     # [20:24] x1n,y1n,x2n,y2n
                a['bc'][t] / 100.0,                 # [24:26] bc_x_n, bc_y_n
                bev_rc[t],                          # [26:28] bev_r_n, bev_c_n
                [a['in_fov'][t]],                   # [28]   in_fov
            ])
            agent_tensor[i, t] = feat.astype(np.float32)

        # targets: P future frames
        for p in range(P):
            tp = T + p
            target_tensor[i, p] = np.array([
                a['position'][tp, 0], a['position'][tp, 1],    # x_ego, y_ego
                np.cos(a['heading'][tp]),
                np.sin(a['heading'][tp]),                       # cos_h, sin_h
                a['velocity'][tp, 0], a['velocity'][tp, 1],    # vx, vy
                a['occ'][tp],                                   # occ_score
                a['vis'][tp],                                   # visibility
            ], dtype=np.float32)

    meta = {
        'scene_id': id(scene),     # unique id in this run
        'start_t':  t_start,
        'n_agents': N,
        'camera_pitch':  camera['pitch'],
        'camera_height': camera['height'],
        'camera_focal':  camera['focal'],
    }

    return {
        'agent_tensor':  agent_tensor,    # (N_MAX, T, D_A)
        'target_tensor': target_tensor,   # (N_MAX, P, D_T)
        'bev_grid':      bev_grid,        # (T, R, C, D_G)
        'agent_mask':    agent_mask,      # (N_MAX,)
        'camera':        {k: v for k, v in camera.items()
                          if k not in ('cTg', 'gTc', 'iTc')},  # serialisable
        'meta':          meta,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Worker — generates samples for one chunk of the dataset
# ══════════════════════════════════════════════════════════════════════════════

def _worker(args):
    worker_id, num_samples = args

    rng = random.Random(SEED + worker_id)
    scenes = np.load(WAYMO_NPY, allow_pickle=True)
    num_scenes = len(scenes)

    # Pre-build all valid windows across all scenes
    all_windows = []
    needed = (T + P) * STRIDE
    for sc_idx, scene in enumerate(scenes):
        max_t = max(len(t['position']) for t in scene.values())
        for t_start in range(0, max_t - needed, WINDOW_STRIDE):
            active = sum(
                1 for track in scene.values()
                if all([t_start + i * STRIDE < len(track['position'])
                        for i in range(T + P)])
            )
            if active >= 2:
                all_windows.append((sc_idx, t_start))

    if not all_windows:
        print(f"Worker {worker_id}: no valid windows found!")
        return 0

    print(f"Worker {worker_id}: {len(all_windows)} valid windows available")

    results = []
    generated = 0
    chunk_idx = 0
    attempts  = 0
    max_att   = num_samples * 10

    while generated < num_samples and attempts < max_att:
        attempts += 1
        sc_idx, t_start = rng.choice(all_windows)
        scene = scenes[sc_idx]

        cam = build_camera(rng)
        sample = _build_scene_sample(scene, t_start, cam, rng)
        if sample is None:
            continue

        results.append(sample)
        generated += 1

        if len(results) >= SHARD_SIZE:
            _save_chunk(results, worker_id, chunk_idx)
            results = []
            chunk_idx += 1

    if results:
        _save_chunk(results, worker_id, chunk_idx)

    return generated


def _save_chunk(samples, worker_id, chunk_idx):
    path = os.path.join(OUTPUT_DIR, f"tmp_w{worker_id}_c{chunk_idx:04d}.npy")
    np.save(path, np.array(samples, dtype=object))


# ══════════════════════════════════════════════════════════════════════════════
# Merge shards
# ══════════════════════════════════════════════════════════════════════════════

def merge_shards():
    tmps = sorted(f for f in os.listdir(OUTPUT_DIR) if f.startswith("tmp_"))
    merged = []
    shard  = 0
    for fname in tqdm(tmps, desc="Merging shards"):
        data = np.load(os.path.join(OUTPUT_DIR, fname), allow_pickle=True).tolist()
        merged.extend(data)
        os.remove(os.path.join(OUTPUT_DIR, fname))
        while len(merged) >= SHARD_SIZE:
            chunk   = merged[:SHARD_SIZE]
            merged  = merged[SHARD_SIZE:]
            out = os.path.join(OUTPUT_DIR, f"shard_{shard:04d}.npy")
            np.save(out, np.array(chunk, dtype=object))
            shard += 1
    if merged:
        np.save(os.path.join(OUTPUT_DIR, f"shard_{shard:04d}.npy"),
                np.array(merged, dtype=object))
        shard += 1
    return shard


# ══════════════════════════════════════════════════════════════════════════════
# Sanity check — one sample, print every tensor + first-row values
# ══════════════════════════════════════════════════════════════════════════════

def sanity_check(verbose=True):
    rng    = random.Random(SEED)
    scenes = np.load(WAYMO_NPY, allow_pickle=True)

    for sc_idx, scene in enumerate(scenes):
        cam    = build_camera(rng)
        needed = (T + P) * STRIDE
        max_t  = max(len(t['position']) for t in scene.values())
        if max_t < needed:
            continue

        sample = _build_scene_sample(scene, 0, cam, rng)
        if sample is None:
            continue

        A  = sample['agent_tensor']
        Tg = sample['target_tensor']
        G  = sample['bev_grid']
        M  = sample['agent_mask']

        print("=" * 60)
        print(f"SAMPLE FROM SCENE {sc_idx}")
        print("=" * 60)
        print(f"  n_agents         : {sample['meta']['n_agents']}")
        print(f"  agent_tensor     : {A.shape}   (N_max, T, D_a={D_A})")
        print(f"  target_tensor    : {Tg.shape}   (N_max, P={P}, D_t={D_T})")
        print(f"  bev_grid         : {G.shape}   (T, R={BEV_R}, C={BEV_C}, D_g={D_G})")
        print(f"  agent_mask       : {M.shape}   sum={M.sum():.0f} valid agents")

        if verbose:
            print()
            print("  Agent 0 feature layout (frame 0):")
            f = A[0, 0]
            print(f"    [0:2]  x_ego,y_ego   = {f[0:2]}")
            print(f"    [2:4]  cos_h,sin_h   = {f[2:4]}")
            print(f"    [4:6]  vx,vy         = {f[4:6]}")
            print(f"    [6:8]  ax,ay         = {f[6:8]}")
            print(f"    [8:11] l,w,h         = {f[8:11]}")
            print(f"    [11:14]class one-hot = {f[11:14]}")
            print(f"    [14]   visibility    = {f[14]}")
            print(f"    [15]   occ_score     = {f[15]}")
            print(f"    [16]   dist_sdc_norm = {f[16]:.4f}")
            print(f"    [17]   speed_norm    = {f[17]:.4f}")
            print(f"    [18:20]u_n,v_n       = {f[18:20]}")
            print(f"    [20:24]bbox2d        = {f[20:24]}")
            print(f"    [24:26]bc_x_n,bc_y_n = {f[24:26]}")
            print(f"    [26:28]bev_r,bev_c   = {f[26:28]}")
            print(f"    [28]   in_fov        = {f[28]}")
            print()
            print("  BEV grid at t=0 (occupied cells):")
            occ_cells = np.argwhere(G[0, :, :, 0] > 0)
            for r, c in occ_cells[:8]:
                g = G[0, r, c]
                cls_name = {0:'free',1:'vehicle',2:'ped',3:'cyc'}.get(int(g[1]),'?')
                state_name = {1:'OBS',2:'PRED',3:'FREE'}.get(int(g[4]),'?')
                print(f"    cell({r:2d},{c:2d}): cls={cls_name:7s} "
                      f"state={state_name} conf={g[5]:.2f} "
                      f"occ={1-g[6]:.2f} danger={g[7]:.0f}")

        obs  = (A[:, :, 28] > 0).sum()
        pred = ((A[:, :, 28] == 0) & (M[:, None] > 0)).sum()
        print()
        print(f"  Observed frames : {obs}")
        print(f"  Predicted frames: {pred} ← tiger tokens")
        print(f"  Occupied BEV cells (t=0): {(G[0,:,:,0]>0).sum()}")
        break

    return sample


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    freeze_support()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    num_per_worker = TOTAL_SAMPLES // NUM_WORKERS
    tasks = [(wid, num_per_worker) for wid in range(NUM_WORKERS)]

    print(f"\n{'='*55}")
    print(f"  Waymo Multi-Agent BEV Extractor")
    print(f"{'='*55}")
    print(f"  Scenes          : 327")
    print(f"  T (obs frames)  : {T}   P (pred frames): {P}")
    print(f"  Stride          : {STRIDE}  → 10 Hz")
    print(f"  N_max agents    : {N_MAX}")
    print(f"  D_agent         : {D_A}   D_target: {D_T}   D_g: {D_G}")
    print(f"  BEV grid        : {BEV_R}×{BEV_C}  cell={CELL_M}m")
    print(f"  Target samples  : {TOTAL_SAMPLES:,}")
    print(f"  Workers         : {NUM_WORKERS}")
    print(f"  Output          : {OUTPUT_DIR}")
    print(f"{'='*55}\n")

    with Pool(NUM_WORKERS) as pool:
        counts = list(tqdm(pool.imap_unordered(_worker, tasks),
                           total=NUM_WORKERS,
                           desc="Workers"))

    total = sum(counts)
    print(f"\nGenerated {total:,} samples total")
    print("Merging shards...")
    n_shards = merge_shards()
    print(f"Done — {n_shards} shards saved to {OUTPUT_DIR}/")
    print(f"\nShape summary:")
    print(f"  agent_tensor  : ({N_MAX}, {T}, {D_A})  float32")
    print(f"  target_tensor : ({N_MAX}, {P}, {D_T})  float32")
    print(f"  bev_grid      : ({T}, {BEV_R}, {BEV_C}, {D_G})  float32")
    print(f"  agent_mask    : ({N_MAX},)  float32")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        sanity_check(verbose=True)
    else:
        main()
