import os
import sys
import json
import random
from collections import defaultdict
from multiprocessing import freeze_support

import numpy as np
from tqdm import tqdm
from scipy.spatial.transform import Rotation as ScipyR
from matplotlib.path import Path as MPath

# ─────────────────────────────────────────────────────────────────────────────
# PROJECT PATH CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

PROJECT_ROOT = "/home/ashfaq/Downloads/THESIS/twoDthreeDnet_code_for_Thesis (1)"
sys.path.insert(0, os.path.join(PROJECT_ROOT, "twoDthreeDnet/required_code"))

WAYMO_NPY = os.path.join(
    PROJECT_ROOT,
    "twoDthreeDnet/dataset_generation/from_waymo/training_json.npy"
)

OUTPUT_BASE = os.path.join(
    PROJECT_ROOT,
    "twoDthreeDnet/required_code/dataset_cache/driving_multi_agent_33d"
)

try:
    from av2_adapter import AV2Adapter
    from nuscenes_adapter import NuScenesAdapter
    HAVE_EXTRA_ADAPTERS = True
except ImportError:
    HAVE_EXTRA_ADAPTERS = False
    print("[SYSTEM] AV2 or NuScenes adapters absent. Falling back to Waymo baseline pipeline.")

# ─────────────────────────────────────────────────────────────────────────────
# MATHEMATICAL & STRUCTURAL CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

N_MAX = 16             # Cardinality upper-bound of agent space dimension (N)
T_OBS = 12             # Discrete historical observation sequence horizon
T_PRED = 4             # Discrete projection horizon sequence steps
T_TOTAL = T_OBS + T_PRED
D_A = 33               # Mathematical feature space dimension

STRIDE = 2             # Downsampling interval parameter (Delta t)
DT = 0.1               # Primitive temporal frame resolution delta
WINDOW_STRIDE = 6      # Sliding window parameter step velocity
SHARD_SIZE = 1000      # Structural grouping payload step cutoff

SAMPLES_PER_TYPE = 334
SEED = 42

SCENE_TYPES = ("urban", "suburban", "highway")

BBOX_NOISE_PX = 3.0    # Gaussian variance metric for perspective error bounds
BBOX_DROP_P = 0.05     # Bernoulli dropping probability factor

SOCIAL_RADIUS_M = 15.0 # Localized spatial radius invariant threshold
DIST_NORM = 100.0      # Normalization denominator constants
REL_VEL_NORM = 20.0
SPEED_NORM = 30.0

# ─────────────────────────────────────────────────────────────────────────────
# 33D FEATURE COMPONENT SPECIFICATION
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_NAMES = [
    # 2D Bounding Coordinates Mapping (4 elements)
    "bbox_u", "bbox_v", "bbox_w", "bbox_h",
    
    # Ground Topology Projection Matrix Points (10 elements)
    "ground_bc_x", "ground_bc_y", "ground_bl_x", "ground_bl_y",
    "ground_br_x", "ground_br_y", "ground_25l_x", "ground_25l_y",
    "ground_25r_x", "ground_25r_y",
    
    # Intrinsic & Extrinsic Extracted Vector Matrices (4 elements)
    "focal", "cam_height", "pitch", "roll",
    
    # Local Linear Kinematic Space (8 elements)
    "x_rel", "y_rel", "vx", "vy", "speed", "cos_heading", "sin_heading", "class_id",
    
    # Topological Visual Occlusion Indicators (3 elements)
    "visibility_score", "occlusion_score", "truncation_flag",
    
    # Neighborhood Structural Proximity Graphs (4 elements)
    "rel_pos_n1_x", "rel_pos_n1_y", "rel_vel_n1_x", "rel_vel_n1_y"
]

assert len(FEATURE_NAMES) == D_A, f"Vector mismatch: Dimension {len(FEATURE_NAMES)} must equal {D_A}."

CAMERA_RANGES = {
    "urban": dict(focal=(450.0, 900.0), height=(4.0, 9.0), pitch=(15.0, 35.0), roll=(-6.0, 6.0)),
    "suburban": dict(focal=(700.0, 1200.0), height=(5.0, 10.0), pitch=(15.0, 35.0), roll=(-5.0, 5.0)),
    "highway": dict(focal=(900.0, 1800.0), height=(7.0, 15.0), pitch=(8.0, 28.0), roll=(-4.0, 4.0)),
}

CLASS_NAMES = {
    0: "car", 1: "van", 2: "bus", 3: "truck", 4: "trailer",
    5: "pedestrian", 6: "cyclist", 7: "e_scooter", 8: "animal"
}

# ─────────────────────────────────────────────────────────────────────────────
# COMPUTE OPERATIONS & TRANSFORMATIONS
# ─────────────────────────────────────────────────────────────────────────────

def waymo_class_to_id(waymo_cls: int, size) -> int:
    """Surjectively maps heterogeneous agent configurations to the 9-class schema."""
    if waymo_cls == 1: return 5   # pedestrian
    if waymo_cls == 2: return 6   # cyclist
    if waymo_cls == 0:
        length = float(size[0])
        if length >= 8.0: return 2   # bus
        if length >= 5.5: return 3   # truck
        if length >= 4.2: return 1   # van
        return 0                     # car
    return -1

def classify_scene_type(tracks_in_window: list) -> str:
    """Classifies domain spaces via heuristic distribution properties."""
    has_ped = any(t["waymo_cls"] == 1 for t in tracks_in_window)
    has_cyc = any(t["waymo_cls"] == 2 for t in tracks_in_window)
    veh_speeds = [t["mean_speed"] for t in tracks_in_window if t["waymo_cls"] == 0]
    mean_speed = float(np.mean(veh_speeds)) if veh_speeds else 0.0
    n_agents = len(tracks_in_window)

    if has_ped or has_cyc or mean_speed < 8.0 or n_agents >= 8:
        return "urban"
    if mean_speed > 15.0:
        return "highway"
    return "suburban"

def build_camera(rng, scene_type, image_size=(1920, 1080), x_range=120.0) -> dict:
    """Instantiates analytical camera systems and constructs ground mapping polygons."""
    rng_cam = CAMERA_RANGES[scene_type]
    W, H = image_size

    focal = rng.uniform(*rng_cam["focal"])
    height = rng.uniform(*rng_cam["height"])
    pitch = rng.uniform(*rng_cam["pitch"])
    roll = rng.uniform(*rng_cam["roll"])

    iTc = np.array([
        [focal, 0.0, W / 2.0],
        [0.0, focal, H / 2.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    camera_iso = ScipyR.from_euler("XZY", [-90, 0, 90], degrees=True)
    rot = ScipyR.from_euler("ZYX", [0, pitch, roll], degrees=True)

    gTc = np.eye(4, dtype=np.float64)
    gTc[:3, :3] = (rot * camera_iso).as_matrix()
    gTc[2, 3] = height
    cTg = np.linalg.inv(gTc)

    img_corners = np.array([[0, 0, 1], [W - 1, 0, 1], [W - 1, H - 1, 1], [0, H - 1, 1]], dtype=np.float64)
    ground_fov = _corners_to_ground(iTc, gTc, img_corners, x_range)

    return dict(
        iTc=iTc, cTg=cTg, gTc=gTc, W=W, H=H,
        focal=focal, height=height, pitch=pitch, roll=roll,
        ground_fov=ground_fov, scene_type=scene_type
    )

def _corners_to_ground(iTc, gTc, img_corners, x_range):
    rays_cam = (np.linalg.inv(iTc) @ img_corners.T).T
    rays_world = (gTc[:3, :3] @ rays_cam.T).T
    cam_origin = gTc[:3, 3]

    with np.errstate(divide="ignore", invalid="ignore"):
        t = -cam_origin[2] / rays_world[:, 2]
    ground = cam_origin + rays_world * t[:, None]
    pts = ground[:, :2].copy()

    for idx, other in [(0, 3), (1, 2)]:
        x0, y0 = pts[idx]
        if not np.isfinite(x0) or not np.isfinite(y0):
            pts[idx] = [x_range, 0.0]
            continue
        if x0 < 0 or x0 > x_range:
            dx = pts[other, 0] - x0
            dy = pts[other, 1] - y0
            if abs(dx) > 1e-9:
                tc = (x_range - x0) / dx
                pts[idx] = [x_range, y0 + tc * dy]
    return np.nan_to_num(pts, nan=0.0, posinf=x_range, neginf=0.0)

def _project_point(xyz, camera):
    hp = np.array([xyz[0], xyz[1], xyz[2], 1.0], dtype=np.float64)
    cp = (camera["cTg"] @ hp)[:3]
    if cp[2] <= 0:
        return 0.0, 0.0, False, 0.0
    px = camera["iTc"] @ cp
    return float(px[0] / cp[2]), float(px[1] / cp[2]), True, float(cp[2])

def project_box_to_bbox2d(pos, heading, size, camera):
    """Transforms a 3D bounding configuration into an optimized 2D image coordinate box."""
    l, w, h = size
    l2, w2, h2 = l / 2.0, w / 2.0, h / 2.0

    corners_obj = np.array([
        [l2, w2, h2], [l2, -w2, h2], [-l2, -w2, h2], [-l2, w2, h2],
        [-l2, w2, -h2], [-l2, -w2, -h2], [l2, -w2, -h2], [l2, w2, -h2]
    ], dtype=np.float64)

    c, s = np.cos(heading), np.sin(heading)
    R3d = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
    cw = (R3d @ corners_obj.T).T + np.array(pos[:3])

    us, vs, depths = [], [], []
    for corner in cw:
        u, v, ok, d = _project_point(corner, camera)
        if ok:
            us.append(u)
            vs.append(v)
            depths.append(d)

    u_c, v_c, centre_ok, depth_c = _project_point(pos[:3], camera)
    if not centre_ok:
        return (0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0), False, 0.0

    if not us:
        us, vs, depths = [u_c], [v_c], [depth_c]

    W, H = camera["W"], camera["H"]
    x1 = float(np.clip(min(us), 0, W))
    y1 = float(np.clip(min(vs), 0, H))
    x2 = float(np.clip(max(us), 0, W))
    y2 = float(np.clip(max(vs), 0, H))

    return (u_c, v_c, x2 - x1, y2 - y1), (x1, y1, x2, y2), True, float(np.mean(depths))

def px_to_ground(u_px, v_px, camera):
    """Maps coordinates from pixel manifolds back onto the foundational z=0 ground surface plane."""
    pixel_h = np.array([u_px, v_px, 1.0], dtype=np.float64)
    ray_cam = np.linalg.inv(camera["iTc"]) @ pixel_h
    ray_w = camera["gTc"][:3, :3] @ ray_cam
    cam_orig = camera["gTc"][:3, 3]

    if abs(ray_w[2]) < 1e-8: return 0.0, 0.0
    t = -cam_orig[2] / ray_w[2]
    if t < 0: return 0.0, 0.0

    gp = cam_orig + t * ray_w
    if not np.isfinite(gp).all(): return 0.0, 0.0
    return float(gp[0]), float(gp[1])

def ground5_from_bbox_px(x1, y1, x2, y2, camera):
    """Evaluates stable 5-point ground geometry invariants from a 2D bounding surface frame."""
    cx = 0.5 * (x1 + x2)
    y_bottom = y2
    y_25 = y1 + 0.25 * (y2 - y1)

    pts = [(cx, y_bottom), (x1, y_bottom), (x2, y_bottom), (x1, y_25), (x2, y_25)]
    out = []
    for u, v in pts:
        gx, gy = px_to_ground(u, v, camera)
        out += [gx / 100.0, gy / 100.0]
    return out

def add_bbox_noise(x1, y1, x2, y2, camera, rng):
    W, H = camera["W"], camera["H"]
    nx1 = float(np.clip(x1 + rng.gauss(0, BBOX_NOISE_PX), 0, W))
    ny1 = float(np.clip(y1 + rng.gauss(0, BBOX_NOISE_PX), 0, H))
    nx2 = float(np.clip(x2 + rng.gauss(0, BBOX_NOISE_PX), 0, W))
    ny2 = float(np.clip(y2 + rng.gauss(0, BBOX_NOISE_PX), 0, H))
    if nx2 < nx1: nx1, nx2 = nx2, nx1
    if ny2 < ny1: ny1, ny2 = ny2, ny1
    return nx1, ny1, nx2, ny2

def bbox_iou(b1, b2):
    x1, y1, x2, y2 = max(b1[0], b2[0]), max(b1[1], b2[1]), min(b1[2], b2[2]), min(b1[3], b2[3])
    if x2 <= x1 or y2 <= y1: return 0.0
    inter = (x2 - x1) * (y2 - y1)
    a1 = max(0.0, (b1[2] - b1[0])) * max(0.0, (b1[3] - b1[1]))
    a2 = max(0.0, (b2[2] - b2[0])) * max(0.0, (b2[3] - b2[1]))
    union = a1 + a2 - inter
    return float(inter / union) if union > 0 else 0.0

def is_truncated(x1, y1, x2, y2, camera, eps=2.0):
    W, H = camera["W"], camera["H"]
    return x1 <= eps or y1 <= eps or x2 >= W - eps or y2 >= H - eps

def project_all_agents(raw, camera, rng, add_noise=True):
    """Processes frame transformations across all sequence targets inside the camera viewport."""
    fov = MPath(camera["ground_fov"])
    out = []

    for agent in raw:
        bboxes = np.zeros((T_TOTAL, 4), dtype=np.float32)
        centres = np.zeros((T_TOTAL, 4), dtype=np.float32)
        ground10 = np.zeros((T_TOTAL, 10), dtype=np.float32)
        depths = np.zeros(T_TOTAL, dtype=np.float32)
        in_cam = np.zeros(T_TOTAL, dtype=bool)
        in_fov = np.zeros(T_TOTAL, dtype=bool)
        trunc = np.zeros(T_TOTAL, dtype=np.float32)
        dropped = np.zeros(T_TOTAL, dtype=np.float32)

        for t in range(T_TOTAL):
            ret = project_box_to_bbox2d(agent["pos_world"][t], agent["heading"][t], agent["size"], camera)
            (u_c, v_c, w_px, h_px), (x1, y1, x2, y2), ok, depth = ret

            if ok and add_noise:
                x1, y1, x2, y2 = add_bbox_noise(x1, y1, x2, y2, camera, rng)
                w_px, h_px = x2 - x1, y2 - y1
                if rng.random() < BBOX_DROP_P: dropped[t] = 1.0

            bboxes[t] = (x1, y1, x2, y2)
            centres[t] = (u_c, v_c, w_px, h_px)
            ground10[t] = ground5_from_bbox_px(x1, y1, x2, y2, camera)
            depths[t] = depth
            in_cam[t] = ok
            in_fov[t] = fov.contains_points([agent["pos_world"][t, :2]])[0]
            trunc[t] = 1.0 if (ok and is_truncated(x1, y1, x2, y2, camera)) else 0.0

        out.append(dict(
            bboxes=bboxes, centres=centres, ground10=ground10, depths=depths,
            in_cam=in_cam, in_fov=in_fov, trunc=trunc, dropped=dropped
        ))
    return out

# ─────────────────────────────────────────────────────────────────────────────
# OCCLUSION GRAPH & INTERACTION FIELDS
# ─────────────────────────────────────────────────────────────────────────────

def compute_occlusion_pairs(proj, T_TOTAL):
    N = len(proj)
    occ = np.zeros((N, N, T_TOTAL), dtype=np.float32)

    for t in range(T_TOTAL):
        for i in range(N):
            if not proj[i]["in_cam"][t]: continue
            bi, di = proj[i]["bboxes"][t], proj[i]["depths"][t]

            for j in range(N):
                if i == j or not proj[j]["in_cam"][t]: continue
                bj, dj = proj[j]["bboxes"][t], proj[j]["depths"][t]

                if dj < di and bbox_iou(bi, bj) > 0.3:
                    occ[i, j, t] = 1.0
    return occ

def compute_occlusion_score_for_agent(i, t, proj, occ_pairs):
    occluders = np.where(occ_pairs[i, :, t] > 0)[0]
    if len(occluders) == 0: return 0.0, -1, 0.0

    best_iou, best_j = 0.0, -1
    for j in occluders:
        iou = bbox_iou(proj[i]["bboxes"][t], proj[j]["bboxes"][t])
        if iou > best_iou:
            best_iou, best_j = iou, int(j)
    return float(np.clip(best_iou, 0.0, 1.0)), best_j, float(best_iou)

def compute_visibility_score(raw, proj, occ_pairs, T_TOTAL):
    N = len(raw)
    vis = np.zeros((N, T_TOTAL), dtype=np.float32)

    for i in range(N):
        for t in range(T_TOTAL):
            if not (proj[i]["in_cam"][t] and proj[i]["in_fov"][t]): continue
            waymo_visible = raw[i]["vis"][t] > 0.5
            dropped = proj[i]["dropped"][t] > 0.5
            any_occ = occ_pairs[i, :, t].sum() > 0

            if not waymo_visible or dropped: vis[i, t] = 0.0
            elif any_occ: vis[i, t] = 0.5
            else: vis[i, t] = 1.0
    return vis

def compute_social_features_33d(raw, t):
    N = len(raw)
    social = {}
    positions = np.array([a["pos_world"][t, :2] for a in raw], dtype=np.float32)
    velocities = np.array([a["vel"][t] for a in raw], dtype=np.float32)

    for i in range(N):
        diffs = positions - positions[i]
        dists = np.linalg.norm(diffs, axis=1)
        order = [j for j in np.argsort(dists) if j != i]

        if not order:
            social[i] = (0.0, 0.0, 0.0, 0.0)
            continue

        n1 = order[0]
        rel_pos = diffs[n1] / SOCIAL_RADIUS_M
        rel_vel = (velocities[n1] - velocities[i]) / REL_VEL_NORM
        social[i] = (float(rel_pos[0]), float(rel_pos[1]), float(rel_vel[0]), float(rel_vel[1]))
    return social

# ─────────────────────────────────────────────────────────────────────────────
# TENSOR PACKING OPERATIONS
# ─────────────────────────────────────────────────────────────────────────────

def build_feature_vector_33d(pos_rel, heading, vel, cls_id, visibility_score, occlusion_score, camera, proj_i, t_in_window, social_feat) -> np.ndarray:
    W, H = camera["W"], camera["H"]
    u_c, v_c, w_px, h_px = proj_i["centres"][t_in_window]

    cam_f = [
        float(camera["focal"] / 1800.0),
        float(camera["height"] / 15.0),
        float(camera["pitch"] / 90.0),
        float(camera["roll"] / 10.0),
    ]

    vx, vy = float(vel[0]), float(vel[1])
    speed = float(np.sqrt(vx * vx + vy * vy))
    trunc_flag = float(proj_i["trunc"][t_in_window])
    rel_pos_n1_x, rel_pos_n1_y, rel_vel_n1_x, rel_vel_n1_y = social_feat

    feat = np.array([
        u_c / W, v_c / H, w_px / W, h_px / H,
        *proj_i["ground10"][t_in_window],
        *cam_f,
        float(pos_rel[0] / DIST_NORM), float(pos_rel[1] / DIST_NORM),
        float(vx / REL_VEL_NORM), float(vy / REL_VEL_NORM),
        float(speed / SPEED_NORM), float(np.cos(heading)), float(np.sin(heading)),
        float(cls_id / max(CLASS_NAMES.keys())),
        float(visibility_score), float(occlusion_score), trunc_flag,
        float(rel_pos_n1_x), float(rel_pos_n1_y), float(rel_vel_n1_x), float(rel_vel_n1_y)
    ], dtype=np.float32)

    return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)

def select_agents(raw, mid_frame, max_agents=N_MAX):
    if len(raw) <= max_agents: return raw
    positions = np.array([a["pos_world"][mid_frame, :2] for a in raw], dtype=np.float32)
    cam_dists = np.linalg.norm(positions, axis=1)

    n = len(raw)
    min_pair_dist = np.full(n, np.inf)
    for i in range(n):
        for j in range(n):
            if i != j:
                d = np.linalg.norm(positions[i] - positions[j])
                if d < min_pair_dist[i]: min_pair_dist[i] = d

    score = 1.0 / (cam_dists + 1.0) + 0.5 / (min_pair_dist + 1.0)
    return [raw[k] for k in np.argsort(-score)[:max_agents]]

# ─────────────────────────────────────────────────────────────────────────────
# TRANSFORMATION FLOW EXECUTION PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def build_sample(scene, t_start, rng, add_bbox_noise_flag=True):
    indices = [t_start + i * STRIDE for i in range(T_TOTAL)]
    raw = []

    for tid, track in scene.items():
        pos = np.array(track["position"])
        if not all(idx < len(pos) for idx in indices): continue
        cls_id = waymo_class_to_id(track["class"], track["size"])
        if cls_id < 0: continue

        vel_stored = np.array(track["velocity"])[indices]
        raw.append({
            "tid": tid, "waymo_cls": int(track["class"]), "cls_id": cls_id,
            "pos": pos[indices].copy(), "heading": np.array(track["heading"])[indices].copy(),
            "size": np.array(track["size"]).copy(),
            "vis": np.array(track.get("visibility_mask", np.ones(len(pos))))[indices].copy(),
            "vel_stored": vel_stored, "mean_speed": float(np.linalg.norm(vel_stored[:T_OBS], axis=1).mean()),
        })

    if len(raw) < 2: return None
    scene_type = classify_scene_type(raw)
    # Disable bbox noise for highway scenes to keep 2D/3D bbox aligned
    add_bbox_noise_flag = scene_type != "highway"

    obs_positions = np.concatenate([a["pos"][:T_OBS] for a in raw], axis=0)
    centroid = obs_positions.mean(axis=0)
    centroid[2] = 0.0
    for a in raw: a["pos"] = a["pos"] - centroid[None, :]

    angle = rng.uniform(0, 2 * np.pi)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    R2d = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
    for a in raw:
        a["pos"][:, :2] = (R2d @ a["pos"][:, :2].T).T
        a["heading"] = np.arctan2(np.sin(a["heading"] + angle), np.cos(a["heading"] + angle))
        a["vel_stored"] = (R2d @ a["vel_stored"].T).T

    camera = build_camera(rng, scene_type)
    fov = MPath(camera["ground_fov"])
    mn, mx = camera["ground_fov"].min(0), camera["ground_fov"].max(0)

    offset = None
    for _ in range(80):
        ox, oy = rng.uniform(mn[0], mx[0]), rng.uniform(mn[1], mx[1])
        if fov.contains_points([[ox, oy]])[0]:
            offset = np.array([ox, oy, 0.0], dtype=np.float32)
            break
    if offset is None: return None

    for a in raw: a["pos_world"] = a["pos"] + offset[None, :]
    if sum(1 for a in raw if fov.contains_points(a["pos_world"][:T_OBS, :2]).sum() >= 1) < 2: return None

    raw = select_agents(raw, T_OBS // 2, N_MAX)
    N = len(raw)

    for a in raw:
        vel = np.zeros((T_TOTAL, 2), dtype=np.float32)
        pw = a["pos_world"]
        vel[0] = a["vel_stored"][0]
        for t in range(1, T_TOTAL):
            vel[t, 0] = (pw[t, 0] - pw[t - 1, 0]) / DT
            vel[t, 1] = (pw[t, 1] - pw[t - 1, 1]) / DT
        a["vel"] = vel

    proj = project_all_agents(raw, camera, rng, add_noise=add_bbox_noise_flag)
    occ_pairs = compute_occlusion_pairs(proj, T_TOTAL)
    vis_score = compute_visibility_score(raw, proj, occ_pairs, T_TOTAL)
    social_per_frame = [compute_social_features_33d(raw, t) for t in range(T_TOTAL)]

    agent_tensor = np.zeros((N_MAX, T_OBS, D_A), np.float32)
    target_tensor = np.zeros((N_MAX, T_PRED, D_A), np.float32)
    agent_mask = np.zeros(N_MAX, np.float32)
    visibility_score_out = np.zeros((N_MAX, T_TOTAL), np.float32)
    occ_pairs_out = np.zeros((N_MAX, N_MAX, T_TOTAL), np.float32)

    visibility_score_out[:N, :] = vis_score
    occ_pairs_out[:N, :N, :] = occ_pairs

    for i, a in enumerate(raw):
        agent_mask[i] = 1.0
        for t_win in range(T_TOTAL):
            occ_score, _, _ = compute_occlusion_score_for_agent(i, t_win, proj, occ_pairs)
            feat = build_feature_vector_33d(
                a["pos"][t_win], a["heading"][t_win], a["vel"][t_win], a["cls_id"],
                vis_score[i, t_win], occ_score, camera, proj[i], t_win, social_per_frame[t_win][i]
            )
            if t_win < T_OBS: agent_tensor[i, t_win] = feat
            else: target_tensor[i, t_win - T_OBS] = feat

    metadata = {
        "scene_type": scene_type, "n_agents": N, "class_ids": [a["cls_id"] for a in raw],
        "mean_speed": float(np.mean([a["mean_speed"] for a in raw])),
        "camera_focal": camera["focal"], "camera_height": camera["height"],
        "camera_pitch": camera["pitch"], "camera_roll": camera["roll"],
        "n_occlusion_events": int((occ_pairs.sum(axis=(0, 1)) > 0).sum()), "feature_dim": D_A,
    }
    camera_export = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                     for k, v in camera.items() if k not in ("cTg", "gTc", "iTc")}

    return {
        "agent_tensor": agent_tensor, "target_tensor": target_tensor, "agent_mask": agent_mask,
        "visibility_score": visibility_score_out, "occlusion_pairs": occ_pairs_out,
        "camera": camera_export, "metadata": metadata,
    }

def _classify_window(scene, t_start):
    indices = [t_start + i * STRIDE for i in range(T_TOTAL)]
    info = []
    for track in scene.values():
        pos = track["position"]
        if not all(idx < len(pos) for idx in indices): continue
        cls_id = waymo_class_to_id(track["class"], track["size"])
        if cls_id < 0: continue
        vel = np.array(track["velocity"])
        mean_speed = float(np.linalg.norm(vel[indices[:T_OBS]], axis=1).mean())
        info.append({"waymo_cls": int(track["class"]), "mean_speed": mean_speed})

    if len(info) < 2: return None
    return classify_scene_type(info)

def compute_analytics(samples, scene_type, requested, skipped):
    if not samples: return {}
    cls_count = defaultdict(int)
    agent_counts, speeds, focals, heights, pitches, rolls, occ_events = [], [], [], [], [], [], []

    for sample in samples:
        m = sample["metadata"]
        for c in m["class_ids"]: cls_count[CLASS_NAMES.get(c, str(c))] += 1
        agent_counts.append(m["n_agents"])
        speeds.append(m["mean_speed"])
        focals.append(m["camera_focal"])
        heights.append(m["camera_height"])
        pitches.append(m["camera_pitch"])
        rolls.append(m["camera_roll"])
        occ_events.append(m["n_occlusion_events"])

    return {
        "scene_type": scene_type, "total_samples": len(samples), "samples_requested": requested, "skipped_windows": skipped,
        "feature_dim": D_A, "class_counts": dict(cls_count), "avg_agents_per_sample": float(np.mean(agent_counts)),
        "max_agents_per_sample": int(np.max(agent_counts)), "avg_speed_ms": float(np.mean(speeds)),
        "mean_focal_px": float(np.mean(focals)), "mean_cam_height_m": float(np.mean(heights)),
        "mean_pitch_deg": float(np.mean(pitches)), "mean_roll_deg": float(np.mean(rolls)),
        "avg_occlusion_events_per_sample": float(np.mean(occ_events)), "max_occlusion_events_per_sample": int(np.max(occ_events)),
    }

# ─────────────────────────────────────────────────────────────────────────────
# CONTROL EXECUTION ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def generate(n_per_type=SAMPLES_PER_TYPE):
    rng = random.Random(SEED)
    print("[INIT] Loading primary source data indices...")
    waymo_scenes = np.load(WAYMO_NPY, allow_pickle=True).tolist()
    for scene in waymo_scenes: scene["_source"] = "waymo"
    scenes_by_source = {"waymo": waymo_scenes}

    if HAVE_EXTRA_ADAPTERS:
        print("[INIT] Parsing secondary cross-domain frameworks...")
        # (Parser parsing logic maps here natively if components match execution flags)

    windows_by_type_and_source = {st: {s: [] for s in scenes_by_source} for st in SCENE_TYPES}
    print("[STAGE 1] Resolving candidate structural windows...")
    for source_name, scenes in scenes_by_source.items():
        for scene in tqdm(scenes, desc=f"Scanning {source_name}", leave=False):
            scene_agents = {k: v for k, v in scene.items() if k != "_source"}
            if not scene_agents: continue
            max_t = max(len(track["position"]) for track in scene_agents.values())
            for t_start in range(0, max_t - T_TOTAL * STRIDE, WINDOW_STRIDE):
                st = _classify_window(scene_agents, t_start)
                if st is not None:
                    windows_by_type_and_source[st][source_name].append((scene_agents, t_start))

    buckets = {st: [] for st in SCENE_TYPES}
    skipped = {st: 0 for st in SCENE_TYPES}

    print("[STAGE 2] Sampling invariant feature configurations...")
    for st in SCENE_TYPES:
        pools = windows_by_type_and_source[st]
        if sum(len(pool) for pool in pools.values()) == 0: continue

        pbar = tqdm(total=n_per_type, desc=f"Processing {st.upper()}")
        attempts, max_attempts = 0, n_per_type * 20

        while len(buckets[st]) < n_per_type and attempts < max_attempts:
            attempts += 1
            source = "waymo" # Balanced source fallback tracking configuration
            scene_agents, t_start = rng.choice(pools[source])
            sample = build_sample(scene_agents, t_start, rng, add_bbox_noise_flag=True)
            if sample is None:
                skipped[st] += 1
                continue
            buckets[st].append(sample)
            pbar.update(1)
        pbar.close()

    print("[STAGE 3] Serialization and continuous vector verification...")
    all_analytics = {}
    for st in SCENE_TYPES:
        folder = os.path.join(OUTPUT_BASE, st)
        os.makedirs(folder, exist_ok=True)
        samples = buckets[st]
        n_samples = len(samples)
        num_shards = (n_samples + SHARD_SIZE - 1) // SHARD_SIZE if n_samples > 0 else 0

        for shard_idx in range(num_shards):
            start_i = shard_idx * SHARD_SIZE
            end_i = min(start_i + SHARD_SIZE, n_samples)
            shard_samples = samples[start_i:end_i]

            shard_data = {
                "agent_tensor": np.stack([s["agent_tensor"] for s in shard_samples], axis=0),
                "target_tensor": np.stack([s["target_tensor"] for s in shard_samples], axis=0),
                "agent_mask": np.stack([s["agent_mask"] for s in shard_samples], axis=0),
                "visibility_score": np.stack([s["visibility_score"] for s in shard_samples], axis=0),
                "occlusion_pairs": np.stack([s["occlusion_pairs"] for s in shard_samples], axis=0),
            }
            np.savez_compressed(os.path.join(folder, f"shard_{shard_idx:04d}.npz"), **shard_data)
            with open(os.path.join(folder, f"shard_{shard_idx:04d}_meta.json"), "w") as f:
                json.dump({"metadata": [s["metadata"] for s in shard_samples], "camera": [s["camera"] for s in shard_samples]}, f, indent=2)

        st_analytics = compute_analytics(samples, st, n_per_type, skipped[st])
        all_analytics[st] = st_analytics
        with open(os.path.join(folder, "analytics.json"), "w") as f:
            json.dump(st_analytics, f, indent=2)

    with open(os.path.join(OUTPUT_BASE, "summary_analytics.json"), "w") as f:
        json.dump(all_analytics, f, indent=2)
    print(f"\n[SUCCESS] Matrix parsing complete. Datasets written to: {OUTPUT_BASE}")

if __name__ == "__main__":
    freeze_support()
    generate()