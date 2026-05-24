"""Convert Waymo Motion Dataset TFRecord shards to per-trajectory numpy archives.

Extracted features per trajectory
-----------------------------------
Kinematic
  position          (T, 3)  global x,y,z   [m]
  heading           (T,)    global yaw      [rad]
  velocity          (T, 2)  global vx,vy   [m/s]   (SG-smoothed)
  acceleration      (T, 2)  global ax,ay   [m/s²]  (SG-smoothed)
  size              (3,)    mean length, width, height [m]

Visibility / occlusion
  visibility_mask        (T,)  1 if state.valid at that frame
  visibility_mask_dense  (F,)  same over all F scene frames
  occlusion_score        (T,)  causal score: 1 = fully occluded
  occlusion_score_dense  (F,)  same over all F scene frames
  occluder_class         (T,)  0 = none / 1 = vehicle (simplified)

Scene context  (per frame the track is visible)
  traffic_light_state   (T,)  int from TrafficSignalLaneState.State enum
  dist_to_crosswalk     (T,)  to nearest crosswalk centroid [m]
  dist_to_intersection  (T,)  to nearest stop-sign position [m]
  lane_direction        (T,)  heading of nearest lane centre [rad]
  lane_type             (T,)  0=undefined 1=freeway 2=surface 3=bike
  speed_limit_mph       (T,)  posted limit of nearest lane [mph]
  dist_to_road_edge     (T,)  to nearest road-edge vertex [m]
  dist_to_solid_line    (T,)  to nearest solid marking vertex [m]
  dist_to_dashed_line   (T,)  to nearest dashed marking vertex [m]

Social  (ego-centric, k=5 nearest neighbours)
  social_ids      (T, 5)
  social_mask     (T, 5)    1 if neighbour present
  social_features (T, 5, 11) rel_x,rel_y,norm_vx,norm_vy,speed,rel_hdg,dist,class,L,W,H

Behaviour
  stop_reason  (T,)  0=none 1=TL 2=ped 3=occ 4=slow_lead 5=crosswalk

Indices
  frame_idx    list[int]

Normalised variants (_norm suffix) are stored for all scalar/vector features.
"""

import os
import glob
import struct
import argparse
import numpy as np
from pathlib import Path
from multiprocessing import freeze_support
from tqdm import tqdm
from scipy.signal import savgol_filter
from scipy.spatial import KDTree

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import waymo_scene_pb2 as pb2

# --------------------------------------------------------------------------- #
# Constants                                                                    #
# --------------------------------------------------------------------------- #

CLASS_MAP = {
    pb2.Track.TYPE_VEHICLE:    0,
    pb2.Track.TYPE_PEDESTRIAN: 1,
    pb2.Track.TYPE_CYCLIST:    2,
    pb2.Track.TYPE_OTHER:      3,
    pb2.Track.TYPE_UNSET:      3,
}

_SOLID_LINE_TYPES = frozenset({
    pb2.RoadLine.TYPE_SOLID_SINGLE_WHITE,
    pb2.RoadLine.TYPE_SOLID_DOUBLE_WHITE,
    pb2.RoadLine.TYPE_SOLID_SINGLE_YELLOW,
    pb2.RoadLine.TYPE_SOLID_DOUBLE_YELLOW,
    pb2.RoadLine.TYPE_PASSING_DOUBLE_YELLOW,
})

_DASHED_LINE_TYPES = frozenset({
    pb2.RoadLine.TYPE_BROKEN_SINGLE_WHITE,
    pb2.RoadLine.TYPE_BROKEN_SINGLE_YELLOW,
    pb2.RoadLine.TYPE_BROKEN_DOUBLE_YELLOW,
})

_FEATURE_STATS = {
    'vx': (0.0, 8.0),   'vy': (0.0, 3.0),
    'ax': (0.0, 2.5),   'ay': (0.0, 1.5),
    'heading':       (0.0,  np.pi),
    'speed':         (5.0,  6.0),
    'occ_score':     (0.05, 0.2),
    'tl_state':      (0.5,  1.0),
    'dist_cw':       (40.0, 35.0),
    'dist_ix':       (50.0, 40.0),
    'lane_dir':      (0.0,  np.pi),
    'lane_type':     (1.0,  1.0),
    'speed_limit':   (35.0, 20.0),
    'dist_road_edge':  (5.0,  8.0),
    'dist_solid_line': (2.0,  3.0),
    'dist_dashed_line':(3.0,  4.0),
    'soc_rel_x':  (0.0,  30.0), 'soc_rel_y':  (0.0, 10.0),
    'soc_vx':     (0.0,  8.0),  'soc_vy':     (0.0,  3.0),
    'soc_speed':  (5.0,  6.0),  'soc_rel_hdg':(0.0,  np.pi),
    'soc_dist':   (20.0, 20.0), 'soc_class':  (0.0,  3.0),
    'soc_l':      (4.0,  2.0),  'soc_w':      (1.5,  1.0),  'soc_h':      (1.7,  1.0),
}

_INF32 = np.float32(1e6)   # placeholder when a map layer is absent


# --------------------------------------------------------------------------- #
# Normalisation                                                                #
# --------------------------------------------------------------------------- #

def _z(x, key):
    mu, sigma = _FEATURE_STATS[key]
    return ((x - mu) / (sigma + 1e-8)).astype(np.float32)


def normalise_traj(traj):
    d = dict(traj)
    vel = traj['velocity']
    acc = traj['acceleration']
    d['velocity_norm']         = np.stack([_z(vel[:,0],'vx'), _z(vel[:,1],'vy')], 1)
    d['acceleration_norm']     = np.stack([_z(acc[:,0],'ax'), _z(acc[:,1],'ay')], 1)
    d['heading_norm']          = _z(traj['heading'],        'heading')
    d['speed_norm']            = _z(np.linalg.norm(vel, axis=1), 'speed')
    d['occ_score_norm']        = _z(traj['occlusion_score'],'occ_score')
    d['tl_state_norm']         = _z(traj['traffic_light_state'].astype(np.float32),'tl_state')
    d['dist_cw_norm']          = _z(np.clip(traj['dist_to_crosswalk'],    0, 200), 'dist_cw')
    d['dist_ix_norm']          = _z(np.clip(traj['dist_to_intersection'], 0, 300), 'dist_ix')
    d['lane_dir_norm']         = _z(traj['lane_direction'],            'lane_dir')
    d['lane_type_norm']        = _z(traj['lane_type'].astype(np.float32), 'lane_type')
    d['speed_limit_norm']      = _z(traj['speed_limit_mph'],           'speed_limit')
    d['dist_road_edge_norm']   = _z(np.clip(traj['dist_to_road_edge'],   0, 100), 'dist_road_edge')
    d['dist_solid_line_norm']  = _z(np.clip(traj['dist_to_solid_line'],  0,  50), 'dist_solid_line')
    d['dist_dashed_line_norm'] = _z(np.clip(traj['dist_to_dashed_line'], 0,  50), 'dist_dashed_line')
    sf = traj['social_features']
    d['social_features_norm'] = np.stack([
        _z(sf[:,:,0],'soc_rel_x'), _z(sf[:,:,1],'soc_rel_y'),
        _z(sf[:,:,2],'soc_vx'),    _z(sf[:,:,3],'soc_vy'),
        _z(sf[:,:,4],'soc_speed'), _z(sf[:,:,5],'soc_rel_hdg'),
        _z(sf[:,:,6],'soc_dist'),  _z(sf[:,:,7],'soc_class'),
        _z(sf[:,:,8],'soc_l'),     _z(sf[:,:,9],'soc_w'), _z(sf[:,:,10],'soc_h'),
    ], axis=-1)
    d['norm_stats'] = _FEATURE_STATS
    return d


# --------------------------------------------------------------------------- #
# Kinematics                                                                   #
# --------------------------------------------------------------------------- #

def _sparse_central_difference(values, frame_idx):
    n = len(frame_idx)
    if n < 2:
        return np.zeros_like(values, dtype=np.float32)
    times  = np.array(frame_idx, dtype=np.float64) * 0.1
    output = np.empty_like(values, dtype=np.float32)
    for i in range(n):
        if i == 0:
            dt = times[1] - times[0]
            output[i] = (values[1] - values[0]) / dt
        elif i == n - 1:
            dt = times[-1] - times[-2]
            output[i] = (values[-1] - values[-2]) / dt
        else:
            dt = times[i+1] - times[i-1]
            output[i] = (values[i+1] - values[i-1]) / dt
    return output


def _smooth_and_differentiate(position, frame_idx, sg_window=9, sg_order=3):
    n = len(position)
    if n < 2:
        z = np.zeros((n, 2), np.float32)
        return z, z.copy()
    win = sg_window if n >= sg_window else (n if n % 2 == 1 else max(n-1, 3))
    win = max(win, sg_order+2 if (sg_order+2)%2==1 else sg_order+3)
    if win > n:
        win = n if n % 2 == 1 else max(n-1, 3)
    smooth = (savgol_filter(position, win, sg_order, axis=0)
              if (n >= win and win > sg_order) else position.copy())
    vel = _sparse_central_difference(smooth, frame_idx)
    acc = _sparse_central_difference(vel,    frame_idx)
    return vel[:, :2].astype(np.float32), acc[:, :2].astype(np.float32)


# --------------------------------------------------------------------------- #
# Visibility / occlusion                                                       #
# --------------------------------------------------------------------------- #

def _build_visibility_mask(frame_idx, total_frames):
    mask = np.zeros(total_frames, np.float32)
    for f in frame_idx:
        if 0 <= f < total_frames:
            mask[f] = 1.0
    return mask


def _causal_occlusion_score(visibility_mask, decay_frames=5):
    n = len(visibility_mask)
    score = np.zeros(n, np.float32)
    t = 0
    while t < n:
        if visibility_mask[t] == 0:
            end = t
            while end < n and visibility_mask[end] == 0:
                score[end] = 1.0
                end += 1
            for d in range(1, decay_frames+1):
                dt = end + d - 1
                if dt < n and visibility_mask[dt] == 1:
                    score[dt] = max(score[dt], 1.0 - d/decay_frames)
            t = end
        else:
            t += 1
    return score


# --------------------------------------------------------------------------- #
# Traffic-light state                                                          #
# --------------------------------------------------------------------------- #

def _build_tl_state_lookup(scenario, total_frames):
    tl_by_lane = {}
    for fid, dms in enumerate(scenario.dynamic_map_states[:total_frames]):
        for ls in dms.lane_states:
            lid = int(ls.lane)
            if lid not in tl_by_lane:
                tl_by_lane[lid] = np.zeros(total_frames, np.int32)
            tl_by_lane[lid][fid] = int(ls.state)
    return tl_by_lane


def _traffic_light_state_for_track(position, frame_idx, lane_ids_per_pos, tl_by_lane):
    """Look up TL state using precomputed nearest-lane ids."""
    if not tl_by_lane:
        return np.zeros(len(frame_idx), np.int32)
    global_state = np.stack(list(tl_by_lane.values()), 0).max(0)
    tl = np.zeros(len(frame_idx), np.int32)
    for i, fid in enumerate(frame_idx):
        lid      = lane_ids_per_pos[i]
        lane_arr = tl_by_lane.get(lid)
        if lane_arr is not None and fid < len(lane_arr):
            tl[i] = lane_arr[fid]
        elif fid < len(global_state):
            tl[i] = global_state[fid]
    return tl


# --------------------------------------------------------------------------- #
# Scenario-level map structures  (built ONCE, queried per track)               #
# --------------------------------------------------------------------------- #

class SceneMap:
    """Precomputed spatial indices for all map layers in one scenario."""

    def __init__(self, scenario):
        cw_centroids = []
        self.cw_polygons = []
        ix_pts = []
        lane_centroids  = []
        lane_headings   = []
        lane_types      = []
        lane_speeds     = []
        self.lane_ids   = []
        solid_pts  = []
        dashed_pts = []
        edge_pts   = []

        for feat in scenario.map_features:
            if feat.HasField('crosswalk'):
                pts = np.array([[p.x, p.y] for p in feat.crosswalk.polygon], np.float32)
                if len(pts):
                    cw_centroids.append(pts.mean(0))
                    self.cw_polygons.append(pts)

            elif feat.HasField('stop_sign'):
                if feat.stop_sign.HasField('position'):
                    p = feat.stop_sign.position
                    ix_pts.append([p.x, p.y])

            elif feat.HasField('lane'):
                pts = np.array([[p.x, p.y] for p in feat.lane.polyline], np.float32)
                if len(pts) >= 2:
                    dx, dy = pts[1] - pts[0]
                    lane_centroids.append(pts.mean(0))
                    lane_headings.append(float(np.arctan2(dy, dx)))
                    lane_types.append(int(feat.lane.type))
                    lane_speeds.append(float(feat.lane.speed_limit_mph))
                    self.lane_ids.append(feat.id)

            elif feat.HasField('road_line'):
                pts = np.array([[p.x, p.y] for p in feat.road_line.polyline], np.float32)
                if len(pts):
                    rlt = feat.road_line.type
                    if rlt in _SOLID_LINE_TYPES:
                        solid_pts.append(pts)
                    elif rlt in _DASHED_LINE_TYPES:
                        dashed_pts.append(pts)

            elif feat.HasField('road_edge'):
                pts = np.array([[p.x, p.y] for p in feat.road_edge.polyline], np.float32)
                if len(pts):
                    edge_pts.append(pts)

        # Crosswalk centroids & KDTree
        self.cw_arr = (np.array(cw_centroids, np.float32) if cw_centroids else None)
        self.cw_tree = KDTree(self.cw_arr) if self.cw_arr is not None else None

        # Stop-sign (intersection proxy) array & KDTree
        self.ix_arr = (np.array(ix_pts, np.float32) if ix_pts else None)
        self.ix_tree = KDTree(self.ix_arr) if self.ix_arr is not None else None

        # Lane arrays & KDTree
        if lane_centroids:
            self.lane_centroids = np.array(lane_centroids, np.float32)  # (L,2)
            self.lane_headings  = np.array(lane_headings,  np.float32)
            self.lane_types     = np.array(lane_types,     np.int32)
            self.lane_speeds    = np.array(lane_speeds,    np.float32)
            self.lane_ids       = np.array(self.lane_ids,  np.int64)
            self.lane_tree      = KDTree(self.lane_centroids)
        else:
            self.lane_centroids = np.empty((0,2), np.float32); self.lane_tree = None
            self.lane_headings  = np.empty(0,     np.float32)
            self.lane_types     = np.empty(0,     np.int32)
            self.lane_speeds    = np.empty(0,     np.float32)
            self.lane_ids       = np.empty(0,     np.int64)

        # KDTrees for road-line / road-edge  (built once per scenario)
        def _make_tree(poly_list):
            if not poly_list:
                return None
            pts = np.concatenate(poly_list, 0)   # (M, 2)
            return KDTree(pts)

        self.solid_tree  = _make_tree(solid_pts)
        self.dashed_tree = _make_tree(dashed_pts)
        self.edge_tree   = _make_tree(edge_pts)

    # ------------------------------------------------------------------ #
    # Per-track query methods  (all vectorised)                            #
    # ------------------------------------------------------------------ #

    def nearest_lane_idx(self, positions):
        """Return index into lane arrays for each position row."""
        if self.lane_tree is None or len(positions) == 0:
            return np.zeros(len(positions), np.int64)
        _, idxs = self.lane_tree.query(positions[:, :2])
        return idxs

    def lane_properties(self, positions):
        """Return (heading, type, speed_limit, lane_id) arrays for each position."""
        idx = self.nearest_lane_idx(positions)
        if len(self.lane_centroids) == 0:
            T = len(positions)
            return (np.zeros(T, np.float32), np.zeros(T, np.int32),
                    np.zeros(T, np.float32), np.zeros(T, np.int64))
        return (self.lane_headings[idx],
                self.lane_types[idx],
                self.lane_speeds[idx],
                self.lane_ids[idx])

    def centroid_distances(self, positions, tree):
        """Min distance from each position to any centroid in a prebuilt KDTree."""
        if tree is None or len(positions) == 0:
            return np.full(len(positions), _INF32, np.float32)
        dists, _ = tree.query(positions[:, :2])
        return dists.astype(np.float32)

    def tree_distances(self, positions, tree):
        """Nearest-vertex distance using a prebuilt KDTree."""
        if tree is None or len(positions) == 0:
            return np.full(len(positions), _INF32, np.float32)
        dists, _ = tree.query(positions[:, :2])
        return dists.astype(np.float32)


# --------------------------------------------------------------------------- #
# Social features                                                              #
# --------------------------------------------------------------------------- #

def _build_social_features(ego_traj, all_trajs, k_neighbors=5, full_frames=91):
    T  = len(ego_traj['position'])
    F  = full_frames
    sid  = -np.ones((T, k_neighbors), np.int32)
    smsk =  np.zeros((T, k_neighbors), np.float32)
    sfeat=  np.zeros((T, k_neighbors, 11), np.float32)

    ego_raw = ego_traj.get('raw_track_id', -1)
    ndense  = {}
    for tid, traj in all_trajs.items():
        if tid == ego_raw:
            continue
        fidxs = traj['frame_idx']
        pd = np.full((F, 3), np.nan, np.float32)
        vd = np.full((F, 2), np.nan, np.float32)
        hd = np.full(F,       np.nan, np.float32)
        for i, fid in enumerate(fidxs):
            if 0 <= fid < F:
                pd[fid] = traj['position'][i]
                vd[fid] = traj['velocity'][i]
                hd[fid] = traj['heading'][i]
        ndense[tid] = {'pos': pd, 'vel': vd, 'hdg': hd,
                       'cls': CLASS_MAP.get(traj.get('class', pb2.Track.TYPE_UNSET), 3),
                       'size': traj.get('size', np.array([4.8, 1.8, 1.5], np.float32))}

    for i, fid in enumerate(ego_traj['frame_idx'][:T]):
        exy = ego_traj['position'][i, :2]
        eh  = float(ego_traj['heading'][i])
        ch, sh = np.cos(-eh), np.sin(-eh)

        dists, tids = [], []
        for tid, nd in ndense.items():
            np_ = nd['pos'][fid]
            if not np.any(np.isnan(np_)):
                dists.append(float(np.linalg.norm(exy - np_[:2])))
                tids.append(tid)
        if not dists:
            continue

        for k, si in enumerate(np.argsort(dists)[:k_neighbors]):
            nd   = ndense[tids[si]]
            npos = nd['pos'][fid];  nvel = nd['vel'][fid]
            nh   = float(nd['hdg'][fid]) if not np.isnan(nd['hdg'][fid]) else 0.0
            nvel = nvel if not np.any(np.isnan(nvel)) else np.zeros(2, np.float32)
            rel  = npos[:2] - exy
            sid[i,k]   = int(tids[si]) if str(tids[si]).lstrip('-').isdigit() else hash(tids[si])%10000
            smsk[i,k]  = 1.0
            sfeat[i,k] = [
                ch*rel[0]-sh*rel[1], sh*rel[0]+ch*rel[1],
                ch*nvel[0]-sh*nvel[1], sh*nvel[0]+ch*nvel[1],
                float(np.linalg.norm(nvel)), float(nh-eh),
                float(dists[si]), float(nd['cls']),
                float(nd['size'][0]), float(nd['size'][1]), float(nd['size'][2]),
            ]

    return sid, smsk, sfeat


# --------------------------------------------------------------------------- #
# Stop-reason                                                                  #
# --------------------------------------------------------------------------- #

_TL_STOP_STATES = frozenset({
    pb2.TrafficSignalLaneState.LANE_STATE_STOP,
    pb2.TrafficSignalLaneState.LANE_STATE_ARROW_STOP,
    pb2.TrafficSignalLaneState.LANE_STATE_FLASHING_STOP,
    pb2.TrafficSignalLaneState.LANE_STATE_CAUTION,
    pb2.TrafficSignalLaneState.LANE_STATE_ARROW_CAUTION,
    pb2.TrafficSignalLaneState.LANE_STATE_FLASHING_CAUTION,
})
_CLS_PED = float(CLASS_MAP[pb2.Track.TYPE_PEDESTRIAN])
_CLS_VEH = float(CLASS_MAP[pb2.Track.TYPE_VEHICLE])


def _point_in_polygon(point, polygon):
    x, y = float(point[0]), float(point[1])
    inside = False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = polygon[i]; xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and (x < (xj-xi)*(y-yi)/(yj-yi+1e-12)+xi):
            inside = not inside
        j = i
    return inside


def _assign_stop_reason(velocity, heading, traffic_light_state, occlusion_score,
                        social_features, social_mask, crosswalk_polygons, position,
                        speed_threshold=0.5, ped_close_dist=8.0, slow_lead_dist=15.0):
    T = len(velocity)
    sr = np.zeros(T, np.int32)
    for fid in range(T):
        tl  = int(traffic_light_state[fid]) if fid < len(traffic_light_state) else 0
        occ = float(occlusion_score[fid])   if fid < len(occlusion_score)     else 0.0
        pos = position[fid]
        hdg = float(heading[fid]) if fid < len(heading) else 0.0
        ch, sh = np.cos(hdg), np.sin(hdg)
        reason = 0

        if tl in _TL_STOP_STATES:
            reason = 1

        if reason == 0 and social_mask is not None and fid < len(social_mask):
            for k in range(social_mask.shape[1]):
                if (social_mask[fid,k] and social_features[fid,k,7]==_CLS_PED
                        and social_features[fid,k,6]<ped_close_dist):
                    reason = 2; break

        if reason == 0 and occ > 0.6:
            reason = 3

        if reason == 0 and social_mask is not None and fid < len(social_mask):
            for k in range(social_mask.shape[1]):
                if not (social_mask[fid,k] and social_features[fid,k,7]==_CLS_PED):
                    continue
                rx, ry = social_features[fid,k,0], social_features[fid,k,1]
                gx = pos[0]+ch*rx-sh*ry; gy = pos[1]+sh*rx+ch*ry
                if any(_point_in_polygon(np.array([gx,gy]), poly)
                       for poly in crosswalk_polygons):
                    reason = 5; break

        if reason == 0 and social_mask is not None and fid < len(social_mask):
            for k in range(social_mask.shape[1]):
                sf = social_features[fid,k]
                if (social_mask[fid,k] and sf[7]==_CLS_VEH
                        and sf[0]>0.0 and abs(sf[1])<2.0
                        and sf[6]<slow_lead_dist and sf[4]<speed_threshold):
                    reason = 4; break

        sr[fid] = reason
    return sr


# --------------------------------------------------------------------------- #
# Acceptability filter                                                          #
# --------------------------------------------------------------------------- #

def _is_acceptable(traj, min_len=15, min_avg_speed=0.5):
    vel   = traj['velocity']
    speed = np.linalg.norm(vel, axis=1) if vel.ndim > 1 else np.abs(vel)
    return (len(traj['position']) >= min_len
            and float(speed.mean() if len(speed) else 0) > min_avg_speed)


# --------------------------------------------------------------------------- #
# TFRecord iterator                                                             #
# --------------------------------------------------------------------------- #

def _iter_tfrecord(path):
    with open(path, 'rb') as fh:
        while True:
            lb = fh.read(8)
            if not lb:
                break
            length = struct.unpack('<Q', lb)[0]
            fh.read(4)
            data = fh.read(length)
            fh.read(4)
            yield data


# --------------------------------------------------------------------------- #
# Core: one scenario                                                            #
# --------------------------------------------------------------------------- #

def process_scenario(scenario):
    total_frames = (max(len(t.states) for t in scenario.tracks)
                    if scenario.tracks else 91)

    # Build scenario-level spatial indices (once per scenario)
    smap      = SceneMap(scenario)
    tl_by_lane = _build_tl_state_lookup(scenario, total_frames)

    raw = {}
    for track in scenario.tracks:
        frame_idx, position, heading, sizes = [], [], [], []
        for t, state in enumerate(track.states):
            if state.valid:
                frame_idx.append(t)
                position.append([state.center_x, state.center_y, state.center_z])
                heading.append(state.heading)
                sizes.append([state.length, state.width, state.height])
        if not frame_idx:
            continue

        position = np.array(position, np.float32)
        heading  = np.arctan2(np.sin(heading), np.cos(heading)).astype(np.float32)
        size_arr = np.array(sizes,    np.float32)

        vel, acc = _smooth_and_differentiate(position, frame_idx)
        vis_full = _build_visibility_mask(frame_idx, total_frames)
        occ_full = _causal_occlusion_score(vis_full)
        vis_mask = vis_full[frame_idx]
        occ_mask = occ_full[frame_idx]

        # --- vectorised map queries ---
        lane_hdg, lane_typ, lane_spd, lane_id_arr = smap.lane_properties(position)
        lane_id_list = lane_id_arr.tolist()

        traj = {
            'class':                CLASS_MAP.get(track.object_type, 3),
            'position':             position,
            'heading':              heading,
            'velocity':             vel,
            'acceleration':         acc,
            'size':                 size_arr.mean(0) if len(size_arr) else np.zeros(3,np.float32),
            'visibility_mask':      vis_mask,
            'visibility_mask_dense':vis_full,
            'occlusion_score':      occ_mask,
            'occlusion_score_dense':occ_full,
            'occluder_class':       np.where(occ_mask > 0.5, 1, 0).astype(np.int32),
            'traffic_light_state':  _traffic_light_state_for_track(
                                        position, frame_idx, lane_id_list, tl_by_lane),
            'dist_to_crosswalk':    smap.centroid_distances(position, smap.cw_tree),
            'dist_to_intersection': smap.centroid_distances(position, smap.ix_tree),
            'lane_direction':       lane_hdg,
            'lane_type':            lane_typ,
            'speed_limit_mph':      lane_spd,
            'dist_to_road_edge':    smap.tree_distances(position, smap.edge_tree),
            'dist_to_solid_line':   smap.tree_distances(position, smap.solid_tree),
            'dist_to_dashed_line':  smap.tree_distances(position, smap.dashed_tree),
            'frame_idx':            frame_idx,
            'raw_track_id':         track.id,
        }

        if _is_acceptable(traj):
            raw[track.id] = traj

    # Social + stop-reason
    final = {}
    for tid, traj in raw.items():
        sids, smsk, sfeat = _build_social_features(
            traj, raw, k_neighbors=5, full_frames=total_frames)
        sr = _assign_stop_reason(
            velocity=traj['velocity'], heading=traj['heading'],
            traffic_light_state=traj['traffic_light_state'],
            occlusion_score=traj['occlusion_score'],
            social_features=sfeat, social_mask=smsk,
            crosswalk_polygons=smap.cw_polygons, position=traj['position'])
        out = {k: traj[k] for k in (
            'class','position','heading','velocity','acceleration','size',
            'visibility_mask','visibility_mask_dense',
            'occlusion_score','occlusion_score_dense','occluder_class',
            'traffic_light_state',
            'dist_to_crosswalk','dist_to_intersection',
            'lane_direction','lane_type','speed_limit_mph',
            'dist_to_road_edge','dist_to_solid_line','dist_to_dashed_line',
            'frame_idx',
        )}
        out['social_ids']     = sids
        out['social_mask']    = smsk
        out['social_features']= sfeat
        out['stop_reason']    = sr
        final[tid] = normalise_traj(out)

    return final


# --------------------------------------------------------------------------- #
# One TFRecord shard                                                            #
# --------------------------------------------------------------------------- #

def process_one_tfrecord(file_path):
    results = []
    for data in _iter_tfrecord(file_path):
        scenario = pb2.Scenario()
        scenario.ParseFromString(data)
        traj_dict = process_scenario(scenario)
        if traj_dict:
            results.append(traj_dict)
    return results


# --------------------------------------------------------------------------- #
# Entry point                                                                   #
# --------------------------------------------------------------------------- #

def main():
    freeze_support()
    parser = argparse.ArgumentParser(
        description="Process Waymo Motion TFRecord shards → trajectory numpy archive.")
    parser.add_argument('--shards-dir',  default='downloaded_shards')
    parser.add_argument('--output-file', default='training_json.npy')
    args = parser.parse_args()

    tfrecords = sorted(glob.glob(os.path.join(args.shards_dir, '*.tfrecord*')))
    if not tfrecords:
        print(f"No TFRecord shards found in {args.shards_dir}")
        return

    print(f"Processing {len(tfrecords)} shards sequentially  →  {args.output_file}")

    all_data = []
    for shard_idx, shard_path in enumerate(tfrecords):
        shard_name = os.path.basename(shard_path)
        print(f"\nShard {shard_idx + 1}/{len(tfrecords)}: {shard_name}")
        records = list(_iter_tfrecord(shard_path))
        shard_scenes = 0
        for rec_idx, data in enumerate(tqdm(records, desc=f"  Scenarios", unit="sc")):
            scenario = pb2.Scenario()
            scenario.ParseFromString(data)
            traj_dict = process_scenario(scenario)
            if traj_dict:
                all_data.append(traj_dict)
                shard_scenes += 1
        print(f"  → {shard_scenes} scenes kept from this shard (total so far: {len(all_data)})")

    np.save(args.output_file, np.asarray(all_data, dtype=object))
    print(f"\nSaved {len(all_data)} scenes  →  {args.output_file}")


if __name__ == "__main__":
    main()
