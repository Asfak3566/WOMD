# final comprehensive diagnostic visualizer with occlusion, signals, and labeling
import os
import glob
import struct
import numpy as np
cv2 = __import__('cv2') # ensure we can override its usage below
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation as R

import waymo_scene_pb2 as pb2
from scipy.signal import savgol_filter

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

# Dataset path
dataset_path = "downloaded_shards"

type_map = {
    pb2.Track.TYPE_UNSET: "UNKNOWN",
    pb2.Track.TYPE_VEHICLE: "VEHICLE",
    pb2.Track.TYPE_PEDESTRIAN: "PEDESTRIAN",
    pb2.Track.TYPE_CYCLIST: "CYCLIST",
    pb2.Track.TYPE_OTHER: "OTHER"
}

TYPE_COLOR_MAP = {
    pb2.Track.TYPE_VEHICLE: (0, 180, 255),    # Light Blue
    pb2.Track.TYPE_PEDESTRIAN: (0, 255, 120), # Green
    pb2.Track.TYPE_CYCLIST: (0, 120, 255),   # Orange-ish (Wait, BGR) -> (255, 120, 0) is blue-ish
    # Let's fix colors for BGR:
    # VEHICLE: (255, 180, 0) -> Blue
    # PEDESTRIAN: (120, 255, 0) -> Green
    # CYCLIST: (0, 165, 255) -> Orange
}
# BGR Colors
VEH_COLOR = (255, 180, 0) 
PED_COLOR = (120, 255, 0)
CYC_COLOR = (0, 165, 255) # Orange

# Mapping for traffic signals
signal_color_map = {
    pb2.TrafficSignalLaneState.LANE_STATE_ARROW_STOP: (0, 0, 255),
    pb2.TrafficSignalLaneState.LANE_STATE_ARROW_CAUTION: (0, 255, 255),
    pb2.TrafficSignalLaneState.LANE_STATE_ARROW_GO: (0, 255, 0),
    pb2.TrafficSignalLaneState.LANE_STATE_STOP: (0, 0, 255),
    pb2.TrafficSignalLaneState.LANE_STATE_CAUTION: (0, 255, 255),
    pb2.TrafficSignalLaneState.LANE_STATE_GO: (0, 255, 0),
    pb2.TrafficSignalLaneState.LANE_STATE_FLASHING_STOP: (0, 0, 180),
    pb2.TrafficSignalLaneState.LANE_STATE_FLASHING_CAUTION: (0, 180, 180),
}

# === CONFIG ===
panel_width = 340
canvas_size_w, canvas_size_h = 1000, 1000
full_frame_size = (canvas_size_w + panel_width, canvas_size_h)
scale = 0.3  # meters per pixel
origin = np.array([canvas_size_w // 2, canvas_size_h // 2])

OCCLUSION_THRESHOLD = 80.0 # Highlight if visibility < 80%

def get_box_corners(state):
    l, w = state.length, state.width
    corners = np.array([[l/2, w/2], [l/2, -w/2], [-l/2, -w/2], [-l/2, w/2]])
    yaw = state.heading
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    return (rot @ corners.T).T + np.array([state.center_x, state.center_y])

def to_image_coords(xy, view_center):
    shifted = xy - view_center
    shifted[:, 1] = -shifted[:, 1]
    return np.round(origin + shifted / scale).astype(int)

def _iter_tfrecord_records(path):
    with open(path, 'rb') as fh:
        while True:
            lb = fh.read(8)
            if not lb: break
            length = struct.unpack('<Q', lb)[0]
            fh.read(4); d = fh.read(length); fh.read(4)
            yield d

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('comprehensive_verification.mp4', fourcc, 10.0, full_frame_size)

tfrecords = sorted(glob.glob(os.path.join(dataset_path, '*.tfrecord*')))

# Colors
BG_COLOR = (12, 12, 12)
GRID_COLOR = (30, 30, 30)
EGO_COLOR = (255, 200, 0) # Gold
VEH_COLOR = (0, 180, 255) # Light Blue
PED_COLOR = (0, 255, 120) # Green
OCC_COLOR = (255, 0, 255) # Magenta
CROSSWALK_COLOR = (40, 80, 80) # Dark Teal Fill

frame_limit = 1500
total_frames = 0

for file_path in tfrecords:
    if total_frames >= frame_limit: break
    for data in _iter_tfrecord_records(file_path):
        if total_frames >= frame_limit: break
        scenario = pb2.Scenario()
        scenario.ParseFromString(data)
        
        num_frames = len(scenario.timestamps_seconds)
        sdc_idx = scenario.sdc_track_index
        view_center = np.array([0.0, 0.0])
        if sdc_idx >= 0:
            for s in scenario.tracks[sdc_idx].states:
                if s.valid: view_center = np.array([s.center_x, s.center_y]); break

        # --- 1. Advanced Map Caching ---
        lane_map = {}
        crosswalk_map = []
        solid_pts, dashed_pts, edge_pts, ix_pts = [], [], [], []
        lane_centroids, lane_props = [], []

        for feat in scenario.map_features:
            if feat.HasField('lane') and len(feat.lane.polyline) > 0:
                lane_map[feat.id] = np.array([feat.lane.polyline[-1].x, feat.lane.polyline[-1].y])
                pts = np.array([[p.x, p.y] for p in feat.lane.polyline], np.float32)
                if len(pts) >= 2:
                    dx, dy = pts[1] - pts[0]
                    lane_centroids.append(pts.mean(0))
                    lane_props.append({
                        'id': feat.id, 'type': feat.lane.type,
                        'speed': feat.lane.speed_limit_mph,
                        'heading': np.arctan2(dy, dx)
                    })
            elif feat.HasField('crosswalk'):
                crosswalk_map.append(np.array([[p.x, p.y] for p in feat.crosswalk.polygon]))
            elif feat.HasField('stop_sign') and feat.stop_sign.HasField('position'):
                p = feat.stop_sign.position
                ix_pts.append([p.x, p.y])
            elif feat.HasField('road_line'):
                pts = np.array([[p.x, p.y] for p in feat.road_line.polyline], np.float32)
                if len(pts):
                    if feat.road_line.type in _SOLID_LINE_TYPES: solid_pts.append(pts)
                    elif feat.road_line.type in _DASHED_LINE_TYPES: dashed_pts.append(pts)
            elif feat.HasField('road_edge'):
                pts = np.array([[p.x, p.y] for p in feat.road_edge.polyline], np.float32)
                if len(pts): edge_pts.append(pts)

        def _make_tree(poly_list):
            if not poly_list: return None
            return KDTree(np.concatenate(poly_list, 0))

        solid_tree = _make_tree(solid_pts)
        dashed_tree = _make_tree(dashed_pts)
        edge_tree = _make_tree(edge_pts)
        ix_tree = KDTree(np.array(ix_pts)) if ix_pts else None
        lane_tree = KDTree(np.array(lane_centroids)) if lane_centroids else None
        cw_centroids = [p.mean(axis=0) for p in crosswalk_map]
        cw_tree = KDTree(np.array(cw_centroids)) if cw_centroids else None

        # --- 2. SDC Pre-calculation (Kinematics & Scene Context) ---
        sdc_traj_data = None
        if sdc_idx >= 0:
            track = scenario.tracks[sdc_idx]
            f_idx, pos, hdg = [], [], []
            for t_idx, st in enumerate(track.states):
                if st.valid:
                    f_idx.append(t_idx)
                    pos.append([st.center_x, st.center_y, st.center_z])
                    hdg.append(st.heading)
            
            if f_idx:
                pos_arr = np.array(pos, np.float32)
                def _sparse_diff(v, f):
                    if len(f) < 2: return np.zeros_like(v)
                    dt = 0.1; out = np.empty_like(v)
                    for i in range(len(v)):
                        if i == 0: out[i] = (v[1]-v[0])/dt
                        elif i == len(v)-1: out[i] = (v[-1]-v[-2])/dt
                        else: out[i] = (v[i+1]-v[i-1])/(2*dt)
                    return out
                
                win = 9 if len(pos_arr) >= 9 else (len(pos_arr) if len(pos_arr)%2==1 else max(len(pos_arr)-1, 3))
                smooth_pos = savgol_filter(pos_arr, win, 3, axis=0) if len(pos_arr) >= 5 else pos_arr
                vel_arr = _sparse_diff(smooth_pos, f_idx)
                acc_arr = _sparse_diff(vel_arr, f_idx)
                
                sdc_traj_data = {
                    'frames': f_idx, 'vel': vel_arr, 'acc': acc_arr,
                    'pos_map': {f: i for i, f in enumerate(f_idx)}
                }

        # Track visibility
        valid_counts = np.zeros(len(scenario.tracks))
        observed_counts = np.zeros(len(scenario.tracks))

        print(f"Opening Scenario {scenario.scenario_id[:8]}...")
        
        for t in range(num_frames):
            if total_frames >= frame_limit: break
            
            full_canvas = np.ones((full_frame_size[1], full_frame_size[0], 3), dtype=np.uint8) * BG_COLOR[0]
            panel = full_canvas[:, :panel_width]
            canvas = full_canvas[:, panel_width:]
            
            # --- 1. Map, Grid, & Crosswalks ---
            for gx in np.arange(np.floor((view_center[0]-500*scale)/10)*10, (view_center[0]+500*scale)+10, 10):
                pts = to_image_coords(np.array([[gx, view_center[1]-500*scale],[gx, view_center[1]+500*scale]]), view_center)
                cv2.line(canvas, tuple(pts[0]), tuple(pts[1]), GRID_COLOR, 1)
            for gy in np.arange(np.floor((view_center[1]-500*scale)/10)*10, (view_center[1]+500*scale)+10, 10):
                pts = to_image_coords(np.array([[view_center[0]-500*scale, gy],[view_center[0]+500*scale, gy]]), view_center)
                cv2.line(canvas, tuple(pts[0]), tuple(pts[1]), GRID_COLOR, 1)

            for poly in crosswalk_map:
                pts = to_image_coords(poly, view_center)
                cv2.fillPoly(canvas, [pts.reshape((-1, 1, 2))], CROSSWALK_COLOR)

            for feat in scenario.map_features:
                if feat.HasField('road_line') or feat.HasField('road_edge') or feat.HasField('lane'):
                    p = feat.road_line.polyline if feat.HasField('road_line') else feat.road_edge.polyline if feat.HasField('road_edge') else feat.lane.polyline
                    pts = to_image_coords(np.array([[p.x, p.y] for p in p]), view_center)
                    if len(pts) > 1: cv2.polylines(canvas, [pts.reshape((-1, 1, 2))], False, (80,80,80), 1)

            # --- 2. Traffic Signals ---
            signal_counts = {"RED": 0, "GREEN": 0, "YELLOW": 0}
            if t < len(scenario.dynamic_map_states):
                for signal in scenario.dynamic_map_states[t].lane_states:
                    if signal.lane in lane_map:
                        col = signal_color_map.get(signal.state, None)
                        if col:
                            pos = lane_map[signal.lane]
                            img_pt = to_image_coords(np.array([pos]), view_center)[0]
                            cv2.circle(canvas, tuple(img_pt), 8, col, -1)
                            cv2.circle(canvas, tuple(img_pt), 12, col, 1) # Halo
                            if col == (0,0,255): signal_counts["RED"]+=1
                            elif col == (0,255,0): signal_counts["GREEN"]+=1
                            elif col == (0,255,255): signal_counts["YELLOW"]+=1

            # --- 3. Objects & Occlusion ---
            occ_list = []
            for i, track in enumerate(scenario.tracks):
                state = track.states[t]
                if state.valid:
                    valid_counts[i] += 1
                    observed_counts[i] = t + 1
                elif observed_counts[i] > 0:
                    observed_counts[i] = t + 1
                
                if not state.valid: continue
                
                score = (valid_counts[i] / observed_counts[i]) * 100
                v = np.sqrt(state.velocity_x**2 + state.velocity_y**2)
                if score < OCCLUSION_THRESHOLD: occ_list.append((track.id, score))
                
                c = get_box_corners(state)
                img_pts = to_image_coords(c, view_center)
                
                # Determine Color
                if score < OCCLUSION_THRESHOLD:
                    col = OCC_COLOR
                elif i == sdc_idx:
                    col = EGO_COLOR
                elif track.object_type == pb2.Track.TYPE_VEHICLE:
                    col = VEH_COLOR
                elif track.object_type == pb2.Track.TYPE_PEDESTRIAN:
                    col = PED_COLOR
                elif track.object_type == pb2.Track.TYPE_CYCLIST:
                    col = CYC_COLOR
                else:
                    col = (100, 100, 100) # Gray for unknown
                
                cv2.polylines(canvas, [img_pts.reshape((-1, 1, 2))], True, col, 2)
                
                # --- Trajectory Visualization (History & Future) ---
                # Past History (Solid Tail)
                hist_len = 20
                start_hist = max(0, t - hist_len)
                hist_pts = []
                for h_idx in range(start_hist, t + 1):
                    ps = track.states[h_idx]
                    if ps.valid:
                        hist_pts.append([ps.center_x, ps.center_y])
                if len(hist_pts) > 1:
                    hist_bev = to_image_coords(np.array(hist_pts), view_center).astype(int)
                    cv2.polylines(canvas, [hist_bev.reshape((-1, 1, 2))], False, col, 1, cv2.LINE_AA)

                # Future Ground Truth (Dashed Path)
                fut_pts = []
                for f_idx in range(t + 1, len(track.states)):
                    fs = track.states[f_idx]
                    if fs.valid:
                        fut_pts.append([fs.center_x, fs.center_y])
                    else:
                        break 
                if len(fut_pts) > 1:
                    fut_bev = to_image_coords(np.array(fut_pts), view_center).astype(int)
                    for j in range(0, len(fut_bev) - 1, 2): # Simple dash effect
                        cv2.line(canvas, tuple(fut_bev[j]), tuple(fut_bev[j+1]), col, 1, cv2.LINE_AA)

                # Per-vehicle ID and Velocity Label
                text_pos = to_image_coords(np.array([[state.center_x, state.center_y]]), view_center)[0]
                label = f"ID:{track.id} {v:.1f}m/s"
                cv2.putText(canvas, label, (text_pos[0]-25, text_pos[1]-15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255,255,255), 1, cv2.LINE_AA)

            # --- 4. Final Diagnostic Panel ---
            cy = 40
            cv2.putText(panel, "DIAGNOSTICS", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA); cy+=45
            cv2.putText(panel, f"Scenario: {scenario.scenario_id[:12]}", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (140,140,140), 1, cv2.LINE_AA); cy+=20
            cv2.putText(panel, f"Timeline: {scenario.timestamps_seconds[t]:.2f}s", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1, cv2.LINE_AA); cy+=20
            cv2.putText(panel, f"Frame: {total_frames+1}/{frame_limit}", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 120), 1, cv2.LINE_AA); cy+=45
            
            cv2.putText(panel, "TRAFFIC SIGNALS", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2, cv2.LINE_AA); cy+=25
            cv2.putText(panel, f"Signals: R:{signal_counts['RED']} Y:{signal_counts['YELLOW']} G:{signal_counts['GREEN']}", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1, cv2.LINE_AA); cy+=45
            
            cv2.putText(panel, "OCCLUSION ALERTS", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2, cv2.LINE_AA); cy+=25
            if occ_list:
                for oid, score in sorted(occ_list, key=lambda x: x[1])[:5]:
                    cv2.putText(panel, f"ID {oid}: {score:.1f}% Visibility", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, OCC_COLOR, 1, cv2.LINE_AA); cy+=20
            else:
                cv2.putText(panel, "Visibility: Nominal", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100,100,100), 1, cv2.LINE_AA); cy+=20
            cy+=45
            
            if sdc_idx >= 0 and scenario.tracks[sdc_idx].states[t].valid:
                s = scenario.tracks[sdc_idx].states[t]
                
                # --- Advanced Feature Calculation ---
                curr_pos = np.array([s.center_x, s.center_y, s.center_z], np.float32)
                vx, vy, ax, ay = 0.0, 0.0, 0.0, 0.0
                if sdc_traj_data and t in sdc_traj_data['pos_map']:
                    idx = sdc_traj_data['pos_map'][t]
                    vx, vy = sdc_traj_data['vel'][idx][0], sdc_traj_data['vel'][idx][1]
                    ax, ay = sdc_traj_data['acc'][idx][0], sdc_traj_data['acc'][idx][1]
                
                min_dist_cw = cw_tree.query(curr_pos[:2])[0] if cw_tree else np.inf
                min_dist_ix = ix_tree.query(curr_pos[:2])[0] if ix_tree else np.inf
                min_dist_edge = edge_tree.query(curr_pos[:2])[0] if edge_tree else np.inf
                min_dist_solid = solid_tree.query(curr_pos[:2])[0] if solid_tree else np.inf
                min_dist_dashed = dashed_tree.query(curr_pos[:2])[0] if dashed_tree else np.inf
                
                lane_idx = lane_tree.query(curr_pos[:2])[1] if lane_tree else None
                lane_hdg, lane_type, speed_limit = 0.0, 0, 0.0
                if lane_idx is not None:
                    lp = lane_props[lane_idx]
                    lane_hdg, lane_type, speed_limit = lp['heading'], lp['type'], lp['speed']
                
                # Define neighbors first for stop_reason and HUD
                neighbors = []
                for i, n_track in enumerate(scenario.tracks):
                    if i == sdc_idx or not n_track.states[t].valid: continue
                    n_dist = np.linalg.norm(curr_pos[:2] - np.array([n_track.states[t].center_x, n_track.states[t].center_y], np.float32))
                    neighbors.append((n_track.id, n_dist, n_track.states[t], n_track.object_type))
                neighbors = sorted(neighbors, key=lambda x: x[1])[:5]

                occ_score = (1.0 - valid_counts[sdc_idx] / observed_counts[sdc_idx]) if observed_counts[sdc_idx] > 0 else 0.0
                stop_reason = 0 
                # Behaviour logic
                _TL_STOP_STATES = {1, 2, 3, 5, 6, 7}
                is_tl_stop = False
                if t < len(scenario.dynamic_map_states):
                    for ls in scenario.dynamic_map_states[t].lane_states:
                        if ls.state in _TL_STOP_STATES: is_tl_stop = True; break
                if is_tl_stop: stop_reason = 1
                elif any(dist < 8.0 and ntp == pb2.Track.TYPE_PEDESTRIAN for nid, dist, nst, ntp in neighbors): stop_reason = 2
                elif occ_score > 0.6: stop_reason = 3
                elif any(dist < 15.0 and ntp == pb2.Track.TYPE_VEHICLE and np.hypot(nst.velocity_x, nst.velocity_y) < 0.5 for nid, dist, nst, ntp in neighbors): stop_reason = 4
                
                STOP_REASONS = {0: "None", 1: "Traffic Light", 2: "Pedestrian", 3: "Occlusion", 4: "Slow Lead", 5: "Crosswalk"}

                # --- UI Rendering ---
                cv2.putText(panel, "KINEMATIC", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,180,255), 2, cv2.LINE_AA); cy+=25
                cv2.putText(panel, f"Pos: ({s.center_x:.1f}, {s.center_y:.1f})", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,200), 1, cv2.LINE_AA); cy+=18
                cv2.putText(panel, f"Heading: {s.heading:.2f} rad", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,200), 1, cv2.LINE_AA); cy+=18
                cv2.putText(panel, f"Vel (vx,vy): ({vx:.1f}, {vy:.1f}) m/s", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,255), 1, cv2.LINE_AA); cy+=18
                cv2.putText(panel, f"Acc (ax,ay): ({ax:.1f}, {ay:.1f}) m/s2", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,150), 1, cv2.LINE_AA); cy+=18
                cv2.putText(panel, f"Size (LxWxH): {s.length:.1f}x{s.width:.1f}x{s.height:.1f}m", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,200), 1, cv2.LINE_AA); cy+=30
                
                cv2.putText(panel, "VISIBILITY & OCCLUSION", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,255), 2, cv2.LINE_AA); cy+=25
                cv2.putText(panel, f"Vis Mask / Score: {occ_score:.2f}", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,200), 1, cv2.LINE_AA); cy+=18
                cv2.putText(panel, f"Occluder Class: {1 if occ_score > 0.5 else 0}", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,200), 1, cv2.LINE_AA); cy+=30
                
                cv2.putText(panel, "SCENE CONTEXT", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2, cv2.LINE_AA); cy+=25
                cv2.putText(panel, f"Dist to Crosswalk: {min_dist_cw:.1f}m", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,200), 1, cv2.LINE_AA); cy+=18
                cv2.putText(panel, f"Dist to Stop-Sign: {min_dist_ix:.1f}m", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,200), 1, cv2.LINE_AA); cy+=18
                cv2.putText(panel, f"Lane Dir: {lane_hdg:.2f} rad", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,200), 1, cv2.LINE_AA); cy+=18
                cv2.putText(panel, f"Lane Type: {lane_type} | Speed: {speed_limit:.1f}mph", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,200), 1, cv2.LINE_AA); cy+=18
                cv2.putText(panel, f"Dist Edge / Solid: {min_dist_edge:.1f} / {min_dist_solid:.1f}m", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,200), 1, cv2.LINE_AA); cy+=18
                cv2.putText(panel, f"Dist Dashed: {min_dist_dashed:.1f}m", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,200), 1, cv2.LINE_AA); cy+=30
                
                cv2.putText(panel, "SOCIAL & BEHAVIOUR", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,150,0), 2, cv2.LINE_AA); cy+=25
                cv2.putText(panel, f"Stop Reason: {STOP_REASONS[stop_reason]}", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,255) if stop_reason > 0 else (200,200,200), 1, cv2.LINE_AA); cy+=20
                for nid, dist, nstate, ntype in neighbors:
                    label = f"ID {nid}: {dist:.1f}m [{nstate.length:.1f}x{nstate.width:.1f}m]"
                    cv2.putText(panel, label, (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160,160,160), 1, cv2.LINE_AA); cy+=15
                
                cy+=20
                cv2.putText(panel, "8-CORNER GEOMETRY", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150,150,150), 1, cv2.LINE_AA); cy+=20
                corners = get_box_corners(s)
                for idx, pt in enumerate(corners):
                    cv2.putText(panel, f"C{idx+1}: ({pt[0]:.1f}, {pt[1]:.1f})", (20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (120,120,120), 1, cv2.LINE_AA); cy+=14

            if t == 0: cv2.putText(canvas, "SCENARIO RESET", (330, 500), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 2)
            out.write(full_canvas); total_frames += 1

out.release(); print(f"Final Visualizer Saved: comprehensive_verification.mp4 ({total_frames} frames)")
