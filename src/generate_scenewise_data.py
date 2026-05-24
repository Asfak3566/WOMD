# this code generates point cloud daqta
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import glob
import os
import tensorflow.compat.v1 as tf
import numpy as np

tf.enable_eager_execution()

from waymo_open_dataset.utils import  frame_utils
from waymo_open_dataset import dataset_pb2 as open_dataset

from scipy.spatial.transform import Rotation

import open3d as o3d
from tqdm import tqdm
from multiprocessing import Pool, freeze_support, cpu_count


def get_transformation_matrix(cx, cy, cz, heading):
    rot = Rotation.from_euler('z', heading).as_matrix()
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = [cx, cy, cz]
    return T

dataset_path = "/thinkmate_ainin/dataset/waymo_open_dataset_v_1_4_3/training"
target_storage_path = "/thinkmate_ainin/dataset/waymo_open_dataset_v_1_4_3/shapes"

type_map = {
    0: "UNKNOWN",
    1: "VEHICLE",
    2: "PEDESTRIAN",
    3: "SIGN",
    4: "CYCLIST"
}

required_classes = [2, 4]
working_mode = 'max'  # or 'all' possible --> max points timestamp to take or all points stacked to take ?
min_points_required = 20
ground_removal_m = 0.2

# file_path = os.path.join(dataset_path, "segment-15832924468527961_1564_160_1584_160_with_camera_labels.tfrecord")

def process_one_tfrecord(file_path):

    track_file_name = file_path.split('/')[-1].split('.')[0]

    # Load the TFRecord
    dataset = tf.data.TFRecordDataset(file_path, compression_type='')

    track_wise_data = {c:{} for c in required_classes}

    for data in tqdm(dataset):

        frame = open_dataset.Frame()
        frame.ParseFromString(data.numpy())

        # Parse range images
        (range_images, camera_projections, seg_labels, range_image_top_pose) = \
            frame_utils.parse_range_image_and_camera_projection(frame)

        points, cp_points = frame_utils.convert_range_image_to_point_cloud(
            frame,
            range_images,
            camera_projections,
            range_image_top_pose)

        points_all = np.concatenate(points, axis=0)  # (N, 3)
        v_points = np.hstack([points_all[:, :3], np.ones((points_all.shape[0], 1))])  # [N, 4]

        for label in frame.laser_labels:
            if label.type not in required_classes:
                continue

            cx, cy, cz = label.box.center_x, label.box.center_y, label.box.center_z
            l, w, h = label.box.length, label.box.width, label.box.height
            heading = label.box.heading

            v_T_o = get_transformation_matrix(cx, cy, cz, heading)
            o_T_v = np.linalg.inv(v_T_o)

            points_obj = (o_T_v @ v_points.T).T[:, :3]
            mask = np.all(np.abs(points_obj) <= [l / 2, w / 2, h / 2], axis=1)

            o_points_o = points_obj[mask]

            if label.id not in track_wise_data[label.type].keys():
                track_wise_data[label.type][label.id] = {
                    'points': [],
                    'type': label.type,
                    'max_index': 0
                }

            track_wise_data[label.type][label.id]['points'].append(o_points_o)
            if len(o_points_o) > len(track_wise_data[label.type][label.id]['points'][track_wise_data[label.type][label.id]['max_index']]):
                track_wise_data[label.type][label.id]['max_index'] = len(track_wise_data[label.type][label.id]['points']) - 1


    for class_id, class_data in track_wise_data.items():
        os.makedirs(os.path.join(target_storage_path, type_map[class_id]), exist_ok=True)
        for tid, tdata in class_data.items():
            if working_mode == 'max':
                all_points = np.array(tdata['points'][tdata['max_index']]).reshape(-1, 3)
            else:
                all_points = np.vstack([t for t in tdata['points'] if len(t)]).reshape(-1, 3)

            if len(all_points) < min_points_required:
                continue

            all_points = all_points[all_points[:, 2] > (all_points[:, 2].min() + ground_removal_m)]

            # pcd = o3d.geometry.PointCloud()
            # pcd.points = o3d.utility.Vector3dVector(all_points)
            # o3d.visualization.draw_geometries([pcd])

            np.save(os.path.join(target_storage_path, type_map[class_id], track_file_name + '___' + tid + ".npy"), all_points)



    # keys_to_pop = []
    # for tid, tdata in track_wise_data.items():
    #     all_points = [t for t in tdata['points'] if len(t)]
    #     if len(all_points):
    #         # tdata['points'] = np.vstack(all_points).tolist()
    #         tdata['points'] = tdata['points'][tdata['max_index']].tolist()
    #     else:
    #         keys_to_pop.append(tid)
    #
    # for k in keys_to_pop:
    #     track_wise_data.pop(k)
    #
    # with open(file_path.replace('.tfrecord', '_track_data.json'), 'w') as f:
    #     json.dump(track_wise_data, f)
    #
    #
    # for tid, tdata in track_wise_data.items():
    #     if True:  # tdata['type'] == 1:
    #         pcd = o3d.geometry.PointCloud()
    #         pcd.points = o3d.utility.Vector3dVector(np.asarray(tdata['points']))
    #         o3d.visualization.draw_geometries([pcd])
    #
    # break


if __name__ == "__main__":
    freeze_support()

    tfrecords = sorted(glob.glob(os.path.join(dataset_path, '*.tfrecord')))

    # for file_path in tfrecords[1:]:
    #     process_one_tfrecord(file_path)

    with Pool(processes=cpu_count() // 2) as pool:
        pool.map(process_one_tfrecord, tfrecords)