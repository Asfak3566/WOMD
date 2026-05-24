import argparse
import json
import os
import struct
import importlib.util
from pathlib import Path

def _iter_tfrecord_records(tfrecord_path):
    with open(tfrecord_path, 'rb') as tfrecord_file:
        while True:
            length_bytes = tfrecord_file.read(8)
            if not length_bytes:
                break
            if len(length_bytes) != 8:
                raise ValueError(f"Corrupted TFRecord: incomplete length header in {tfrecord_path}")

            record_length = struct.unpack('<Q', length_bytes)[0]
            length_crc = tfrecord_file.read(4)
            if len(length_crc) != 4:
                raise ValueError(f"Corrupted TFRecord: incomplete length CRC in {tfrecord_path}")

            record_data = tfrecord_file.read(record_length)
            if len(record_data) != record_length:
                raise ValueError(f"Corrupted TFRecord: truncated record body in {tfrecord_path}")

            data_crc = tfrecord_file.read(4)
            if len(data_crc) != 4:
                raise ValueError(f"Corrupted TFRecord: incomplete data CRC in {tfrecord_path}")

            yield record_data

def _import_minimal_scenario_pb():
    module_path = Path(__file__).with_name('waymo_minimal_pb2.py')
    spec = importlib.util.spec_from_file_location('waymo_minimal_pb2', module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load minimal Waymo proto from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def _summarise_frame_shard(shard_path, max_frames):
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

    checked_frames = 0
    first_context_name = None
    first_timestamp_micros = None
    first_num_laser_labels = None
    first_num_map_features = None

    from waymo_open_dataset import dataset_pb2

    for raw_record in _iter_tfrecord_records(shard_path):
        frame = dataset_pb2.Frame()
        frame.ParseFromString(raw_record)
        if checked_frames == 0:
            first_context_name = frame.context.name
            first_timestamp_micros = int(frame.timestamp_micros)
            first_num_laser_labels = len(frame.laser_labels)
            first_num_map_features = len(frame.map_features)
        checked_frames += 1
        if checked_frames >= max_frames:
            break

    if checked_frames == 0:
        raise ValueError(f"No records found in shard: {shard_path}")

    summary = {
        'shard_path': str(Path(shard_path).resolve()),
        'file_size_bytes': Path(shard_path).stat().st_size,
        'proto_type': 'Frame',
        'frames_checked': checked_frames,
        'first_context_name': first_context_name,
        'first_timestamp_micros': first_timestamp_micros,
        'first_num_laser_labels': first_num_laser_labels,
        'first_num_map_features': first_num_map_features,
    }
    return summary

def _summarise_minimal_scenario_shard(shard_path, max_frames):
    minimal_pb2 = _import_minimal_scenario_pb()

    checked_records = 0
    first_scenario_id = None
    first_num_tracks = None
    first_track_id = None
    first_track_num_states = None
    first_track_object_type = None

    for raw_record in _iter_tfrecord_records(shard_path):
        scenario = minimal_pb2.Scenario()
        scenario.ParseFromString(raw_record)
        if checked_records == 0:
            first_scenario_id = scenario.scenario_id
            first_num_tracks = len(scenario.tracks)
            if scenario.tracks:
                first_track_id = int(scenario.tracks[0].id)
                first_track_num_states = len(scenario.tracks[0].states)
                first_track_object_type = int(scenario.tracks[0].object_type)
        checked_records += 1
        if checked_records >= max_frames:
            break

    if checked_records == 0:
        raise ValueError(f"No records found in shard: {shard_path}")

    return {
        'shard_path': str(Path(shard_path).resolve()),
        'file_size_bytes': Path(shard_path).stat().st_size,
        'proto_type': 'Scenario',
        'records_checked': checked_records,
        'first_scenario_id': first_scenario_id,
        'first_num_tracks': first_num_tracks,
        'first_track_id': first_track_id,
        'first_track_num_states': first_track_num_states,
        'first_track_object_type': first_track_object_type,
    }

def validate_shard(shard_path, max_frames=5, proto='auto'):
    if proto not in {'auto', 'frame', 'minimal'}:
        raise ValueError(f"Unsupported proto mode: {proto}")

    if proto in {'auto', 'frame'}:
        try:
            summary = _summarise_frame_shard(shard_path, max_frames)
            print(json.dumps(summary, indent=2))
            return summary
        except Exception:
            if proto == 'frame':
                raise

    summary = _summarise_minimal_scenario_shard(shard_path, max_frames)
    print(json.dumps(summary, indent=2))
    return summary

def main():
    parser = argparse.ArgumentParser(description="Validate that one TFRecord shard is readable as a Waymo stream.")
    parser.add_argument('--shard-path', required=True)
    parser.add_argument('--max-frames', type=int, default=5)
    parser.add_argument('--proto', choices=['auto', 'frame', 'minimal'], default='auto')
    
    args = parser.parse_args()
    validate_shard(args.shard_path, max_frames=args.max_frames, proto=args.proto)

if __name__ == "__main__":
    main()
