# -*- coding: utf-8 -*-
"""Minimal protobuf definitions for Waymo Motion `Scenario` records.

This file intentionally defines only the subset of the official Waymo
`scenario.proto` that we need for lightweight shard validation:

- `Scenario.scenario_id`
- `Scenario.tracks`
- `Track.id`
- `Track.object_type`
- `Track.states`
- `ObjectState` position / box / velocity / valid fields

The field numbers match the official Waymo schema so this module can parse
real Motion Dataset TFRecord shards without importing the full Waymo package.
"""

from google.protobuf import descriptor_pb2 as _descriptor_pb2
from google.protobuf import descriptor_pool as _descriptor_pool
from google.protobuf import symbol_database as _symbol_database
from google.protobuf.internal import builder as _builder

_sym_db = _symbol_database.Default()


def _build_file_descriptor():
    file_proto = _descriptor_pb2.FileDescriptorProto()
    file_proto.name = "waymo_minimal.proto"
    file_proto.package = "waymo.open_dataset"
    file_proto.syntax = "proto2"

    object_state = file_proto.message_type.add()
    object_state.name = "ObjectState"
    for name, number, field_type in [
        ("center_x", 2, _descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE),
        ("center_y", 3, _descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE),
        ("center_z", 4, _descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE),
        ("length", 5, _descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT),
        ("width", 6, _descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT),
        ("height", 7, _descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT),
        ("heading", 8, _descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT),
        ("velocity_x", 9, _descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT),
        ("velocity_y", 10, _descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT),
        ("valid", 11, _descriptor_pb2.FieldDescriptorProto.TYPE_BOOL),
    ]:
        field = object_state.field.add()
        field.name = name
        field.number = number
        field.label = _descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL
        field.type = field_type

    track = file_proto.message_type.add()
    track.name = "Track"

    object_type_enum = track.enum_type.add()
    object_type_enum.name = "ObjectType"
    for name, number in [
        ("TYPE_UNSET", 0),
        ("TYPE_VEHICLE", 1),
        ("TYPE_PEDESTRIAN", 2),
        ("TYPE_CYCLIST", 3),
        ("TYPE_OTHER", 4),
    ]:
        enum_value = object_type_enum.value.add()
        enum_value.name = name
        enum_value.number = number

    track_id = track.field.add()
    track_id.name = "id"
    track_id.number = 1
    track_id.label = _descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL
    track_id.type = _descriptor_pb2.FieldDescriptorProto.TYPE_INT32

    track_object_type = track.field.add()
    track_object_type.name = "object_type"
    track_object_type.number = 2
    track_object_type.label = _descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL
    track_object_type.type = _descriptor_pb2.FieldDescriptorProto.TYPE_ENUM
    track_object_type.type_name = ".waymo.open_dataset.Track.ObjectType"

    track_states = track.field.add()
    track_states.name = "states"
    track_states.number = 3
    track_states.label = _descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED
    track_states.type = _descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE
    track_states.type_name = ".waymo.open_dataset.ObjectState"

    scenario = file_proto.message_type.add()
    scenario.name = "Scenario"

    scenario_id = scenario.field.add()
    scenario_id.name = "scenario_id"
    scenario_id.number = 5
    scenario_id.label = _descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL
    scenario_id.type = _descriptor_pb2.FieldDescriptorProto.TYPE_STRING

    scenario_tracks = scenario.field.add()
    scenario_tracks.name = "tracks"
    scenario_tracks.number = 2
    scenario_tracks.label = _descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED
    scenario_tracks.type = _descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE
    scenario_tracks.type_name = ".waymo.open_dataset.Track"

    return file_proto.SerializeToString()


DESCRIPTOR = _descriptor_pool.Default().AddSerializedFile(_build_file_descriptor())

_globals = globals()
_builder.BuildMessageAndEnumDescriptors(DESCRIPTOR, _globals)
_builder.BuildTopDescriptorsAndMessages(DESCRIPTOR, "waymo_minimal_pb2", _globals)

if DESCRIPTOR is not None:
    _sym_db.RegisterFileDescriptor(DESCRIPTOR)

