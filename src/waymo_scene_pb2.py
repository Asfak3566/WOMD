# -*- coding: utf-8 -*-
"""Protobuf definitions for Waymo Motion Dataset Scenario records.

Covers the subset used by process_scenario_shards.py:
  ObjectState, Track, Scenario, MapFeature (LaneCenter, RoadLine, RoadEdge,
  StopSign, Crosswalk), TrafficSignalLaneState, DynamicMapState.

Field numbers match the official Waymo scenario.proto so this module
can parse real Motion Dataset TFRecord shards without the full Waymo SDK.
Built with the descriptor_pb2 / AddSerializedFile API (protobuf >= 3.12).
"""

from google.protobuf import descriptor_pb2 as _descriptor_pb2
from google.protobuf import descriptor_pool as _descriptor_pool
from google.protobuf import symbol_database as _symbol_database
from google.protobuf.internal import builder as _builder

_sym_db = _symbol_database.Default()

# Shorthand aliases
_D = _descriptor_pb2.FieldDescriptorProto
_OPT = _D.LABEL_OPTIONAL
_REP = _D.LABEL_REPEATED
_DOUBLE = _D.TYPE_DOUBLE
_FLOAT  = _D.TYPE_FLOAT
_INT32  = _D.TYPE_INT32
_INT64  = _D.TYPE_INT64
_BOOL   = _D.TYPE_BOOL
_STRING = _D.TYPE_STRING
_MSG    = _D.TYPE_MESSAGE
_ENUM   = _D.TYPE_ENUM
_PKG    = "waymo.open_dataset"


def _f(msg, name, number, label, ftype, type_name=None, oneof_index=None, packed=False):
    """Add one field to a DescriptorProto."""
    field = msg.field.add()
    field.name   = name
    field.number = number
    field.label  = label
    field.type   = ftype
    if type_name is not None:
        field.type_name = type_name
    if oneof_index is not None:
        field.oneof_index = oneof_index
    if packed:
        field.options.packed = True
    return field


def _enum(msg, name, pairs):
    """Add an EnumDescriptorProto with (name, number) pairs to msg."""
    e = msg.enum_type.add()
    e.name = name
    for ename, enum_num in pairs:
        v = e.value.add()
        v.name   = ename
        v.number = enum_num
    return e


def _build_file_descriptor():
    fp = _descriptor_pb2.FileDescriptorProto()
    fp.name    = "waymo_scene.proto"
    fp.package = _PKG
    fp.syntax  = "proto2"

    # ------------------------------------------------------------------ #
    # MapPoint                                                             #
    # ------------------------------------------------------------------ #
    mp = fp.message_type.add()
    mp.name = "MapPoint"
    _f(mp, "x", 1, _OPT, _DOUBLE)
    _f(mp, "y", 2, _OPT, _DOUBLE)
    _f(mp, "z", 3, _OPT, _DOUBLE)

    # ------------------------------------------------------------------ #
    # Crosswalk                                                            #
    # ------------------------------------------------------------------ #
    cw = fp.message_type.add()
    cw.name = "Crosswalk"
    _f(cw, "polygon", 1, _REP, _MSG, f".{_PKG}.MapPoint")

    # ------------------------------------------------------------------ #
    # StopSign                                                             #
    # ------------------------------------------------------------------ #
    ss = fp.message_type.add()
    ss.name = "StopSign"
    _f(ss, "lane",     1, _REP, _INT64)
    _f(ss, "position", 2, _OPT, _MSG, f".{_PKG}.MapPoint")

    # ------------------------------------------------------------------ #
    # RoadLine  (field 4 in MapFeature oneof — verified from binary)     #
    # Internal: type=field1 (varint), polyline=field2 (len-delim)        #
    # ------------------------------------------------------------------ #
    rl = fp.message_type.add()
    rl.name = "RoadLine"
    _enum(rl, "RoadLineType", [
        ("TYPE_UNKNOWN",               0),
        ("TYPE_BROKEN_SINGLE_WHITE",   1),
        ("TYPE_SOLID_SINGLE_WHITE",    2),
        ("TYPE_SOLID_DOUBLE_WHITE",    3),
        ("TYPE_BROKEN_SINGLE_YELLOW",  4),
        ("TYPE_BROKEN_DOUBLE_YELLOW",  5),
        ("TYPE_SOLID_SINGLE_YELLOW",   6),
        ("TYPE_SOLID_DOUBLE_YELLOW",   7),
        ("TYPE_PASSING_DOUBLE_YELLOW", 8),
    ])
    _f(rl, "type",     1, _OPT, _ENUM, f".{_PKG}.RoadLine.RoadLineType")
    _f(rl, "polyline", 2, _REP, _MSG,  f".{_PKG}.MapPoint")

    # ------------------------------------------------------------------ #
    # RoadEdge  (field 5 in MapFeature oneof — verified from binary)     #
    # Internal: type=field1 (varint), polyline=field2 (len-delim)        #
    # ------------------------------------------------------------------ #
    re = fp.message_type.add()
    re.name = "RoadEdge"
    _enum(re, "RoadEdgeType", [
        ("TYPE_UNKNOWN",            0),
        ("TYPE_ROAD_EDGE_BOUNDARY", 1),
        ("TYPE_ROAD_EDGE_MEDIAN",   2),
    ])
    _f(re, "type",     1, _OPT, _ENUM, f".{_PKG}.RoadEdge.RoadEdgeType")
    _f(re, "polyline", 2, _REP, _MSG,  f".{_PKG}.MapPoint")

    # ------------------------------------------------------------------ #
    # LaneCenter  (field 3 in MapFeature oneof)                           #
    # ------------------------------------------------------------------ #
    lc = fp.message_type.add()
    lc.name = "LaneCenter"
    _enum(lc, "LaneType", [
        ("TYPE_UNDEFINED",     0),
        ("TYPE_FREEWAY",       1),
        ("TYPE_SURFACE_STREET",2),
        ("TYPE_BIKE_LANE",     3),
    ])
    _f(lc, "speed_limit_mph", 1, _OPT, _FLOAT)
    _f(lc, "type",            2, _OPT, _ENUM, f".{_PKG}.LaneCenter.LaneType")
    _f(lc, "polyline",        8, _REP, _MSG,  f".{_PKG}.MapPoint")
    _f(lc, "entry_lanes",     9, _REP, _INT64, packed=True)

    # ------------------------------------------------------------------ #
    # MapFeature  (oneof feature_data)                                    #
    # ------------------------------------------------------------------ #
    mf = fp.message_type.add()
    mf.name = "MapFeature"
    _f(mf, "id", 1, _OPT, _INT64)
    od = mf.oneof_decl.add()
    od.name = "feature_data"
    for fname, fnum, ftype_name in [
        ("lane",      3, f".{_PKG}.LaneCenter"),
        ("road_line", 4, f".{_PKG}.RoadLine"),   # field 4, verified from binary
        ("road_edge", 5, f".{_PKG}.RoadEdge"),
        ("stop_sign", 7, f".{_PKG}.StopSign"),
        ("crosswalk", 8, f".{_PKG}.Crosswalk"),
    ]:
        _f(mf, fname, fnum, _OPT, _MSG, ftype_name, oneof_index=0)

    # ------------------------------------------------------------------ #
    # TrafficSignalLaneState                                               #
    # ------------------------------------------------------------------ #
    tls = fp.message_type.add()
    tls.name = "TrafficSignalLaneState"
    _enum(tls, "State", [
        ("LANE_STATE_UNKNOWN",          0),
        ("LANE_STATE_ARROW_STOP",       1),
        ("LANE_STATE_ARROW_CAUTION",    2),
        ("LANE_STATE_ARROW_GO",         3),
        ("LANE_STATE_STOP",             4),
        ("LANE_STATE_CAUTION",          5),
        ("LANE_STATE_GO",               6),
        ("LANE_STATE_FLASHING_STOP",    7),
        ("LANE_STATE_FLASHING_CAUTION", 8),
    ])
    _f(tls, "lane",  1, _OPT, _INT64)
    _f(tls, "state", 2, _OPT, _ENUM, f".{_PKG}.TrafficSignalLaneState.State")

    # ------------------------------------------------------------------ #
    # DynamicMapState                                                      #
    # ------------------------------------------------------------------ #
    dms = fp.message_type.add()
    dms.name = "DynamicMapState"
    _f(dms, "lane_states", 1, _REP, _MSG, f".{_PKG}.TrafficSignalLaneState")

    # ------------------------------------------------------------------ #
    # ObjectState                                                          #
    # ------------------------------------------------------------------ #
    os_ = fp.message_type.add()
    os_.name = "ObjectState"
    for name, num, ftype in [
        ("center_x",   2, _DOUBLE),
        ("center_y",   3, _DOUBLE),
        ("center_z",   4, _DOUBLE),
        ("length",     5, _FLOAT),
        ("width",      6, _FLOAT),
        ("height",     7, _FLOAT),
        ("heading",    8, _FLOAT),
        ("velocity_x", 9, _FLOAT),
        ("velocity_y", 10, _FLOAT),
        ("valid",      11, _BOOL),
    ]:
        _f(os_, name, num, _OPT, ftype)

    # ------------------------------------------------------------------ #
    # Track                                                                #
    # ------------------------------------------------------------------ #
    tr = fp.message_type.add()
    tr.name = "Track"
    _enum(tr, "ObjectType", [
        ("TYPE_UNSET",      0),
        ("TYPE_VEHICLE",    1),
        ("TYPE_PEDESTRIAN", 2),
        ("TYPE_CYCLIST",    3),
        ("TYPE_OTHER",      4),
    ])
    _f(tr, "id",          1, _OPT, _INT32)
    _f(tr, "object_type", 2, _OPT, _ENUM, f".{_PKG}.Track.ObjectType")
    _f(tr, "states",      3, _REP, _MSG,  f".{_PKG}.ObjectState")

    # ------------------------------------------------------------------ #
    # Scenario                                                             #
    # ------------------------------------------------------------------ #
    sc = fp.message_type.add()
    sc.name = "Scenario"
    _f(sc, "timestamps_seconds", 1, _REP, _DOUBLE)
    _f(sc, "tracks",             2, _REP, _MSG,  f".{_PKG}.Track")
    _f(sc, "scenario_id",        5, _OPT, _STRING)
    _f(sc, "sdc_track_index",    6, _OPT, _INT32)
    _f(sc, "dynamic_map_states", 7, _REP, _MSG,  f".{_PKG}.DynamicMapState")
    _f(sc, "map_features",       8, _REP, _MSG,  f".{_PKG}.MapFeature")

    return fp.SerializeToString()


DESCRIPTOR = _descriptor_pool.Default().AddSerializedFile(_build_file_descriptor())

_globals = globals()
_builder.BuildMessageAndEnumDescriptors(DESCRIPTOR, _globals)
_builder.BuildTopDescriptorsAndMessages(DESCRIPTOR, "waymo_scene_pb2", _globals)

if DESCRIPTOR is not None:
    _sym_db.RegisterFileDescriptor(DESCRIPTOR)
