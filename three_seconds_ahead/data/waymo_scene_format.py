"""Subset of the Waymo Open Motion Dataset `Scenario` protobuf.

Built at runtime from field numbers in waymo_open_dataset/protos/scenario.proto,
so we don't need protoc, TensorFlow or the waymo-open-dataset package. Fields we
don't declare (map features, traffic lights, lidar) are skipped by the parser.
Enums are declared as int32, which is wire-compatible.
"""

from __future__ import annotations

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

_F = descriptor_pb2.FieldDescriptorProto

TYPE_UNSET, TYPE_VEHICLE, TYPE_PEDESTRIAN, TYPE_CYCLIST, TYPE_OTHER = range(5)

_MESSAGES = {
    "ObjectState": [
        ("center_x", 2, _F.TYPE_DOUBLE, _F.LABEL_OPTIONAL, None),
        ("center_y", 3, _F.TYPE_DOUBLE, _F.LABEL_OPTIONAL, None),
        ("center_z", 4, _F.TYPE_DOUBLE, _F.LABEL_OPTIONAL, None),
        ("length", 5, _F.TYPE_FLOAT, _F.LABEL_OPTIONAL, None),
        ("width", 6, _F.TYPE_FLOAT, _F.LABEL_OPTIONAL, None),
        ("height", 7, _F.TYPE_FLOAT, _F.LABEL_OPTIONAL, None),
        ("heading", 8, _F.TYPE_FLOAT, _F.LABEL_OPTIONAL, None),
        ("velocity_x", 9, _F.TYPE_FLOAT, _F.LABEL_OPTIONAL, None),
        ("velocity_y", 10, _F.TYPE_FLOAT, _F.LABEL_OPTIONAL, None),
        ("valid", 11, _F.TYPE_BOOL, _F.LABEL_OPTIONAL, None),
    ],
    "Track": [
        ("id", 1, _F.TYPE_INT32, _F.LABEL_OPTIONAL, None),
        ("object_type", 2, _F.TYPE_INT32, _F.LABEL_OPTIONAL, None),
        ("states", 3, _F.TYPE_MESSAGE, _F.LABEL_REPEATED, ".womd.ObjectState"),
    ],
    "RequiredPrediction": [
        ("track_index", 1, _F.TYPE_INT32, _F.LABEL_OPTIONAL, None),
        ("difficulty", 2, _F.TYPE_INT32, _F.LABEL_OPTIONAL, None),
    ],
    "Scenario": [
        ("timestamps_seconds", 1, _F.TYPE_DOUBLE, _F.LABEL_REPEATED, None),
        ("tracks", 2, _F.TYPE_MESSAGE, _F.LABEL_REPEATED, ".womd.Track"),
        ("objects_of_interest", 4, _F.TYPE_INT32, _F.LABEL_REPEATED, None),
        ("scenario_id", 5, _F.TYPE_STRING, _F.LABEL_OPTIONAL, None),
        ("sdc_track_index", 6, _F.TYPE_INT32, _F.LABEL_OPTIONAL, None),
        ("current_time_index", 10, _F.TYPE_INT32, _F.LABEL_OPTIONAL, None),
        ("tracks_to_predict", 11, _F.TYPE_MESSAGE, _F.LABEL_REPEATED, ".womd.RequiredPrediction"),
    ],
}


def _build():
    fdp = descriptor_pb2.FileDescriptorProto(name="womd_scenario_subset.proto", package="womd", syntax="proto2")
    for msg_name, fields in _MESSAGES.items():
        msg = fdp.message_type.add(name=msg_name)
        for name, number, ftype, label, type_name in fields:
            field = msg.field.add(name=name, number=number, type=ftype, label=label)
            if type_name:
                field.type_name = type_name
    pool = descriptor_pool.DescriptorPool()
    pool.Add(fdp)
    return {name: message_factory.GetMessageClass(pool.FindMessageTypeByName(f"womd.{name}")) for name in _MESSAGES}


_CLASSES = _build()
ObjectState = _CLASSES["ObjectState"]
Track = _CLASSES["Track"]
RequiredPrediction = _CLASSES["RequiredPrediction"]
Scenario = _CLASSES["Scenario"]


def parse_scenario(data: bytes):
    return Scenario.FromString(data)
