"""Step 2 of the data path: unpack one scene's raw bytes into readable fields.

WHERE THIS FITS
    waymo_files.py  ->  waymo_scenes.py  ->  examples.py  ->  batches.py
                        (you are here)

WHAT THIS DOES
    Each scene from waymo_files.py is raw bytes in a format called "protobuf":
    a compact binary format where each field is stored as (field number, value).
    To decode it, the protobuf library needs a list of fields: their names,
    numbers and types. That list is SCENE_FIELDS below, copied from Waymo's
    published description of a scene.

    After parsing, you can read a scene like normal Python:
        scene = parse_scenario(scene_bytes)
        scene.scenario_id                    -> "b85e1bd6cc8e74c0"
        scene.tracks[0].states[10].center_x  -> road user 0's x position at moment 10

    We only list the fields we use. Anything else in the file (road maps,
    traffic lights, laser scans) is skipped automatically.

WHAT YOU CAN SKIP
    build_scene_reader(). It feeds SCENE_FIELDS to the protobuf library. You'll
    only ever call parse_scenario().
"""

from __future__ import annotations

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

# Waymo's codes for kinds of road user (object_type).
TYPE_UNSET, TYPE_VEHICLE, TYPE_PEDESTRIAN, TYPE_CYCLIST, TYPE_OTHER = range(5)  # 0, 1, 2, 3, 4

FIELD = descriptor_pb2.FieldDescriptorProto  # short name for the protobuf field settings
ONE, LIST = FIELD.LABEL_OPTIONAL, FIELD.LABEL_REPEATED  # a single value, or a list of values

# Each scene is made of these parts. One row per field:
#     (name, field number in Waymo's format, type, one value or a list, which part it holds)
SCENE_FIELDS = {
    # One road user at one moment.
    "ObjectState": [
        ("center_x", 2, FIELD.TYPE_DOUBLE, ONE, None),  # position on Waymo's map, metres
        ("center_y", 3, FIELD.TYPE_DOUBLE, ONE, None),
        ("center_z", 4, FIELD.TYPE_DOUBLE, ONE, None),
        ("length", 5, FIELD.TYPE_FLOAT, ONE, None),  # size of the road user, metres
        ("width", 6, FIELD.TYPE_FLOAT, ONE, None),
        ("height", 7, FIELD.TYPE_FLOAT, ONE, None),
        ("heading", 8, FIELD.TYPE_FLOAT, ONE, None),  # which way it faces, radians
        ("velocity_x", 9, FIELD.TYPE_FLOAT, ONE, None),  # speed, m/s
        ("velocity_y", 10, FIELD.TYPE_FLOAT, ONE, None),
        ("valid", 11, FIELD.TYPE_BOOL, ONE, None),  # False = not seen at this moment
    ],
    # One road user over the whole scene: 91 moments.
    "Track": [
        ("id", 1, FIELD.TYPE_INT32, ONE, None),
        ("object_type", 2, FIELD.TYPE_INT32, ONE, None),  # TYPE_VEHICLE etc.
        ("states", 3, FIELD.TYPE_MESSAGE, LIST, ".womd.ObjectState"),  # one per moment
    ],
    # A road user Waymo marks as worth predicting.
    "RequiredPrediction": [
        ("track_index", 1, FIELD.TYPE_INT32, ONE, None),  # which track
        ("difficulty", 2, FIELD.TYPE_INT32, ONE, None),
    ],
    # The whole scene.
    "Scenario": [
        ("timestamps_seconds", 1, FIELD.TYPE_DOUBLE, LIST, None),  # 0.0, 0.1, ... 9.0
        ("tracks", 2, FIELD.TYPE_MESSAGE, LIST, ".womd.Track"),  # every road user
        ("objects_of_interest", 4, FIELD.TYPE_INT32, LIST, None),
        ("scenario_id", 5, FIELD.TYPE_STRING, ONE, None),
        ("sdc_track_index", 6, FIELD.TYPE_INT32, ONE, None),  # which track is Waymo's own car
        ("current_time_index", 10, FIELD.TYPE_INT32, ONE, None),  # which moment is "now" (10)
        ("tracks_to_predict", 11, FIELD.TYPE_MESSAGE, LIST, ".womd.RequiredPrediction"),
    ],
}


def build_scene_reader():
    """Turn SCENE_FIELDS into a Python class that can decode scene bytes. (Safe to skip.)"""
    # Describe every part and field in the form the protobuf library expects.
    description = descriptor_pb2.FileDescriptorProto(name="waymo_scene.proto", package="womd", syntax="proto2")
    for part_name, fields in SCENE_FIELDS.items():
        part = description.message_type.add(name=part_name)
        for name, number, value_type, one_or_list, holds in fields:
            field = part.field.add(name=name, number=number, type=value_type, label=one_or_list)
            if holds:
                field.type_name = holds

    # Register the description, then ask the library to build a class for the whole scene.
    registry = descriptor_pool.DescriptorPool()
    registry.Add(description)
    scenario_description = registry.FindMessageTypeByName("womd.Scenario")
    return message_factory.GetMessageClass(scenario_description)


Scenario = build_scene_reader()  # built once, when this file is imported


def parse_scenario(scene_bytes: bytes):
    """Raw bytes of one scene  ->  a Scenario you can read with dots: scene.tracks, scene.scenario_id, ..."""
    return Scenario.FromString(scene_bytes)
