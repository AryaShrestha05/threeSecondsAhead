"""Tests for the Waymo file reader."""

import pytest

from three_seconds_ahead.data.waymo_files import read_tfrecord, write_tfrecord


def test_tfrecord_round_trip(tmp_path):
    # Write some records to a file, read them back, and check nothing changed.
    # tmp_path is a throwaway folder pytest creates for each test.
    records = [b"", b"hello", bytes(range(256)) * 10]  # empty, short, and long binary records
    write_tfrecord(tmp_path / "x.tfrecord", records)
    assert list(read_tfrecord(tmp_path / "x.tfrecord")) == records


def test_tfrecord_rejects_non_tfrecord(tmp_path):
    # A file that isn't a TFRecord must give a clear error, not garbage records.
    (tmp_path / "bad").write_bytes(b"definitely not a tfrecord")
    with pytest.raises(ValueError):
        list(read_tfrecord(tmp_path / "bad"))
