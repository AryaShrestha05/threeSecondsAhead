"""Step 1 of the data path: read Waymo's files, one scene at a time.

WHERE THIS FITS
    waymo_files.py  ->  waymo_scenes.py  ->  examples.py  ->  batches.py
    (you are here)

WHAT A WAYMO FILE LOOKS LIKE
    Waymo files use a format called TFRecord: many "records" glued end to end.
    Each record is one recorded driving scene, stored as raw bytes. Each record has:

        length  8 bytes   how many bytes the scene is (e.g. 647,785)
        seal    4 bytes   a checksum of the length, to spot damaged files
        scene   N bytes   the scene itself
        seal    4 bytes   a checksum of the scene

    To read the file: read the length, read that many bytes, repeat.

WHY NOT TENSORFLOW
    TensorFlow can read these files, but it is a ~500 MB library that clashes with
    PyTorch. This file does the same job in ~80 lines.

WHAT YOU CAN SKIP
    The checksum ("CRC") functions below. They only detect damaged files.
    The part worth reading is read_tfrecord().
"""

from __future__ import annotations

import struct  # turns raw bytes into numbers, and numbers into raw bytes
from collections.abc import Iterable, Iterator
from pathlib import Path

# ---------------------------------------------------------------- checksums (safe to skip)

# A lookup table that makes the checksum fast. Built once, when this file is imported.
_CRC32C_POLY = 0x82F63B78
_CRC_TABLE = []
for _i in range(256):
    _c = _i
    for _ in range(8):
        if _c & 1:
            _c = (_c >> 1) ^ _CRC32C_POLY
        else:
            _c = _c >> 1
    _CRC_TABLE.append(_c)


def crc32c(data: bytes) -> int:
    """A fingerprint of some bytes: if any byte changes, the fingerprint changes."""
    crc = 0xFFFFFFFF
    for byte in data:
        crc = _CRC_TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def masked_crc32c(data: bytes) -> int:
    """The fingerprint exactly as TFRecord files store it (scrambled a little)."""
    crc = crc32c(data)
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


# ---------------------------------------------------------------- reading and writing


def read_tfrecord(path: str | Path, verify_length_crc: bool = True) -> Iterator[bytes]:
    """Hand out each record (one Waymo scene) as raw bytes, one at a time.

    This is a "generator": `yield` hands out one record and pauses until the next one
    is asked for, so a 263 MB file never has to sit in memory all at once.
    Use it in a for loop:  for scene_bytes in read_tfrecord(path): ...

    Only the seal on the length is checked. Checking the seal on every scene is slow
    in plain Python, and a damaged scene still fails later, when waymo_scenes.py unpacks it.
    """
    with open(path, "rb") as file:  # "rb" = read raw bytes, not text
        while True:
            # The length: 8 bytes.
            length_bytes = file.read(8)
            if not length_bytes:
                return  # nothing left: end of file
            if len(length_bytes) != 8:
                raise ValueError(f"{path}: file ends in the middle of a record")

            # "<Q" means: an 8-byte whole number, smallest byte first.
            # So the bytes 69 e2 09 00 00 00 00 00 become the number 647,785.
            (length,) = struct.unpack("<Q", length_bytes)

            # The seal on the length: 4 bytes ("<I" = a 4-byte whole number).
            (length_seal,) = struct.unpack("<I", file.read(4))
            if verify_length_crc and length_seal != masked_crc32c(length_bytes):
                raise ValueError(f"{path}: not a TFRecord file, or it is damaged")

            # The scene itself.
            scene_bytes = file.read(length)
            if len(scene_bytes) != length:
                raise ValueError(f"{path}: file ends in the middle of a record")

            file.read(4)  # the seal on the scene (not checked, see above)
            yield scene_bytes


def write_tfrecord(path: str | Path, records: Iterable[bytes]) -> None:
    """Write records in the same format. Only the tests use this, to make tiny fake files."""
    with open(path, "wb") as file:  # "wb" = write raw bytes
        for scene_bytes in records:
            length_bytes = struct.pack("<Q", len(scene_bytes))  # number -> 8 bytes
            file.write(length_bytes)
            file.write(struct.pack("<I", masked_crc32c(length_bytes)))
            file.write(scene_bytes)
            file.write(struct.pack("<I", masked_crc32c(scene_bytes)))
