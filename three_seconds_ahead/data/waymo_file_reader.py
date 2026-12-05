"""Minimal TFRecord reader/writer (no TensorFlow dependency).

Record layout:
    uint64 length (little endian)
    uint32 masked_crc32c(length bytes)
    bytes  data[length]
    uint32 masked_crc32c(data)
"""

from __future__ import annotations

import struct
from collections.abc import Iterable, Iterator
from pathlib import Path

_CRC32C_POLY = 0x82F63B78
_CRC_TABLE = []
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = (_c >> 1) ^ _CRC32C_POLY if _c & 1 else _c >> 1
    _CRC_TABLE.append(_c)


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for b in data:
        crc = _CRC_TABLE[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def masked_crc32c(data: bytes) -> int:
    crc = crc32c(data)
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def read_tfrecord(path: str | Path, verify_length_crc: bool = True) -> Iterator[bytes]:
    """Yield raw record payloads.

    Only the (cheap, 8-byte) length CRC is checked; the payload CRC is skipped
    because pure-Python CRC over hundreds of MB is slow. Corrupt payloads will
    still fail later when the protobuf is parsed.
    """
    with open(path, "rb") as f:
        while True:
            header = f.read(8)
            if not header:
                return
            if len(header) != 8:
                raise ValueError(f"{path}: truncated record header")
            (length,) = struct.unpack("<Q", header)
            (length_crc,) = struct.unpack("<I", f.read(4))
            if verify_length_crc and length_crc != masked_crc32c(header):
                raise ValueError(f"{path}: length CRC mismatch (not a TFRecord, or corrupt)")
            data = f.read(length)
            if len(data) != length:
                raise ValueError(f"{path}: truncated record payload")
            f.read(4)  # payload crc
            yield data


def write_tfrecord(path: str | Path, records: Iterable[bytes]) -> None:
    with open(path, "wb") as f:
        for data in records:
            header = struct.pack("<Q", len(data))
            f.write(header)
            f.write(struct.pack("<I", masked_crc32c(header)))
            f.write(data)
            f.write(struct.pack("<I", masked_crc32c(data)))
