from __future__ import annotations

import math
import struct
from typing import List, Tuple

try:
    import numpy as np

    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False

from .models import BlockClassification, CodecProfile

# ProRes frame header magic: 4 bytes size + b'icpf'
PRORES_MAGIC = b"icpf"

# ISO BMFF top-level box names
CONTAINER_BOXES = {b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot", b"uuid"}

# RAW signatures
RAW_SIGNATURES = [
    (b"MLVI", "Magic Lantern Video (MLV)"),
    (b"VIDF", "MLV Video Frame"),
    (b"RED1", "RED R3D v1"),
    (b"RED2", "RED R3D v2"),
    (b"ARRI", "ARRI RAW"),
    (b"II*\x00", "CinemaDNG / TIFF Little-Endian"),
    (b"MM\x00*", "CinemaDNG / TIFF Big-Endian"),
    (b"braw", "Blackmagic RAW"),
]


def shannon_entropy(data: bytes) -> float:
    """Calculate Shannon entropy in bits per byte (0.0 .. 8.0)."""
    length = len(data)
    if length == 0:
        return 0.0

    if _HAS_NUMPY:
        arr = np.frombuffer(data, dtype=np.uint8)
        counts = np.bincount(arr, minlength=256)
        probs = counts[counts > 0] / float(length)
        return float(-np.sum(probs * np.log2(probs)))

    counts = [0] * 256
    for b in data:
        counts[b] += 1
    entropy = 0.0
    inv_len = 1.0 / length
    for c in counts:
        if c:
            p = c * inv_len
            entropy -= p * math.log2(p)
    return entropy


def is_empty_or_uniform(data: bytes, entropy: float) -> bool:
    """Detect zero-filled, 0xFF-filled, or near-constant padding blocks."""
    if not data:
        return True
    if entropy < 0.05:
        return True
    # Quick check for mostly zero/0xFF
    first = data[0]
    if first in (0x00, 0xFF) and data.count(first) > int(len(data) * 0.99):
        return True
    return False


def detect_block_signatures(data: bytes, profile: CodecProfile) -> List[str]:
    """Scan a block for known video/container/RAW structural signatures."""
    found: List[str] = []

    # 1. Container atoms
    for box in (b"ftyp", b"moov", b"mdat", b"moof", b"traf"):
        idx = data.find(box)
        if idx >= 4:
            size = struct.unpack(">I", data[idx - 4 : idx])[0]
            if 8 <= size <= 2 * 1024 * 1024 * 1024:
                found.append(f"atom:{box.decode('ascii')}")

    # 2. ProRes frame magic ('icpf' preceded by plausible 4-byte frame size)
    if profile in (CodecProfile.AUTO, CodecProfile.PRORES):
        pos = 0
        prores_hits = 0
        while True:
            idx = data.find(PRORES_MAGIC, pos)
            if idx == -1:
                break
            if idx >= 4:
                frame_size = struct.unpack(">I", data[idx - 4 : idx])[0]
                if 256 <= frame_size <= 100 * 1024 * 1024:
                    prores_hits += 1
            pos = idx + 4
        if prores_hits > 0:
            found.append(f"prores_icpf x{prores_hits}")

    # 3. H.264 / HEVC Annex-B start codes or plausible length-prefixed NALUs
    if profile in (CodecProfile.AUTO, CodecProfile.HEVC, CodecProfile.H264):
        sc4 = data.count(b"\x00\x00\x00\x01")
        sc3 = data.count(b"\x00\x00\x01")
        if sc4 > 0 or sc3 >= 2:
            found.append(f"nal_startcode x{sc4 + sc3}")

    # 4. RAW signatures
    if profile in (CodecProfile.AUTO, CodecProfile.RAW):
        for sig, label in RAW_SIGNATURES:
            if sig in data:
                found.append(f"raw:{sig.decode('latin1', errors='replace')}")

    return found


def classify_block(
    data: bytes,
    entropy_threshold: float,
    profile: CodecProfile,
) -> Tuple[float, BlockClassification, List[str]]:
    """
    Classify a block into intact (signature or low-entropy), BitLocker encrypted,
    or empty padding.
    """
    ent = shannon_entropy(data)
    sigs = detect_block_signatures(data, profile)

    if is_empty_or_uniform(data, ent):
        return ent, BlockClassification.EMPTY_PADDING, sigs

    # Strong structural signatures override borderline high entropy
    # (compressed video like HEVC/ProRes can occasionally reach 7.85-7.95,
    #  whereas AES-XTS BitLocker has no valid frame signatures and entropy >= 7.95)
    has_strong_sig = any(
        s.startswith(("prores_icpf", "raw:", "atom:")) for s in sigs
    )
    if has_strong_sig and ent < 7.985:
        return ent, BlockClassification.INTACT_SIGNATURE, sigs

    if ent >= entropy_threshold:
        return ent, BlockClassification.ENCRYPTED_BITLOCKER, sigs

    if sigs:
        return ent, BlockClassification.INTACT_SIGNATURE, sigs

    return ent, BlockClassification.INTACT_LOW_ENTROPY, sigs
