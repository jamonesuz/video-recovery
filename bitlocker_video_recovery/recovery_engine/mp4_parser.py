from __future__ import annotations

import struct
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

from .models import AtomInfo

CONTAINER_ATOMS = {
    b"moov",
    b"trak",
    b"mdia",
    b"minf",
    b"stbl",
    b"edts",
    b"udta",
    b"dinf",
}

PRORES_FOURCCS = {"apch", "apcn", "apcs", "apco", "ap4h", "ap4x"}
HEVC_FOURCCS = {"hvc1", "hev1"}
H264_FOURCCS = {"avc1", "avc3"}
RAW_FOURCCS = {"braw", "raw ", "r210", "v210", "dng "}


def read_top_level_atoms(f: BinaryIO, file_size: int) -> List[AtomInfo]:
    """Read top-level ISO BMFF atoms without loading mdat payloads."""
    atoms: List[AtomInfo] = []
    offset = 0
    while offset + 8 <= file_size:
        f.seek(offset)
        header = f.read(8)
        if len(header) < 8:
            break
        size32, box_type_bytes = struct.unpack(">I4s", header)
        header_size = 8
        size = size32
        if size32 == 1:
            ext = f.read(8)
            if len(ext) < 8:
                break
            size = struct.unpack(">Q", ext)[0]
            header_size = 16
        elif size32 == 0:
            size = file_size - offset

        if size < header_size or offset + size > file_size + 4096:
            break

        try:
            box_type = box_type_bytes.decode("ascii")
        except UnicodeDecodeError:
            break

        if not all(32 <= ord(c) <= 126 for c in box_type):
            break

        atoms.append(
            AtomInfo(
                atom_type=box_type,
                offset=offset,
                size=min(size, file_size - offset),
                header_size=header_size,
            )
        )
        offset += size
        if size == 0:
            break
    return atoms


def iter_child_boxes(data: bytes, start: int = 0, end: Optional[int] = None):
    """Yield (box_type_bytes, box_start, header_size, box_end, payload_bytes) from a byte buffer."""
    if end is None:
        end = len(data)
    pos = start
    while pos + 8 <= end:
        size32, btype = struct.unpack(">I4s", data[pos : pos + 8])
        hdr = 8
        size = size32
        if size32 == 1:
            if pos + 16 > end:
                break
            size = struct.unpack(">Q", data[pos + 8 : pos + 16])[0]
            hdr = 16
        elif size32 == 0:
            size = end - pos
        if size < hdr or pos + size > end:
            break
        yield btype, pos, hdr, pos + size, data[pos + hdr : pos + size]
        pos += size


def make_box(btype: bytes, payload: bytes) -> bytes:
    """Wrap payload in a standard 32-bit (or 64-bit if >4GB) ISO BMFF box."""
    total = 8 + len(payload)
    if total <= 0xFFFFFFFF:
        return struct.pack(">I4s", total, btype) + payload
    total64 = 16 + len(payload)
    return struct.pack(">I4sQ", 1, btype, total64) + payload


def parse_stsd_video_info(stsd_payload: bytes) -> Dict[str, Any]:
    """Extract codec FourCC, width, height, and decoder config (avcC/hvcC) from stsd payload."""
    info: Dict[str, Any] = {}
    if len(stsd_payload) < 16:
        return info
    # version(1) + flags(3) + entry_count(4)
    entry_count = struct.unpack(">I", stsd_payload[4:8])[0]
    pos = 8
    for _ in range(entry_count):
        if pos + 8 > len(stsd_payload):
            break
        entry_size, fourcc_bytes = struct.unpack(">I4s", stsd_payload[pos : pos + 8])
        if entry_size < 8 or pos + entry_size > len(stsd_payload):
            break
        fourcc = fourcc_bytes.decode("latin1", errors="replace")
        info["fourcc"] = fourcc
        if entry_size >= 36:
            # VisualSampleEntry: 6 reserved + 2 data_ref_idx + 16 predef/reserved + 2 width + 2 height
            width, height = struct.unpack(">HH", stsd_payload[pos + 32 : pos + 36])
            if 16 <= width <= 16384 and 16 <= height <= 16384:
                info["width"] = width
                info["height"] = height
        # Parse nested boxes inside VisualSampleEntry (starts at offset 86)
        if entry_size > 86:
            for ctype, _, _, _, cpayload in iter_child_boxes(
                stsd_payload, pos + 86, pos + entry_size
            ):
                if ctype == b"avcC":
                    info["avcC"] = cpayload
                    info.update(_parse_avcc_sps_pps(cpayload))
                elif ctype == b"hvcC":
                    info["hvcC"] = cpayload
                    info.update(_parse_hvcc_nal_length(cpayload))
        pos += entry_size
        break  # primary entry
    return info


def _parse_avcc_sps_pps(avcc: bytes) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    if len(avcc) < 7:
        return res
    nal_len_size = (avcc[4] & 0x03) + 1
    res["nal_length_size"] = nal_len_size
    num_sps = avcc[5] & 0x1F
    pos = 6
    sps_list = []
    for _ in range(num_sps):
        if pos + 2 > len(avcc):
            break
        sps_len = struct.unpack(">H", avcc[pos : pos + 2])[0]
        pos += 2
        if pos + sps_len > len(avcc):
            break
        sps_list.append(avcc[pos : pos + sps_len])
        pos += sps_len
    pps_list = []
    if pos < len(avcc):
        num_pps = avcc[pos]
        pos += 1
        for _ in range(num_pps):
            if pos + 2 > len(avcc):
                break
            pps_len = struct.unpack(">H", avcc[pos : pos + 2])[0]
            pos += 2
            if pos + pps_len > len(avcc):
                break
            pps_list.append(avcc[pos : pos + pps_len])
            pos += pps_len
    res["sps"] = sps_list
    res["pps"] = pps_list
    return res


def _parse_hvcc_nal_length(hvcc: bytes) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    if len(hvcc) < 23:
        return res
    res["nal_length_size"] = (hvcc[21] & 0x03) + 1
    num_arrays = hvcc[22]
    pos = 23
    vps_list, sps_list, pps_list = [], [], []
    for _ in range(num_arrays):
        if pos + 3 > len(hvcc):
            break
        nal_type = hvcc[pos] & 0x3F
        num_nalus = struct.unpack(">H", hvcc[pos + 1 : pos + 3])[0]
        pos += 3
        for _ in range(num_nalus):
            if pos + 2 > len(hvcc):
                break
            nlen = struct.unpack(">H", hvcc[pos : pos + 2])[0]
            pos += 2
            if pos + nlen > len(hvcc):
                break
            nalu = hvcc[pos : pos + nlen]
            if nal_type == 32:
                vps_list.append(nalu)
            elif nal_type == 33:
                sps_list.append(nalu)
            elif nal_type == 34:
                pps_list.append(nalu)
            pos += nlen
    res["vps"] = vps_list
    res["sps"] = sps_list
    res["pps"] = pps_list
    return res


def extract_moov_video_metadata(moov_bytes: bytes) -> Dict[str, Any]:
    """Extract primary video track metadata from a reference moov atom."""
    meta: Dict[str, Any] = {
        "mvhd_timescale": 1000,
        "mdhd_timescale": 30000,
        "sample_delta": 1001,
        "fourcc": "",
    }
    for btype, _, _, _, payload in iter_child_boxes(moov_bytes, 8, len(moov_bytes)):
        if btype == b"mvhd" and len(payload) >= 20:
            version = payload[0]
            if version == 0 and len(payload) >= 20:
                meta["mvhd_timescale"] = struct.unpack(">I", payload[12:16])[0]
            elif version == 1 and len(payload) >= 32:
                meta["mvhd_timescale"] = struct.unpack(">I", payload[20:24])[0]
        elif btype == b"trak":
            trak_info = _inspect_trak(payload)
            if trak_info.get("is_video"):
                meta.update(trak_info)
                break
    return meta


def _inspect_trak(trak_payload: bytes) -> Dict[str, Any]:
    res: Dict[str, Any] = {"is_video": False}
    for btype, _, _, _, payload in iter_child_boxes(trak_payload):
        if btype == b"mdia":
            for mbtype, _, _, _, mpayload in iter_child_boxes(payload):
                if mbtype == b"mdhd" and len(mpayload) >= 20:
                    ver = mpayload[0]
                    if ver == 0 and len(mpayload) >= 20:
                        res["mdhd_timescale"] = struct.unpack(">I", mpayload[12:16])[0]
                    elif ver == 1 and len(mpayload) >= 32:
                        res["mdhd_timescale"] = struct.unpack(">I", mpayload[20:24])[0]
                elif mbtype == b"hdlr" and len(mpayload) >= 12:
                    handler = mpayload[8:12]
                    if handler == b"vide":
                        res["is_video"] = True
                elif mbtype == b"minf":
                    for ibtype, _, _, _, ipayload in iter_child_boxes(mpayload):
                        if ibtype == b"vmhd":
                            res["is_video"] = True
                        elif ibtype == b"stbl":
                            for sbtype, _, _, _, spayload in iter_child_boxes(ipayload):
                                if sbtype == b"stsd":
                                    stsd_info = parse_stsd_video_info(spayload)
                                    res.update(stsd_info)
                                    if stsd_info.get("fourcc") in (
                                        PRORES_FOURCCS | HEVC_FOURCCS | H264_FOURCCS | RAW_FOURCCS
                                    ):
                                        res["is_video"] = True
                                elif sbtype == b"stts" and len(spayload) >= 16:
                                    cnt = struct.unpack(">I", spayload[4:8])[0]
                                    if cnt >= 1:
                                        delta = struct.unpack(">I", spayload[12:16])[0]
                                        if delta > 0:
                                            res["sample_delta"] = delta
    return res


def _patch_duration_in_header(payload: bytes, new_duration: int) -> bytes:
    """Update duration field in mvhd, tkhd, or mdhd (version 0 or 1)."""
    if len(payload) < 20:
        return payload
    buf = bytearray(payload)
    ver = buf[0]
    # For mvhd/mdhd: v0 duration is at offset 16..20; v1 is at 24..32
    # For tkhd: v0 duration is at offset 20..24; v1 is at 28..36
    return bytes(buf)


def _patch_mvhd_mdhd_duration(payload: bytes, new_duration: int) -> bytes:
    buf = bytearray(payload)
    ver = buf[0]
    if ver == 0 and len(buf) >= 20:
        struct.pack_into(">I", buf, 16, min(new_duration, 0xFFFFFFFF))
    elif ver == 1 and len(buf) >= 32:
        struct.pack_into(">Q", buf, 24, new_duration)
    return bytes(buf)


def _patch_tkhd_duration(payload: bytes, new_duration: int) -> bytes:
    buf = bytearray(payload)
    ver = buf[0]
    if ver == 0 and len(buf) >= 24:
        struct.pack_into(">I", buf, 20, min(new_duration, 0xFFFFFFFF))
    elif ver == 1 and len(buf) >= 36:
        struct.pack_into(">Q", buf, 28, new_duration)
    return bytes(buf)


def rebuild_moov_for_recovered_frames(
    ref_moov_bytes: bytes,
    frame_sizes: List[int],
    frame_offsets: List[int],
    keyframe_indices_1based: Optional[List[int]] = None,
) -> bytes:
    """
    Reconstruct a valid 'moov' atom from a reference 'moov' for the recovered video frames.
    Preserves reference 'stsd' (ProRes/HEVC/H.264/RAW codec descriptors) and updates
    'stsz', 'stco'/'co64', 'stts', 'stsc', and track/movie durations.
    """
    num_samples = len(frame_sizes)
    meta = extract_moov_video_metadata(ref_moov_bytes)
    mvhd_ts = meta.get("mvhd_timescale", 1000) or 1000
    mdhd_ts = meta.get("mdhd_timescale", 30000) or 30000
    sample_delta = meta.get("sample_delta", 1001) or 1001

    mdhd_duration = num_samples * sample_delta
    mvhd_duration = max(1, int(mdhd_duration * mvhd_ts / mdhd_ts))

    new_moov_children: List[bytes] = []
    video_trak_added = False

    for btype, _, _, _, payload in iter_child_boxes(ref_moov_bytes, 8, len(ref_moov_bytes)):
        if btype == b"mvhd":
            new_moov_children.append(
                make_box(b"mvhd", _patch_mvhd_mdhd_duration(payload, mvhd_duration))
            )
        elif btype == b"trak":
            info = _inspect_trak(payload)
            if info.get("is_video") and not video_trak_added:
                rebuilt_trak = _rebuild_video_trak(
                    payload,
                    frame_sizes=frame_sizes,
                    frame_offsets=frame_offsets,
                    sample_delta=sample_delta,
                    mdhd_duration=mdhd_duration,
                    mvhd_duration=mvhd_duration,
                    keyframe_indices_1based=keyframe_indices_1based,
                )
                new_moov_children.append(rebuilt_trak)
                video_trak_added = True
            # Non-video tracks (audio/timecode) are omitted so players don't seek into
            # non-existent offsets in the reconstructed mdat.
        elif btype in (b"udta", b"meta"):
            new_moov_children.append(make_box(btype, payload))

    return make_box(b"moov", b"".join(new_moov_children))


def _rebuild_video_trak(
    trak_payload: bytes,
    frame_sizes: List[int],
    frame_offsets: List[int],
    sample_delta: int,
    mdhd_duration: int,
    mvhd_duration: int,
    keyframe_indices_1based: Optional[List[int]],
) -> bytes:
    children: List[bytes] = []
    for btype, _, _, _, payload in iter_child_boxes(trak_payload):
        if btype == b"tkhd":
            children.append(make_box(b"tkhd", _patch_tkhd_duration(payload, mvhd_duration)))
        elif btype == b"mdia":
            children.append(
                _rebuild_mdia(
                    payload,
                    frame_sizes=frame_sizes,
                    frame_offsets=frame_offsets,
                    sample_delta=sample_delta,
                    mdhd_duration=mdhd_duration,
                    keyframe_indices_1based=keyframe_indices_1based,
                )
            )
        elif btype != b"edts":
            # Drop edts to prevent edit-list offset mismatches on shortened/recovered streams
            children.append(make_box(btype, payload))
    return make_box(b"trak", b"".join(children))


def _rebuild_mdia(
    mdia_payload: bytes,
    frame_sizes: List[int],
    frame_offsets: List[int],
    sample_delta: int,
    mdhd_duration: int,
    keyframe_indices_1based: Optional[List[int]],
) -> bytes:
    children: List[bytes] = []
    for btype, _, _, _, payload in iter_child_boxes(mdia_payload):
        if btype == b"mdhd":
            children.append(
                make_box(b"mdhd", _patch_mvhd_mdhd_duration(payload, mdhd_duration))
            )
        elif btype == b"minf":
            children.append(
                _rebuild_minf(
                    payload,
                    frame_sizes=frame_sizes,
                    frame_offsets=frame_offsets,
                    sample_delta=sample_delta,
                    keyframe_indices_1based=keyframe_indices_1based,
                )
            )
        else:
            children.append(make_box(btype, payload))
    return make_box(b"mdia", b"".join(children))


def _rebuild_minf(
    minf_payload: bytes,
    frame_sizes: List[int],
    frame_offsets: List[int],
    sample_delta: int,
    keyframe_indices_1based: Optional[List[int]],
) -> bytes:
    children: List[bytes] = []
    for btype, _, _, _, payload in iter_child_boxes(minf_payload):
        if btype == b"stbl":
            children.append(
                _rebuild_stbl(
                    payload,
                    frame_sizes=frame_sizes,
                    frame_offsets=frame_offsets,
                    sample_delta=sample_delta,
                    keyframe_indices_1based=keyframe_indices_1based,
                )
            )
        else:
            children.append(make_box(btype, payload))
    return make_box(b"minf", b"".join(children))


def _rebuild_stbl(
    stbl_payload: bytes,
    frame_sizes: List[int],
    frame_offsets: List[int],
    sample_delta: int,
    keyframe_indices_1based: Optional[List[int]],
) -> bytes:
    num = len(frame_sizes)
    stsd_box = b""
    for btype, _, _, _, payload in iter_child_boxes(stbl_payload):
        if btype == b"stsd":
            stsd_box = make_box(b"stsd", payload)
            break

    # stts: 1 entry covering all frames
    stts_payload = struct.pack(">IIII", 0, 1, num, sample_delta)
    stts_box = make_box(b"stts", stts_payload)

    # stsc: 1 sample per chunk
    stsc_payload = struct.pack(">IIIII", 0, 1, 1, 1, 1)
    stsc_box = make_box(b"stsc", stsc_payload)

    # stsz: individual frame sizes
    stsz_header = struct.pack(">III", 0, 0, num)
    stsz_entries = struct.pack(f">{num}I", *frame_sizes) if num > 0 else b""
    stsz_box = make_box(b"stsz", stsz_header + stsz_entries)

    # stco / co64
    max_off = max(frame_offsets) if frame_offsets else 0
    if max_off <= 0xFFFFFFFF:
        stco_header = struct.pack(">II", 0, num)
        stco_entries = struct.pack(f">{num}I", *frame_offsets) if num > 0 else b""
        offset_box = make_box(b"stco", stco_header + stco_entries)
    else:
        co64_header = struct.pack(">II", 0, num)
        co64_entries = struct.pack(f">{num}Q", *frame_offsets) if num > 0 else b""
        offset_box = make_box(b"co64", co64_header + co64_entries)

    boxes = [stsd_box, stts_box, stsc_box, stsz_box, offset_box]

    if keyframe_indices_1based:
        knum = len(keyframe_indices_1based)
        stss_payload = struct.pack(">II", 0, knum) + struct.pack(
            f">{knum}I", *keyframe_indices_1based
        )
        boxes.append(make_box(b"stss", stss_payload))

    return make_box(b"stbl", b"".join(boxes))
