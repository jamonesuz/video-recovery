from __future__ import annotations

import json
import os
import shutil
import subprocess
from typing import Any, Dict, List

from .entropy import RAW_SIGNATURES
from .models import CodecProfile, ContainerType, ReferenceAnalysis
from .mp4_parser import (
    H264_FOURCCS,
    HEVC_FOURCCS,
    PRORES_FOURCCS,
    RAW_FOURCCS,
    extract_moov_video_metadata,
    read_top_level_atoms,
)

CODEC_DESCRIPTIONS = {
    "apch": "Apple ProRes 422 HQ",
    "apcn": "Apple ProRes 422",
    "apcs": "Apple ProRes 422 LT",
    "apco": "Apple ProRes 422 Proxy",
    "ap4h": "Apple ProRes 4444",
    "ap4x": "Apple ProRes 4444 XQ",
    "hvc1": "HEVC / H.265 (hvc1, parameter sets in stsd)",
    "hev1": "HEVC / H.265 (hev1, in-band parameter sets allowed)",
    "avc1": "H.264 / AVC (avc1, parameter sets in stsd)",
    "avc3": "H.264 / AVC (avc3, in-band parameter sets allowed)",
    "braw": "Blackmagic RAW (BRAW)",
}


def run_ffprobe(file_path: str) -> Dict[str, Any]:
    """Optional ffprobe inspection for additional metadata."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return {}
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                file_path,
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode == 0 and proc.stdout:
            data = json.loads(proc.stdout)
            streams = data.get("streams", [])
            vstream = next((s for s in streams if s.get("codec_type") == "video"), {})
            return {
                "format_name": data.get("format", {}).get("format_name"),
                "duration": data.get("format", {}).get("duration"),
                "bit_rate": data.get("format", {}).get("bit_rate"),
                "codec_name": vstream.get("codec_name"),
                "codec_tag_string": vstream.get("codec_tag_string"),
                "width": vstream.get("width"),
                "height": vstream.get("height"),
                "r_frame_rate": vstream.get("r_frame_rate"),
                "pix_fmt": vstream.get("pix_fmt"),
            }
    except Exception:
        pass
    return {}


def analyze_reference_file(file_path: str) -> ReferenceAnalysis:
    """Analyze an intact reference video file and extract container/codec structure."""
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Reference file not found: {file_path}")

    file_size = os.path.getsize(file_path)
    file_name = os.path.basename(file_path)
    ext = os.path.splitext(file_name)[1].lower()
    notes: List[str] = []

    with open(file_path, "rb") as f:
        head = f.read(min(4096, file_size))
        atoms = read_top_level_atoms(f, file_size)

    atom_types = {a.atom_type for a in atoms}
    is_isobmff = "ftyp" in atom_types or "moov" in atom_types or "mdat" in atom_types

    container = ContainerType.UNKNOWN
    codec_profile = CodecProfile.AUTO
    codec_fourcc = ""
    codec_desc = "Неизвестный формат"
    moov_offset = None
    moov_size = None
    mdat_offset = None
    mdat_size = None
    ftyp_prefix_size = 0
    raw_signature = None
    raw_header_size = 0
    video_track_info: Dict[str, Any] = {}

    if is_isobmff:
        if ext == ".mov" or b"qt  " in head[:32]:
            container = ContainerType.MOV
        else:
            container = ContainerType.MP4

        for a in atoms:
            if a.atom_type == "ftyp":
                ftyp_prefix_size = a.offset + a.size
            elif a.atom_type == "moov":
                moov_offset = a.offset
                moov_size = a.size
            elif a.atom_type == "mdat":
                if mdat_offset is None:
                    mdat_offset = a.offset
                    mdat_size = a.size

        if moov_offset is not None and moov_size is not None:
            with open(file_path, "rb") as f:
                f.seek(moov_offset)
                moov_bytes = f.read(moov_size)
            meta = extract_moov_video_metadata(moov_bytes)
            # Strip raw binary fields for JSON-friendly dict
            video_track_info = {
                k: v
                for k, v in meta.items()
                if k not in ("avcC", "hvcC", "sps", "pps", "vps")
            }
            if "avcC" in meta:
                video_track_info["has_avcC"] = True
                video_track_info["sps_count"] = len(meta.get("sps", []))
                video_track_info["pps_count"] = len(meta.get("pps", []))
            if "hvcC" in meta:
                video_track_info["has_hvcC"] = True
                video_track_info["vps_count"] = len(meta.get("vps", []))
                video_track_info["sps_count"] = len(meta.get("sps", []))
                video_track_info["pps_count"] = len(meta.get("pps", []))

            codec_fourcc = meta.get("fourcc", "")
            if codec_fourcc in PRORES_FOURCCS:
                codec_profile = CodecProfile.PRORES
                codec_desc = CODEC_DESCRIPTIONS.get(
                    codec_fourcc, f"Apple ProRes ({codec_fourcc})"
                )
            elif codec_fourcc in HEVC_FOURCCS:
                codec_profile = CodecProfile.HEVC
                codec_desc = CODEC_DESCRIPTIONS.get(
                    codec_fourcc, f"HEVC / H.265 ({codec_fourcc})"
                )
            elif codec_fourcc in H264_FOURCCS:
                codec_profile = CodecProfile.H264
                codec_desc = CODEC_DESCRIPTIONS.get(
                    codec_fourcc, f"H.264 / AVC ({codec_fourcc})"
                )
            elif codec_fourcc in RAW_FOURCCS:
                codec_profile = CodecProfile.RAW
                codec_desc = CODEC_DESCRIPTIONS.get(
                    codec_fourcc, f"RAW in Container ({codec_fourcc})"
                )
            else:
                codec_desc = f"ISO BMFF ({codec_fourcc or 'unknown'})"

            notes.append(
                f"Извлечён эталонный атом moov ({moov_size} байт), кодек {codec_fourcc or 'N/A'}."
            )
        else:
            notes.append("Атом moov не найден в референсе — возможен фрагментированный или нестандартный файл.")
    else:
        # Check RAW signatures
        for sig, label in RAW_SIGNATURES:
            if head.startswith(sig) or sig in head[:512]:
                container = ContainerType.RAW
                codec_profile = CodecProfile.RAW
                raw_signature = sig.decode("latin1", errors="replace")
                codec_fourcc = raw_signature
                codec_desc = label
                if sig == b"MLVI":
                    # MLVI header size is in bytes 4..8 (uint32 LE)
                    if len(head) >= 8:
                        import struct

                        hdr_sz = struct.unpack("<I", head[4:8])[0]
                        raw_header_size = hdr_sz if 8 <= hdr_sz <= 4096 else 64
                    else:
                        raw_header_size = 64
                else:
                    raw_header_size = min(4096, file_size)
                notes.append(f"Обнаружена RAW-сигнатура {label} (заголовок {raw_header_size} байт).")
                break

        if container == ContainerType.UNKNOWN and ext in (
            ".raw",
            ".dng",
            ".r3d",
            ".ari",
            ".mlv",
            ".braw",
            ".cine",
        ):
            container = ContainerType.RAW
            codec_profile = CodecProfile.RAW
            codec_fourcc = ext.lstrip(".").upper()
            codec_desc = f"RAW-файл ({codec_fourcc})"
            raw_header_size = min(4096, file_size)
            notes.append(f"Определён как RAW по расширению {ext}.")

    ffprobe_info = run_ffprobe(file_path)
    if ffprobe_info and not codec_fourcc:
        codec_fourcc = ffprobe_info.get("codec_tag_string") or ffprobe_info.get("codec_name") or ""

    return ReferenceAnalysis(
        file_path=file_path,
        file_name=file_name,
        file_size=file_size,
        container=container,
        codec_profile=codec_profile,
        codec_fourcc=codec_fourcc,
        codec_description=codec_desc,
        atoms=atoms,
        moov_offset=moov_offset,
        moov_size=moov_size,
        mdat_offset=mdat_offset,
        mdat_size=mdat_size,
        ftyp_prefix_size=ftyp_prefix_size,
        raw_signature=raw_signature,
        raw_header_size=raw_header_size,
        video_track_info=video_track_info,
        ffprobe_info=ffprobe_info,
        notes=notes,
    )
