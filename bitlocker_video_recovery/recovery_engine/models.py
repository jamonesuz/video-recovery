from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class ContainerType(str, Enum):
    MOV = "MOV"
    MP4 = "MP4"
    RAW = "RAW"
    UNKNOWN = "UNKNOWN"


class CodecProfile(str, Enum):
    AUTO = "auto"
    PRORES = "prores"
    HEVC = "hevc"
    H264 = "h264"
    RAW = "raw"


class BlockClassification(str, Enum):
    INTACT_SIGNATURE = "intact_signature"
    INTACT_LOW_ENTROPY = "intact_low_entropy"
    ENCRYPTED_BITLOCKER = "encrypted_bitlocker"
    EMPTY_PADDING = "empty_padding"


@dataclass
class AtomInfo:
    atom_type: str
    offset: int
    size: int
    header_size: int = 8


@dataclass
class ReferenceAnalysis:
    file_path: str
    file_name: str
    file_size: int
    container: ContainerType
    codec_profile: CodecProfile
    codec_fourcc: str
    codec_description: str
    atoms: List[AtomInfo] = field(default_factory=list)
    moov_offset: Optional[int] = None
    moov_size: Optional[int] = None
    mdat_offset: Optional[int] = None
    mdat_size: Optional[int] = None
    ftyp_prefix_size: int = 0
    raw_signature: Optional[str] = None
    raw_header_size: int = 0
    video_track_info: Dict[str, Any] = field(default_factory=dict)
    ffprobe_info: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_path": self.file_path,
            "file_name": self.file_name,
            "file_size": self.file_size,
            "container": self.container.value,
            "codec_profile": self.codec_profile.value,
            "codec_fourcc": self.codec_fourcc,
            "codec_description": self.codec_description,
            "atoms": [
                {"type": a.atom_type, "offset": a.offset, "size": a.size}
                for a in self.atoms
            ],
            "moov_offset": self.moov_offset,
            "moov_size": self.moov_size,
            "mdat_offset": self.mdat_offset,
            "mdat_size": self.mdat_size,
            "ftyp_prefix_size": self.ftyp_prefix_size,
            "raw_signature": self.raw_signature,
            "raw_header_size": self.raw_header_size,
            "video_track_info": self.video_track_info,
            "ffprobe_info": self.ffprobe_info,
            "notes": self.notes,
        }


@dataclass
class RecoveryConfig:
    block_size: int = 65536  # 64 KiB
    entropy_threshold: float = 7.92  # Bits/byte; BitLocker AES-XTS is typically >= 7.97
    profile: CodecProfile = CodecProfile.AUTO
    min_contiguous_blocks: int = 1
    use_ffmpeg_remux: bool = True
    max_map_points: int = 240  # Downsampled block map points for UI visualization


@dataclass
class BlockStat:
    index: int
    offset: int
    size: int
    entropy: float
    classification: BlockClassification
    signatures_found: List[str] = field(default_factory=list)


@dataclass
class FileRecoveryResult:
    source_path: str
    output_path: Optional[str]
    success: bool
    detected_profile: str
    codec_fourcc: str
    total_blocks: int
    kept_blocks: int
    filtered_encrypted_blocks: int
    filtered_empty_blocks: int
    recovered_frames_or_units: int
    avg_kept_entropy: float
    avg_filtered_entropy: float
    reference_prefix_info: str
    ffprobe_verified: Optional[bool] = None
    ffprobe_summary: Optional[str] = None
    logs: List[str] = field(default_factory=list)
    block_map: List[Dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_path": self.source_path,
            "output_path": self.output_path,
            "success": self.success,
            "detected_profile": self.detected_profile,
            "codec_fourcc": self.codec_fourcc,
            "total_blocks": self.total_blocks,
            "kept_blocks": self.kept_blocks,
            "filtered_encrypted_blocks": self.filtered_encrypted_blocks,
            "filtered_empty_blocks": self.filtered_empty_blocks,
            "recovered_frames_or_units": self.recovered_frames_or_units,
            "avg_kept_entropy": round(self.avg_kept_entropy, 4),
            "avg_filtered_entropy": round(self.avg_filtered_entropy, 4),
            "reference_prefix_info": self.reference_prefix_info,
            "ffprobe_verified": self.ffprobe_verified,
            "ffprobe_summary": self.ffprobe_summary,
            "logs": self.logs,
            "block_map": self.block_map,
            "error": self.error,
        }
