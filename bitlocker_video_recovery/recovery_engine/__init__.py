"""Core recovery engine for BitLocker-damaged video files using a reference file."""

from .models import (
    BlockClassification,
    BlockStat,
    CodecProfile,
    ContainerType,
    FileRecoveryResult,
    RecoveryConfig,
    ReferenceAnalysis,
)
from .analyzer import analyze_reference_file
from .recoverer import recover_video_file

__all__ = [
    "BlockClassification",
    "BlockStat",
    "CodecProfile",
    "ContainerType",
    "FileRecoveryResult",
    "RecoveryConfig",
    "ReferenceAnalysis",
    "analyze_reference_file",
    "recover_video_file",
]
