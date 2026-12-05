from __future__ import annotations

import os
import shutil
import struct
import subprocess
from typing import Any, Dict, List, Optional, Tuple

from .analyzer import analyze_reference_file, run_ffprobe
from .entropy import PRORES_MAGIC, RAW_SIGNATURES, classify_block
from .models import (
    BlockClassification,
    BlockStat,
    CodecProfile,
    ContainerType,
    FileRecoveryResult,
    RecoveryConfig,
    ReferenceAnalysis,
)
from .mp4_parser import (
    extract_moov_video_metadata,
    make_box,
    rebuild_moov_for_recovered_frames,
)


def _downsample_block_map(
    blocks: List[BlockStat], max_points: int
) -> List[Dict[str, Any]]:
    if not blocks:
        return []
    if len(blocks) <= max_points:
        return [
            {
                "idx": b.index,
                "offset": b.offset,
                "entropy": round(b.entropy, 3),
                "cls": b.classification.value,
                "sigs": b.signatures_found,
            }
            for b in blocks
        ]

    step = len(blocks) / float(max_points)
    result = []
    for i in range(max_points):
        start = int(i * step)
        end = max(start + 1, int((i + 1) * step))
        chunk = blocks[start:end]
        avg_ent = sum(c.entropy for c in chunk) / len(chunk)
        # Priority for visualization: encrypted > intact_signature > intact_low_entropy > empty
        classes = {c.classification for c in chunk}
        if BlockClassification.ENCRYPTED_BITLOCKER in classes and all(
            c.classification == BlockClassification.ENCRYPTED_BITLOCKER for c in chunk
        ):
            cls = BlockClassification.ENCRYPTED_BITLOCKER.value
        elif BlockClassification.INTACT_SIGNATURE in classes:
            cls = BlockClassification.INTACT_SIGNATURE.value
        elif BlockClassification.INTACT_LOW_ENTROPY in classes:
            cls = BlockClassification.INTACT_LOW_ENTROPY.value
        elif BlockClassification.ENCRYPTED_BITLOCKER in classes:
            cls = BlockClassification.ENCRYPTED_BITLOCKER.value
        else:
            cls = BlockClassification.EMPTY_PADDING.value
        result.append(
            {
                "idx": chunk[0].index,
                "offset": chunk[0].offset,
                "entropy": round(avg_ent, 3),
                "cls": cls,
                "sigs": [s for c in chunk for s in c.signatures_found][:3],
            }
        )
    return result


def _extract_prores_frames_from_buffer(buf: bytes) -> List[bytes]:
    """Extract intact ProRes frames ('icpf') from a contiguous surviving buffer."""
    frames: List[bytes] = []
    pos = 0
    n = len(buf)
    while pos + 12 <= n:
        idx = buf.find(PRORES_MAGIC, pos + 4)
        if idx == -1:
            break
        frame_start = idx - 4
        frame_size = struct.unpack(">I", buf[frame_start:idx])[0]
        # Validate ProRes frame header:
        # bytes 8..10: header_size (uint16 BE, typically 148)
        # byte 10: version (0 or 1)
        if (
            256 <= frame_size <= 100 * 1024 * 1024
            and frame_start + frame_size <= n
            and frame_start + 12 <= n
        ):
            hdr_size = struct.unpack(">H", buf[idx + 4 : idx + 6])[0]
            version = buf[idx + 6]
            if 28 <= hdr_size <= 512 and version in (0, 1):
                frames.append(buf[frame_start : frame_start + frame_size])
                pos = frame_start + frame_size
                continue
        pos = idx + 4
    return frames


def _extract_nal_frames_from_buffer(
    buf: bytes, is_hevc: bool, nal_len_size: int = 4
) -> Tuple[List[bytes], List[int]]:
    """
    Extract length-prefixed (AVCC/HVCC) or Annex-B NAL units from a surviving buffer
    and group them into Access Units (frames) in length-prefixed MP4 format.
    Returns (frames_bytes_list, keyframe_indices_1based).
    """
    nalus: List[Tuple[bytes, bool, bool]] = []  # (nalu_bytes, is_vcl, is_keyframe)
    n = len(buf)
    pos = 0

    def classify_nal(nal_data: bytes) -> Tuple[bool, bool, bool]:
        if not nal_data:
            return False, False, False
        b0 = nal_data[0]
        if b0 & 0x80:  # forbidden_zero_bit must be 0
            return False, False, False
        if is_hevc:
            if len(nal_data) < 2:
                return False, False, False
            nal_type = (b0 >> 1) & 0x3F
            if nal_type > 40:
                return False, False, False
            is_vcl = 0 <= nal_type <= 21
            is_key = nal_type in (19, 20, 21)
            return True, is_vcl, is_key
        else:
            nal_type = b0 & 0x1F
            if nal_type == 0 or nal_type > 12:
                return False, False, False
            is_vcl = 1 <= nal_type <= 5
            is_key = nal_type == 5
            return True, is_vcl, is_key

    # Pass 1: Try length-prefixed scanning (standard MP4/MOV mdat)
    while pos + nal_len_size + 2 <= n:
        if nal_len_size == 4:
            nlen = struct.unpack(">I", buf[pos : pos + 4])[0]
        elif nal_len_size == 2:
            nlen = struct.unpack(">H", buf[pos : pos + 2])[0]
        else:
            nlen = buf[pos]

        if 2 <= nlen <= 20 * 1024 * 1024 and pos + nal_len_size + nlen <= n:
            cand = buf[pos + nal_len_size : pos + nal_len_size + nlen]
            valid, is_vcl, is_key = classify_nal(cand)
            if valid:
                # Extra sanity check: if another valid length follows immediately or we're at end
                nalus.append((cand, is_vcl, is_key))
                pos += nal_len_size + nlen
                continue
        pos += 1

    # Pass 2: If length-prefixed found very little, try Annex-B start codes
    if len(nalus) < 2:
        nalus.clear()
        sc = b"\x00\x00\x00\x01"
        starts: List[int] = []
        p = 0
        while True:
            idx = buf.find(sc, p)
            if idx == -1:
                break
            starts.append(idx)
            p = idx + 4
        for i, st in enumerate(starts):
            end = starts[i + 1] if i + 1 < len(starts) else n
            cand = buf[st + 4 : end]
            valid, is_vcl, is_key = classify_nal(cand)
            if valid:
                nalus.append((cand, is_vcl, is_key))

    # Group NALUs into frames (each VCL NALU or sequence of non-VCL + VCL forms a frame)
    frames: List[bytes] = []
    keyframes_1based: List[int] = []
    pending_non_vcl: List[bytes] = []

    for cand, is_vcl, is_key in nalus:
        # Drop SPS/PPS/VPS from mdat if using hvc1/avc1? Keeping SEI/AUD is fine;
        # wrap each NALU with 4-byte length prefix
        packed = struct.pack(">I", len(cand)) + cand
        if is_vcl:
            frame_bytes = b"".join(pending_non_vcl) + packed
            pending_non_vcl.clear()
            frames.append(frame_bytes)
            if is_key:
                keyframes_1based.append(len(frames))
        else:
            # Skip parameter sets (VPS/SPS/PPS) if they belong in stsd, keep AUD/SEI
            b0 = cand[0]
            if is_hevc:
                nt = (b0 >> 1) & 0x3F
                if nt not in (32, 33, 34):
                    pending_non_vcl.append(packed)
            else:
                nt = b0 & 0x1F
                if nt not in (7, 8):
                    pending_non_vcl.append(packed)

    return frames, keyframes_1based


def _extract_mlv_blocks_from_buffer(buf: bytes) -> Tuple[List[bytes], int]:
    """Extract MLVI/VIDF/AUDF/INFO blocks from a Magic Lantern RAW buffer."""
    blocks: List[bytes] = []
    video_frames = 0
    pos = 0
    n = len(buf)
    valid_tags = (b"VIDF", b"AUDF", b"INFO", b"RAWI", b"EXPO", b"LENS", b"RTCI", b"IDNT")
    while pos + 8 <= n:
        tag = buf[pos : pos + 4]
        if tag in valid_tags:
            bsize = struct.unpack("<I", buf[pos + 4 : pos + 8])[0]
            if 8 <= bsize <= 50 * 1024 * 1024 and pos + bsize <= n:
                blocks.append(buf[pos : pos + bsize])
                if tag == b"VIDF":
                    video_frames += 1
                pos += bsize
                continue
        pos += 1
    return blocks, video_frames


def recover_video_file(
    damaged_path: str,
    reference: ReferenceAnalysis,
    output_dir: str,
    config: Optional[RecoveryConfig] = None,
) -> FileRecoveryResult:
    """
    Recover a BitLocker-damaged video file using an intact reference file.
    """
    if config is None:
        config = RecoveryConfig()

    logs: List[str] = []
    if not os.path.isfile(damaged_path):
        return FileRecoveryResult(
            source_path=damaged_path,
            output_path=None,
            success=False,
            detected_profile=reference.codec_profile.value,
            codec_fourcc=reference.codec_fourcc,
            total_blocks=0,
            kept_blocks=0,
            filtered_encrypted_blocks=0,
            filtered_empty_blocks=0,
            recovered_frames_or_units=0,
            avg_kept_entropy=0.0,
            avg_filtered_entropy=0.0,
            reference_prefix_info="N/A",
            error=f"Повреждённый файл не найден: {damaged_path}",
            logs=[f"Ошибка: файл не найден {damaged_path}"],
        )

    profile = (
        reference.codec_profile
        if config.profile == CodecProfile.AUTO
        else config.profile
    )
    if profile == CodecProfile.AUTO:
        profile = CodecProfile.PRORES if reference.container == ContainerType.MOV else CodecProfile.H264

    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(damaged_path))[0]
    ref_ext = os.path.splitext(reference.file_name)[1] or (
        ".mov" if reference.container == ContainerType.MOV else ".mp4"
    )
    output_path = os.path.join(output_dir, f"{base_name}_recovered{ref_ext}")

    file_size = os.path.getsize(damaged_path)
    block_size = max(4096, config.block_size)

    logs.append(
        f"Эталон: {reference.file_name} | Контейнер: {reference.container.value} | "
        f"Кодек: {reference.codec_description} ({reference.codec_fourcc or 'N/A'})"
    )
    logs.append(
        f"Анализ повреждённого файла: {os.path.basename(damaged_path)} ({file_size:,} байт) | "
        f"Блок: {block_size // 1024} КиБ | Порог энтропии: {config.entropy_threshold:.2f} бит/байт"
    )

    # Step 1: Block-by-block Shannon entropy & signature scan
    block_stats: List[BlockStat] = []
    kept_ranges: List[Tuple[int, int]] = []
    kept_entropies: List[float] = []
    filtered_entropies: List[float] = []
    filtered_encrypted = 0
    filtered_empty = 0

    with open(damaged_path, "rb") as f:
        idx = 0
        offset = 0
        while offset < file_size:
            chunk = f.read(block_size)
            if not chunk:
                break
            ent, cls, sigs = classify_block(chunk, config.entropy_threshold, profile)
            block_stats.append(
                BlockStat(
                    index=idx,
                    offset=offset,
                    size=len(chunk),
                    entropy=ent,
                    classification=cls,
                    signatures_found=sigs,
                )
            )
            if cls in (
                BlockClassification.INTACT_SIGNATURE,
                BlockClassification.INTACT_LOW_ENTROPY,
            ):
                kept_entropies.append(ent)
                if kept_ranges and kept_ranges[-1][1] == offset:
                    kept_ranges[-1] = (kept_ranges[-1][0], offset + len(chunk))
                else:
                    kept_ranges.append((offset, offset + len(chunk)))
            elif cls == BlockClassification.ENCRYPTED_BITLOCKER:
                filtered_encrypted += 1
                filtered_entropies.append(ent)
            else:
                filtered_empty += 1
                filtered_entropies.append(ent)

            offset += len(chunk)
            idx += 1

    total_blocks = len(block_stats)
    kept_blocks = len(kept_entropies)
    avg_kept_ent = sum(kept_entropies) / kept_blocks if kept_blocks else 0.0
    avg_filt_ent = (
        sum(filtered_entropies) / len(filtered_entropies) if filtered_entropies else 0.0
    )

    logs.append(
        f"Сканирование блоков завершено: всего {total_blocks}, сохранено {kept_blocks} "
        f"(ср. энтропия {avg_kept_ent:.3f}), отсеяно BitLocker: {filtered_encrypted}, "
        f"пустых/паддинг: {filtered_empty} (ср. энтропия отсеянных {avg_filt_ent:.3f})."
    )
    logs.append(f"Найдено непрерывных уцелевших сегментов: {len(kept_ranges)}.")

    if not kept_ranges:
        return FileRecoveryResult(
            source_path=damaged_path,
            output_path=None,
            success=False,
            detected_profile=profile.value,
            codec_fourcc=reference.codec_fourcc,
            total_blocks=total_blocks,
            kept_blocks=0,
            filtered_encrypted_blocks=filtered_encrypted,
            filtered_empty_blocks=filtered_empty,
            recovered_frames_or_units=0,
            avg_kept_entropy=avg_kept_ent,
            avg_filtered_entropy=avg_filt_ent,
            reference_prefix_info="Не применено (нет уцелевших блоков)",
            logs=logs,
            block_map=_downsample_block_map(block_stats, config.max_map_points),
            error="Уцелевшие блоки не обнаружены — возможно, файл полностью зашифрован или порог энтропии слишком низкий.",
        )

    # Step 2: Load reference prefix & moov (or RAW header)
    ref_prefix = b""
    ref_moov = b""
    ref_prefix_desc = ""

    with open(reference.file_path, "rb") as rf:
        if reference.container in (ContainerType.MOV, ContainerType.MP4):
            if reference.ftyp_prefix_size > 0:
                rf.seek(0)
                ref_prefix = rf.read(reference.ftyp_prefix_size)
            else:
                # Fallback minimal ftyp
                brand = b"qt  " if reference.container == ContainerType.MOV else b"isom"
                ref_prefix = make_box(b"ftyp", brand + b"\x00\x00\x02\x00" + brand)
            if reference.moov_offset is not None and reference.moov_size is not None:
                rf.seek(reference.moov_offset)
                ref_moov = rf.read(reference.moov_size)
            ref_prefix_desc = (
                f"ftyp ({len(ref_prefix)} байт) + шаблон moov ({len(ref_moov)} байт, кодек {reference.codec_fourcc})"
            )
        else:
            hdr_sz = reference.raw_header_size or min(4096, reference.file_size)
            rf.seek(0)
            ref_prefix = rf.read(hdr_sz)
            ref_prefix_desc = f"RAW-заголовок ({len(ref_prefix)} байт, сигнатура {reference.raw_signature or 'RAW'})"

    logs.append(f"Из референса взято: {ref_prefix_desc}")

    # Step 3: Extract frames/units from surviving segments and assemble output
    recovered_count = 0

    if profile == CodecProfile.RAW or reference.container == ContainerType.RAW:
        # RAW recovery
        raw_chunks: List[bytes] = []
        is_mlv = reference.raw_signature == "MLVI"
        mlv_frames = 0
        with open(damaged_path, "rb") as df:
            for seg_start, seg_end in kept_ranges:
                df.seek(seg_start)
                seg_data = df.read(seg_end - seg_start)
                if is_mlv:
                    blks, vcnt = _extract_mlv_blocks_from_buffer(seg_data)
                    raw_chunks.extend(blks)
                    mlv_frames += vcnt
                else:
                    raw_chunks.append(seg_data)

        if is_mlv:
            recovered_count = mlv_frames or len(raw_chunks)
            header_buf = bytearray(ref_prefix)
            # Patch videoFrameCount in MLVI header (offset 36, uint32 LE) if header >= 40 bytes
            if len(header_buf) >= 40 and header_buf[:4] == b"MLVI":
                struct.pack_into("<I", header_buf, 36, mlv_frames)
            with open(output_path, "wb") as out:
                out.write(header_buf)
                for c in raw_chunks:
                    out.write(c)
        else:
            recovered_count = len(raw_chunks)
            with open(output_path, "wb") as out:
                out.write(ref_prefix)
                for c in raw_chunks:
                    out.write(c)

        logs.append(
            f"RAW-сборка завершена: записано {recovered_count} кадров/секций в {os.path.basename(output_path)}."
        )
        return FileRecoveryResult(
            source_path=damaged_path,
            output_path=output_path,
            success=True,
            detected_profile=profile.value,
            codec_fourcc=reference.codec_fourcc,
            total_blocks=total_blocks,
            kept_blocks=kept_blocks,
            filtered_encrypted_blocks=filtered_encrypted,
            filtered_empty_blocks=filtered_empty,
            recovered_frames_or_units=recovered_count,
            avg_kept_entropy=avg_kept_ent,
            avg_filtered_entropy=avg_filt_ent,
            reference_prefix_info=ref_prefix_desc,
            ffprobe_verified=None,
            logs=logs,
            block_map=_downsample_block_map(block_stats, config.max_map_points),
        )

    # ISO BMFF (ProRes / HEVC / H.264) recovery
    if not ref_moov:
        return FileRecoveryResult(
            source_path=damaged_path,
            output_path=None,
            success=False,
            detected_profile=profile.value,
            codec_fourcc=reference.codec_fourcc,
            total_blocks=total_blocks,
            kept_blocks=kept_blocks,
            filtered_encrypted_blocks=filtered_encrypted,
            filtered_empty_blocks=filtered_empty,
            recovered_frames_or_units=0,
            avg_kept_entropy=avg_kept_ent,
            avg_filtered_entropy=avg_filt_ent,
            reference_prefix_info=ref_prefix_desc,
            logs=logs,
            block_map=_downsample_block_map(block_stats, config.max_map_points),
            error="В эталонном файле отсутствует атом moov — невозможно реконструировать контейнер.",
        )

    ref_meta = extract_moov_video_metadata(ref_moov)
    nal_len_size = ref_meta.get("nal_length_size", 4)

    all_frames: List[bytes] = []
    all_keyframes: List[int] = []

    with open(damaged_path, "rb") as df:
        for seg_start, seg_end in kept_ranges:
            df.seek(seg_start)
            seg_data = df.read(seg_end - seg_start)
            if profile == CodecProfile.PRORES:
                frames = _extract_prores_frames_from_buffer(seg_data)
                all_frames.extend(frames)
            else:
                is_hevc = profile == CodecProfile.HEVC
                frames, kf = _extract_nal_frames_from_buffer(
                    seg_data, is_hevc=is_hevc, nal_len_size=nal_len_size
                )
                base_idx = len(all_frames)
                all_frames.extend(frames)
                all_keyframes.extend([base_idx + k for k in kf])

    recovered_count = len(all_frames)
    if recovered_count == 0:
        logs.append(
            "Предупреждение: не удалось выделить целые кадры по сигнатурам; "
            "попробуйте уменьшить размер блока или скорректировать порог энтропии."
        )
        return FileRecoveryResult(
            source_path=damaged_path,
            output_path=None,
            success=False,
            detected_profile=profile.value,
            codec_fourcc=reference.codec_fourcc,
            total_blocks=total_blocks,
            kept_blocks=kept_blocks,
            filtered_encrypted_blocks=filtered_encrypted,
            filtered_empty_blocks=filtered_empty,
            recovered_frames_or_units=0,
            avg_kept_entropy=avg_kept_ent,
            avg_filtered_entropy=avg_filt_ent,
            reference_prefix_info=ref_prefix_desc,
            logs=logs,
            block_map=_downsample_block_map(block_stats, config.max_map_points),
            error="Уцелевшие блоки найдены, но ни одного целого кадра не выделено.",
        )

    # Assemble: ftyp + mdat + rebuilt moov
    mdat_payload_size = sum(len(fr) for fr in all_frames)
    use_64_mdat = (8 + mdat_payload_size) > 0xFFFFFFFF
    mdat_header_size = 16 if use_64_mdat else 8
    mdat_offset = len(ref_prefix)
    first_frame_offset = mdat_offset + mdat_header_size

    frame_sizes: List[int] = []
    frame_offsets: List[int] = []
    cur_off = first_frame_offset
    for fr in all_frames:
        sz = len(fr)
        frame_sizes.append(sz)
        frame_offsets.append(cur_off)
        cur_off += sz

    rebuilt_moov = rebuild_moov_for_recovered_frames(
        ref_moov_bytes=ref_moov,
        frame_sizes=frame_sizes,
        frame_offsets=frame_offsets,
        keyframe_indices_1based=(
            all_keyframes if (profile != CodecProfile.PRORES and all_keyframes) else None
        ),
    )

    with open(output_path, "wb") as out:
        out.write(ref_prefix)
        if use_64_mdat:
            out.write(struct.pack(">I4sQ", 1, b"mdat", 16 + mdat_payload_size))
        else:
            out.write(struct.pack(">I4s", 8 + mdat_payload_size, b"mdat"))
        for fr in all_frames:
            out.write(fr)
        out.write(rebuilt_moov)

    logs.append(
        f"Собрано {recovered_count} кадров в mdat ({mdat_payload_size:,} байт), "
        f"реконструирован атом moov ({len(rebuilt_moov):,} байт)."
    )

    # Optional ffprobe verification
    probe = run_ffprobe(output_path)
    ffprobe_verified = bool(probe and probe.get("codec_name"))
    ffprobe_summary = None
    if probe:
        ffprobe_summary = (
            f"{probe.get('codec_name')} {probe.get('width')}x{probe.get('height')} "
            f"fps={probe.get('r_frame_rate')} dur={probe.get('duration')}s"
        )
        logs.append(f"Проверка ffprobe: OK ({ffprobe_summary})")
    else:
        logs.append("Проверка ffprobe: не выполнена или не обнаружен видеопоток.")

    return FileRecoveryResult(
        source_path=damaged_path,
        output_path=output_path,
        success=True,
        detected_profile=profile.value,
        codec_fourcc=reference.codec_fourcc,
        total_blocks=total_blocks,
        kept_blocks=kept_blocks,
        filtered_encrypted_blocks=filtered_encrypted,
        filtered_empty_blocks=filtered_empty,
        recovered_frames_or_units=recovered_count,
        avg_kept_entropy=avg_kept_ent,
        avg_filtered_entropy=avg_filt_ent,
        reference_prefix_info=ref_prefix_desc,
        ffprobe_verified=ffprobe_verified,
        ffprobe_summary=ffprobe_summary,
        logs=logs,
        block_map=_downsample_block_map(block_stats, config.max_map_points),
    )
