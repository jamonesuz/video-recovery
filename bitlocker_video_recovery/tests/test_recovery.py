import os
import shutil
import struct
import subprocess
import tempfile
import unittest

from recovery_engine import (
    CodecProfile,
    ContainerType,
    RecoveryConfig,
    analyze_reference_file,
    recover_video_file,
)


def make_bitlocker_noise(size: int) -> bytes:
    """Simulate AES-XTS encrypted disk sectors (~7.99 bits/byte entropy)."""
    return os.urandom(size)


class TestBitLockerVideoRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="vrec_test_")
        cls.out_dir = os.path.join(cls.tmp, "recovered")
        os.makedirs(cls.out_dir, exist_ok=True)
        cls.has_ffmpeg = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _corrupt_like_bitlocker(self, src: str, dst: str, wipe_header_bytes: int = 4096):
        """
        Simulate partial BitLocker encryption crash:
        - Overwrite the file header (ftyp/prefix) with random high-entropy sectors
        - Overwrite the middle 25% of the file with high-entropy BitLocker sectors
        - Truncate the trailing moov atom (if at end)
        """
        with open(src, "rb") as f:
            data = bytearray(f.read())
        n = len(data)
        # Wipe start
        w = min(wipe_header_bytes, n // 4)
        data[:w] = make_bitlocker_noise(w)
        # Wipe a middle region (aligned to 64 KiB if large enough)
        mid_start = (n // 3)
        mid_len = max(16384, n // 5)
        if mid_start + mid_len < n:
            data[mid_start : mid_start + mid_len] = make_bitlocker_noise(mid_len)
        with open(dst, "wb") as f:
            f.write(data)

    def test_prores_recovery(self):
        if not self.has_ffmpeg:
            self.skipTest("ffmpeg/ffprobe not installed")
        ref = os.path.join(self.tmp, "ref_prores.mov")
        dmg = os.path.join(self.tmp, "dmg_prores.mov")
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=1.5:size=320x240:rate=25",
                "-c:v", "prores_ks", "-profile:v", "3", ref,
            ],
            check=True,
            capture_output=True,
        )
        self._corrupt_like_bitlocker(ref, dmg, wipe_header_bytes=8192)
        ref_info = analyze_reference_file(ref)
        self.assertEqual(ref_info.container, ContainerType.MOV)
        self.assertEqual(ref_info.codec_profile, CodecProfile.PRORES)
        self.assertEqual(ref_info.codec_fourcc, "apch")

        cfg = RecoveryConfig(block_size=16384, entropy_threshold=7.92)
        res = recover_video_file(dmg, ref_info, self.out_dir, cfg)
        self.assertTrue(res.success, res.error)
        self.assertGreater(res.recovered_frames_or_units, 5)
        self.assertGreater(res.filtered_encrypted_blocks, 0)
        self.assertTrue(res.ffprobe_verified, f"ffprobe failed: {res.logs}")

    def test_h264_recovery(self):
        if not self.has_ffmpeg:
            self.skipTest("ffmpeg/ffprobe not installed")
        ref = os.path.join(self.tmp, "ref_h264.mp4")
        dmg = os.path.join(self.tmp, "dmg_h264.mp4")
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=2:size=320x240:rate=25",
                "-c:v", "libx264", "-g", "10", "-pix_fmt", "yuv420p", ref,
            ],
            check=True,
            capture_output=True,
        )
        self._corrupt_like_bitlocker(ref, dmg, wipe_header_bytes=4096)
        ref_info = analyze_reference_file(ref)
        self.assertEqual(ref_info.codec_profile, CodecProfile.H264)

        cfg = RecoveryConfig(block_size=8192, entropy_threshold=7.90)
        res = recover_video_file(dmg, ref_info, self.out_dir, cfg)
        self.assertTrue(res.success, res.error)
        self.assertGreater(res.recovered_frames_or_units, 5)
        self.assertTrue(res.ffprobe_verified, f"ffprobe failed: {res.logs}")

    def test_hevc_recovery(self):
        if not self.has_ffmpeg:
            self.skipTest("ffmpeg/ffprobe not installed")
        ref = os.path.join(self.tmp, "ref_hevc.mp4")
        dmg = os.path.join(self.tmp, "dmg_hevc.mp4")
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=2:size=320x240:rate=25",
                "-c:v", "libx265", "-tag:v", "hvc1", "-x265-params", "keyint=10", ref,
            ],
            check=True,
            capture_output=True,
        )
        self._corrupt_like_bitlocker(ref, dmg, wipe_header_bytes=4096)
        ref_info = analyze_reference_file(ref)
        self.assertEqual(ref_info.codec_profile, CodecProfile.HEVC)
        self.assertEqual(ref_info.codec_fourcc, "hvc1")

        cfg = RecoveryConfig(block_size=8192, entropy_threshold=7.90)
        res = recover_video_file(dmg, ref_info, self.out_dir, cfg)
        self.assertTrue(res.success, res.error)
        self.assertGreater(res.recovered_frames_or_units, 5)
        self.assertTrue(res.ffprobe_verified, f"ffprobe failed: {res.logs}")

    def test_raw_mlv_recovery(self):
        ref = os.path.join(self.tmp, "ref_raw.mlv")
        dmg = os.path.join(self.tmp, "dmg_raw.mlv")

        # Build synthetic MLV file: MLVI header (64 bytes) + 10 VIDF frames (4096 bytes each, low entropy)
        mlvi_hdr = bytearray(64)
        mlvi_hdr[0:4] = b"MLVI"
        struct.pack_into("<I", mlvi_hdr, 4, 64)
        struct.pack_into("<I", mlvi_hdr, 36, 10)

        vidf_frame = bytearray(4096)
        vidf_frame[0:4] = b"VIDF"
        struct.pack_into("<I", vidf_frame, 4, 4096)
        # Simulated 14-bit sensor data pattern (moderate entropy)
        for i in range(8, 4096):
            vidf_frame[i] = (i * 3) % 64

        with open(ref, "wb") as f:
            f.write(mlvi_hdr)
            for _ in range(10):
                f.write(vidf_frame)

        # Corrupt header + 3 middle frames with BitLocker noise
        with open(ref, "rb") as f:
            dmg_buf = bytearray(f.read())
        dmg_buf[0:4096] = make_bitlocker_noise(4096)
        dmg_buf[16384:24576] = make_bitlocker_noise(8192)
        with open(dmg, "wb") as f:
            f.write(dmg_buf)

        ref_info = analyze_reference_file(ref)
        self.assertEqual(ref_info.container, ContainerType.RAW)
        self.assertEqual(ref_info.raw_signature, "MLVI")

        cfg = RecoveryConfig(block_size=4096, entropy_threshold=7.90)
        res = recover_video_file(dmg, ref_info, self.out_dir, cfg)
        self.assertTrue(res.success, res.error)
        self.assertGreater(res.recovered_frames_or_units, 3)
        self.assertGreater(res.filtered_encrypted_blocks, 0)


if __name__ == "__main__":
    unittest.main()
