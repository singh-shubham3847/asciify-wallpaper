"""Automated tests for Asciify Wallpaper Studio (CPU + RTX GPU + NVENC)."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from cli import main as cli_main
from engine import (
    AsciiRenderer,
    PRESETS,
    RenderConfig,
    convert_image,
    convert_video,
    detect_capabilities,
    probe_video_info,
)
from server import generate_demo_wallpaper


class TestAsciifyEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="asciify_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_image_conversion_all_presets(self) -> None:
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        for x in range(640):
            img[:, x, 1] = int((x / 639) * 200)
        cv2.line(img, (40, 300), (600, 60), (255, 220, 40), 14)
        src = self.tmp / "sample.png"
        cv2.imwrite(str(src), img)

        for preset in PRESETS:
            cfg = RenderConfig.from_preset(preset, resolution="1080p", device="auto")
            out = self.tmp / f"out_{preset}.png"
            res = convert_image(src, out, cfg)
            self.assertTrue(out.is_file())
            self.assertEqual(res["resolution"], [1920, 1080])
            rendered = cv2.imread(str(out))
            self.assertEqual(rendered.shape, (1080, 1920, 3))
            self.assertGreater(int(rendered.max()), 150)

    def test_gpu_cpu_parity(self) -> None:
        caps = detect_capabilities()
        if not caps["gpu_available"]:
            self.skipTest("No GPU OpenGL context available")

        from gpu_renderer import GpuAsciiRenderer

        img = np.zeros((360, 640, 3), dtype=np.uint8)
        img[:180, :] = (240, 190, 30)
        img[180:, :] = (30, 30, 175)
        cv2.circle(img, (320, 180), 90, (255, 255, 255), -1)

        cfg = RenderConfig.from_preset("katana-accent", resolution="1080p", glow=0.0)
        cpu = AsciiRenderer(cfg, (1920, 1080))
        gpu = GpuAsciiRenderer(cfg, (1920, 1080))
        try:
            out_cpu = cpu.render_frame(img, use_temporal=False)
            out_gpu = gpu.render_frame(img, use_temporal=False)
        finally:
            gpu.close()

        mean_diff = float(np.abs(out_cpu.astype(np.float32) - out_gpu.astype(np.float32)).mean())
        self.assertLess(mean_diff, 3.0)

    def test_4k_video_and_cli_roundtrip(self) -> None:
        demo_mp4 = self.tmp / "demo.mp4"
        generate_demo_wallpaper(demo_mp4, seconds=1.0, fps=30)
        info = probe_video_info(demo_mp4)
        self.assertEqual(info["width"], 1280)
        self.assertEqual(info["height"], 720)
        self.assertGreaterEqual(info["frame_count"], 28)

        out_mp4 = self.tmp / "demo_4k.mp4"
        out_png = self.tmp / "demo_4k.png"
        out_webp = self.tmp / "demo_4k.webp"

        rc = cli_main(
            [
                str(demo_mp4),
                "-o",
                str(out_mp4),
                "--preset",
                "katana-accent",
                "--resolution",
                "4k",
                "--device",
                "auto",
                "--codec",
                "auto",
                "--png",
                "--webp",
            ]
        )
        self.assertEqual(rc, 0)
        self.assertTrue(out_mp4.is_file())
        self.assertTrue(out_png.is_file())
        self.assertTrue(out_webp.is_file())

        out_info = probe_video_info(out_mp4)
        self.assertEqual((out_info["width"], out_info["height"]), (3840, 2160))
        self.assertGreaterEqual(out_info["frame_count"], 28)

        png_img = cv2.imread(str(out_png))
        self.assertEqual(png_img.shape, (2160, 3840, 3))

    def test_fps_resampling_and_bitrate_cap(self) -> None:
        demo_mp4 = self.tmp / "src_30fps.mp4"
        generate_demo_wallpaper(demo_mp4, seconds=2.0, fps=30)

        out_mp4 = self.tmp / "compact_15fps_1080p.mp4"
        cfg = RenderConfig.from_preset(
            "katana-accent",
            resolution="1080p",
            fps=15.0,
            crf=26,
            max_bitrate="8M",
        )
        res = convert_video(demo_mp4, out_mp4, cfg)
        self.assertTrue(out_mp4.is_file())
        self.assertEqual(res["resolution"], [1920, 1080])
        self.assertEqual(res["fps"], 15.0)
        # 2.0s at 15fps -> ~30 frames (preserving original 2s duration)
        self.assertGreaterEqual(res["frames"], 28)
        self.assertLessEqual(res["frames"], 32)
        out_info = probe_video_info(out_mp4)
        self.assertEqual((out_info["width"], out_info["height"]), (1920, 1080))
        self.assertAlmostEqual(out_info["fps"], 15.0, delta=0.5)
        self.assertLess(res["file_size_mb"], 3.0)

    def test_8k_png_only_mode(self) -> None:
        demo_mp4 = self.tmp / "demo_src.mp4"
        generate_demo_wallpaper(demo_mp4, seconds=0.4, fps=15)

        # 1. Direct convert_video with 8k must raise ValueError (PNG-only)
        with self.assertRaises(ValueError):
            convert_video(
                demo_mp4,
                self.tmp / "bad.mp4",
                RenderConfig.from_preset("katana-accent", resolution="8k"),
            )

        # 2. CLI --resolution 8k on a video outputs PNG only (no MP4)
        out_png = self.tmp / "demo_8k.png"
        rc = cli_main(
            [
                str(demo_mp4),
                "-o",
                str(out_png),
                "--preset",
                "katana-accent",
                "--resolution",
                "8k",
                "--frame",
                "2",
            ]
        )
        self.assertEqual(rc, 0)
        self.assertTrue(out_png.is_file())
        self.assertFalse(out_png.with_suffix(".mp4").exists())
        img_8k = cv2.imread(str(out_png))
        self.assertEqual(img_8k.shape, (4320, 7680, 3))

        # 3. Video render at 1080p + separate 8K PNG still
        out_mp4 = self.tmp / "vid_1080p.mp4"
        still_8k = self.tmp / "vid_still_8k.png"
        res = convert_video(
            demo_mp4,
            out_mp4,
            RenderConfig.from_preset("vivid-color", resolution="1080p", crf=24),
            output_png=still_8k,
            png_resolution="8k",
        )
        self.assertTrue(out_mp4.is_file())
        self.assertTrue(still_8k.is_file())
        self.assertEqual(res["resolution"], [1920, 1080])
        self.assertEqual(cv2.imread(str(still_8k)).shape, (4320, 7680, 3))


if __name__ == "__main__":
    unittest.main()
