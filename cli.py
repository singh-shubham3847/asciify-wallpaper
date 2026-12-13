"""CLI for converting live wallpapers (MP4/WEBM/GIF/WebP) or images into 4K ASCII art."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from engine import (
    PRESETS,
    RAMPS,
    RenderConfig,
    convert_image,
    convert_video,
    probe_video_info,
)


def _format_progress(done: int, total: int, elapsed: float) -> str:
    pct = (done / max(total, 1)) * 100.0
    fps = done / max(elapsed, 1e-6)
    eta = (total - done) / max(fps, 1e-6) if total > done else 0.0
    bar_w = 24
    filled = int(round(bar_w * min(1.0, done / max(total, 1))))
    bar = "#" * filled + "-" * (bar_w - filled)
    return f"\r[{bar}] {pct:5.1f}% ({done}/{total} frames | {fps:4.1f} fps | ETA {eta:4.1f}s)"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Convert any live wallpaper or image into 4K ASCII art video + PNG.",
    )
    p.add_argument("input", help="Input video (.mp4, .mkv, .webm, .mov, .gif, .webp) or image")
    p.add_argument(
        "-o",
        "--output",
        help="Output .mp4 path (or .png for still images). Defaults to <stem>-ascii-4k.mp4",
    )
    p.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        default="vivid-color",
        help="Visual style preset (default: vivid-color)",
    )
    p.add_argument(
        "--resolution",
        default="4k",
        help="Target resolution: 4k, 1440p, 1080p, 720p, 4k-vertical, source, or WxH",
    )
    p.add_argument(
        "--fit",
        choices=["cover", "contain", "stretch"],
        default="cover",
        help="Aspect ratio fit mode (default: cover)",
    )
    p.add_argument(
        "--color-mode",
        choices=["color", "mono", "accent", "duotone"],
        default=None,
        help="Override preset color mode",
    )
    p.add_argument(
        "--ramp",
        default=None,
        help=f"Ramp name ({', '.join(RAMPS.keys())}) or custom character string",
    )
    p.add_argument("--cell-height", type=int, default=None, help="Glyph cell height in pixels (e.g. 12..24)")
    p.add_argument("--contrast", type=float, default=None, help="Contrast multiplier (e.g. 1.25)")
    p.add_argument("--gamma", type=float, default=None, help="Luminance gamma (e.g. 0.9)")
    p.add_argument("--brightness", type=float, default=None, help="Brightness multiplier")
    p.add_argument("--saturation", type=float, default=None, help="Color saturation boost")
    p.add_argument("--black-cutoff", type=float, default=None, help="Black floor threshold 0..0.9")
    p.add_argument("--color-floor", type=float, default=None, help="Min brightness for colored glyphs 0..1")
    p.add_argument("--edge-boost", type=float, default=None, help="Edge sharpness boost 0..1")
    p.add_argument("--edge-glyphs", action="store_true", help="Use directional | - / \\ glyphs on strong edges")
    p.add_argument("--glow", type=float, default=None, help="Subtle phosphor bloom intensity 0..1")
    p.add_argument("--temporal-blend", type=float, default=None, help="Inter-frame smoothing 0..0.8")
    p.add_argument("--fps", type=float, default=None, help="Target output framerate (e.g. 24, 30, 60; default: match source)")
    p.add_argument("--crf", type=int, default=23, help="Quality CRF/CQ (lower = higher quality & larger file, default 23)")
    p.add_argument(
        "--max-bitrate",
        default=None,
        help="Optional max video bitrate cap to control file size (e.g. 20M, 12M, 6M)",
    )
    p.add_argument(
        "--device",
        choices=["auto", "gpu", "cpu"],
        default="auto",
        help="Render backend: auto (RTX GPU if available), gpu, or cpu",
    )
    p.add_argument(
        "--codec",
        choices=["auto", "h264_nvenc", "hevc_nvenc", "libx264", "libx265"],
        default="auto",
        help="Video encoder: auto (NVENC if available), h264_nvenc, hevc_nvenc, libx264, libx265",
    )
    p.add_argument("--max-duration", type=float, default=None, help="Limit output duration in seconds")
    p.add_argument("--keep-audio", action="store_true", help="Preserve audio track from input video")
    p.add_argument("--png", action="store_true", help="Also export a 4K PNG still wallpaper alongside MP4")
    p.add_argument("--webp", action="store_true", help="Also export an animated WebP preview alongside MP4")
    p.add_argument("--font", default=None, help="Path to custom monospace .ttf/.otf font")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    inp = Path(args.input)
    if not inp.exists():
        print(f"Error: input file not found: {inp}", file=sys.stderr)
        return 1

    overrides = {
        "resolution": args.resolution,
        "fit_mode": args.fit,
        "color_mode": args.color_mode,
        "ramp": args.ramp,
        "cell_height": args.cell_height,
        "contrast": args.contrast,
        "gamma": args.gamma,
        "brightness": args.brightness,
        "saturation": args.saturation,
        "black_cutoff": args.black_cutoff,
        "color_floor": args.color_floor,
        "edge_boost": args.edge_boost,
        "edge_glyphs": True if args.edge_glyphs else None,
        "glow": args.glow,
        "temporal_blend": args.temporal_blend,
        "fps": args.fps,
        "crf": args.crf,
        "max_bitrate": args.max_bitrate,
        "device": args.device,
        "codec": args.codec,
        "max_duration": args.max_duration,
        "keep_audio": args.keep_audio,
        "font_path": args.font,
    }
    cfg = RenderConfig.from_preset(args.preset, **overrides)

    info = probe_video_info(inp)
    res_tag = args.resolution.lower().replace("x", "-")

    if info["is_image"]:
        out_png = Path(args.output) if args.output else inp.with_name(f"{inp.stem}-ascii-{res_tag}.png")
        print(f"Rendering image -> {out_png} ({args.preset}, {args.resolution})...")
        result = convert_image(inp, out_png, cfg)
        print(
            f"Done in {result['elapsed_sec']}s | {result['resolution'][0]}x{result['resolution'][1]} "
            f"({result['grid'][0]}x{result['grid'][1]} chars) -> {result['output_png']}"
        )
        return 0

    out_mp4 = Path(args.output) if args.output else inp.with_name(f"{inp.stem}-ascii-{res_tag}.mp4")
    out_png = out_mp4.with_suffix(".png") if args.png else None
    out_webp = out_mp4.with_suffix(".webp") if args.webp else None

    print(
        f"Converting {inp.name} ({info['width']}x{info['height']} @ {info['fps']:.1f}fps, "
        f"{info['frame_count']} frames) -> {out_mp4.name} [{args.preset}, {args.resolution}]"
    )

    def on_progress(done: int, total: int, elapsed: float) -> None:
        sys.stdout.write(_format_progress(done, total, elapsed))
        sys.stdout.flush()

    result = convert_video(
        inp,
        out_mp4,
        cfg,
        output_png=out_png,
        output_webp=out_webp,
        progress_cb=on_progress,
    )
    sys.stdout.write("\n")
    print(
        f"Done in {result['elapsed_sec']}s ({result['render_fps']} fps) | "
        f"{result['resolution'][0]}x{result['resolution'][1]} @ {result['fps']}fps | "
        f"{result['file_size_mb']} MB | "
        f"{result.get('device', 'CPU')} + {result.get('codec', 'libx264')}"
    )
    print(f"  MP4 : {result['output_mp4']}")
    if result.get("output_png"):
        print(f"  PNG : {result['output_png']}")
    if result.get("output_webp"):
        print(f"  WebP: {result['output_webp']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
