"""Vectorized ASCII art rendering engine for 4K animated wallpapers & stills.

Produces crisp, frame-by-frame glyph-rendered ASCII art on pure black (#000000)
inspired by asciilicious, using a pre-rasterized monospace glyph atlas and
NumPy tile assembly + FFmpeg streaming pipe for high-throughput 4K encoding.
"""

from __future__ import annotations

import os
os.environ.setdefault("SHIM_MCCOMPAT", "0x800000001")

import math
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Classic and curated ASCII character ramps (darkest -> brightest before calibration)
RAMPS: dict[str, str] = {
    "asciilicious": " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$",
    "detailed": " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$",
    "classic": " .:-=+*#%@",
    "dense": " .,:;+*?%S#@",
    "blocks": " ░▒▓█",
    "cyber": " .:-=+*#%&$@01[]{}<>|/\\",
}

PRESETS: dict[str, dict] = {
    "vivid-color": {
        "color_mode": "color",
        "ramp": "asciilicious",
        "cell_height": 16,
        "contrast": 1.25,
        "gamma": 0.92,
        "brightness": 1.08,
        "saturation": 1.35,
        "black_cutoff": 0.06,
        "color_floor": 0.35,
        "edge_boost": 0.35,
        "edge_glyphs": False,
        "glow": 0.0,
    },
    "katana-mono": {
        "color_mode": "mono",
        "ramp": "asciilicious",
        "cell_height": 14,
        "contrast": 1.45,
        "gamma": 0.88,
        "brightness": 1.15,
        "saturation": 1.0,
        "black_cutoff": 0.10,
        "color_floor": 0.15,
        "edge_boost": 0.55,
        "edge_glyphs": False,
        "glow": 0.0,
    },
    "katana-accent": {
        "color_mode": "accent",
        "ramp": "asciilicious",
        "cell_height": 14,
        "contrast": 1.35,
        "gamma": 0.90,
        "brightness": 1.12,
        "saturation": 1.45,
        "black_cutoff": 0.08,
        "color_floor": 0.30,
        "accent_threshold": 0.28,
        "edge_boost": 0.45,
        "edge_glyphs": False,
        "glow": 0.18,
    },
    "matrix": {
        "color_mode": "duotone",
        "duotone_dark": [0, 55, 18],
        "duotone_bright": [125, 255, 165],
        "ramp": "cyber",
        "cell_height": 16,
        "contrast": 1.35,
        "gamma": 0.92,
        "brightness": 1.10,
        "black_cutoff": 0.07,
        "color_floor": 0.28,
        "edge_boost": 0.40,
        "glow": 0.25,
    },
    "amber-crt": {
        "color_mode": "duotone",
        "duotone_dark": [95, 35, 0],
        "duotone_bright": [255, 185, 60],
        "ramp": "asciilicious",
        "cell_height": 16,
        "contrast": 1.30,
        "gamma": 0.95,
        "brightness": 1.10,
        "black_cutoff": 0.07,
        "color_floor": 0.30,
        "edge_boost": 0.35,
        "glow": 0.20,
    },
    "cyber-neon": {
        "color_mode": "duotone",
        "duotone_dark": [90, 20, 175],
        "duotone_bright": [0, 245, 255],
        "ramp": "asciilicious",
        "cell_height": 15,
        "contrast": 1.35,
        "gamma": 0.90,
        "brightness": 1.12,
        "black_cutoff": 0.07,
        "color_floor": 0.35,
        "edge_boost": 0.45,
        "glow": 0.28,
    },
}

RESOLUTIONS: dict[str, tuple[int, int]] = {
    "8k": (7680, 4320),
    "4k": (3840, 2160),
    "1440p": (2560, 1440),
    "1080p": (1920, 1080),
    "720p": (1280, 720),
    "8k-vertical": (4320, 7680),
    "4k-vertical": (2160, 3840),
    "1080p-vertical": (1080, 1920),
}

PNG_ONLY_RESOLUTIONS = {"8k", "8k-vertical"}


def is_png_only_resolution(spec: str, source_size: tuple[int, int] = (3840, 2160)) -> bool:
    """Return True for resolutions above 4K (8K), which are supported for PNG stills only."""
    key = spec.strip().lower()
    if key in PNG_ONLY_RESOLUTIONS:
        return True
    w, h = parse_resolution(spec, source_size)
    return max(w, h) > 4096

DEFAULT_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\consolab.ttf",
    r"C:\Windows\Fonts\consola.ttf",
    r"C:\Windows\Fonts\lucon.ttf",
    r"C:\Windows\Fonts\courbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    "/System/Library/Fonts/Menlo.ttc",
]


def find_monospace_font(font_path: Optional[str] = None) -> Optional[str]:
    """Return the first existing monospace TrueType font path."""
    if font_path and os.path.isfile(font_path):
        return font_path
    for candidate in DEFAULT_FONT_CANDIDATES:
        if os.path.isfile(candidate):
            return candidate
    return None


@dataclass
class RenderConfig:
    """Configuration for ASCII wallpaper rendering."""

    resolution: str = "4k"  # '4k', '1440p', '1080p', '720p', 'source', or 'WxH'
    fit_mode: str = "cover"  # 'cover' (fill frame), 'contain' (letterbox), 'stretch'
    cell_height: int = 16
    ramp: str = "asciilicious"
    calibrate_ramp: bool = True
    color_mode: str = "color"  # 'color', 'mono', 'accent', 'duotone'
    contrast: float = 1.25
    gamma: float = 0.92
    brightness: float = 1.08
    saturation: float = 1.35
    black_cutoff: float = 0.06
    color_floor: float = 0.35
    accent_threshold: float = 0.28
    duotone_dark: list[int] = field(default_factory=lambda: [0, 60, 120])
    duotone_bright: list[int] = field(default_factory=lambda: [0, 245, 255])
    edge_boost: float = 0.35
    edge_glyphs: bool = False
    edge_threshold: float = 0.28
    glow: float = 0.0
    temporal_blend: float = 0.18  # Reduces inter-frame compression shimmer in video
    invert: bool = False
    font_path: Optional[str] = None
    fps: Optional[float] = None  # None = preserve source fps
    crf: int = 23
    max_bitrate: Optional[str] = None  # e.g. '25M', '15M', '8M'
    codec: str = "auto"  # 'auto', 'h264_nvenc', 'hevc_nvenc', 'libx264', 'libx265'
    device: str = "auto"  # 'auto', 'gpu', 'cpu'
    preset_name: Optional[str] = None
    keep_audio: bool = False
    max_duration: Optional[float] = None

    @classmethod
    def from_preset(cls, preset: str, **overrides) -> "RenderConfig":
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Available: {', '.join(PRESETS)}")
        data = dict(PRESETS[preset])
        data["preset_name"] = preset
        data.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)


def parse_resolution(spec: str, source_size: tuple[int, int]) -> tuple[int, int]:
    """Resolve resolution spec ('4k', 'source', '3840x2160') into even (width, height)."""
    key = spec.strip().lower()
    if key == "source":
        w, h = source_size
    elif key in RESOLUTIONS:
        w, h = RESOLUTIONS[key]
    elif "x" in key:
        parts = key.split("x", 1)
        w, h = int(parts[0]), int(parts[1])
    else:
        raise ValueError(f"Invalid resolution '{spec}'")
    # H.264 / yuv420p requires even dimensions
    w = max(64, w - (w % 2))
    h = max(64, h - (h % 2))
    return w, h


class GlyphAtlas:
    """Pre-rasterized monospace glyph atlas for fast vectorized frame assembly."""

    def __init__(
        self,
        chars: str,
        cell_height: int,
        font_path: Optional[str] = None,
        calibrate: bool = True,
    ) -> None:
        self.cell_height = max(6, int(cell_height))
        resolved_font = find_monospace_font(font_path)
        self.font_path = resolved_font

        # Pick font size & cell width so glyphs fill the cell cleanly without clipping
        font_size = max(6, int(round(self.cell_height * 0.92)))
        if resolved_font:
            font = ImageFont.truetype(resolved_font, font_size)
            bbox = font.getbbox("M")
            advance = font.getlength("M")
            self.cell_width = max(4, int(round(max(advance, self.cell_height * 0.56))))
            ascent, descent = font.getmetrics()
            # Center vertically within cell_height
            total_h = ascent + descent
            y_offset = (self.cell_height - total_h) // 2
        else:
            font = ImageFont.load_default()
            self.cell_width = max(4, int(round(self.cell_height * 0.56)))
            y_offset = 0

        # Deduplicate while preserving order; ensure leading space is index 0
        unique_chars: list[str] = [" "]
        seen = {" "}
        for ch in chars:
            if ch not in seen:
                seen.add(ch)
                unique_chars.append(ch)

        masks: list[np.ndarray] = []
        densities: list[float] = []
        for ch in unique_chars:
            img = Image.new("L", (self.cell_width, self.cell_height), 0)
            if ch != " ":
                draw = ImageDraw.Draw(img)
                if resolved_font:
                    bbox = draw.textbbox((0, 0), ch, font=font)
                    gw = bbox[2] - bbox[0]
                    x_pos = (self.cell_width - gw) / 2 - bbox[0]
                    draw.text((x_pos, y_offset), ch, fill=255, font=font)
                else:
                    draw.text((0, 0), ch, fill=255, font=font)
            arr = np.asarray(img, dtype=np.uint8)
            masks.append(arr)
            densities.append(float(arr.mean()))

        if calibrate and len(unique_chars) > 2:
            # Keep space at index 0; sort remaining characters by measured ink density
            order = [0] + sorted(range(1, len(unique_chars)), key=lambda i: densities[i])
            unique_chars = [unique_chars[i] for i in order]
            masks = [masks[i] for i in order]

        self.chars = "".join(unique_chars)
        # Shape: (N, cell_height, cell_width) uint8 in [0..255]
        self.masks = np.stack(masks, axis=0)
        self.num_glyphs = len(unique_chars)

        # Pre-cache directional edge glyphs for optional edge-aware mode
        self.edge_indices: dict[str, int] = {}
        for sym in ("|", "-", "/", "\\"):
            if sym in unique_chars:
                self.edge_indices[sym] = unique_chars.index(sym)
            else:
                # Append missing directional glyph to atlas (only used for edges)
                img = Image.new("L", (self.cell_width, self.cell_height), 0)
                draw = ImageDraw.Draw(img)
                if resolved_font:
                    bbox = draw.textbbox((0, 0), sym, font=font)
                    gw = bbox[2] - bbox[0]
                    x_pos = (self.cell_width - gw) / 2 - bbox[0]
                    draw.text((x_pos, y_offset), sym, fill=255, font=font)
                else:
                    draw.text((0, 0), sym, fill=255, font=font)
                arr = np.asarray(img, dtype=np.uint8)[None, ...]
                self.edge_indices[sym] = self.masks.shape[0]
                self.masks = np.concatenate([self.masks, arr], axis=0)


def fit_frame(
    frame_bgr: np.ndarray, target_w: int, target_h: int, fit_mode: str = "cover"
) -> np.ndarray:
    """Resize/crop/letterbox frame_bgr to exact (target_w, target_h)."""
    sh, sw = frame_bgr.shape[:2]
    if sw == target_w and sh == target_h:
        return frame_bgr

    if fit_mode == "stretch":
        interp = cv2.INTER_AREA if (sw > target_w or sh > target_h) else cv2.INTER_CUBIC
        return cv2.resize(frame_bgr, (target_w, target_h), interpolation=interp)

    if fit_mode == "contain":
        scale = min(target_w / sw, target_h / sh)
        nw = max(1, int(round(sw * scale)))
        nh = max(1, int(round(sh * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=interp)
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        x0 = (target_w - nw) // 2
        y0 = (target_h - nh) // 2
        canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
        return canvas

    # Default: 'cover' (aspect-preserving center crop)
    scale = max(target_w / sw, target_h / sh)
    nw = max(target_w, int(math.ceil(sw * scale)))
    nh = max(target_h, int(math.ceil(sh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(frame_bgr, (nw, nh), interpolation=interp)
    x0 = (nw - target_w) // 2
    y0 = (nh - target_h) // 2
    return resized[y0 : y0 + target_h, x0 : x0 + target_w]


class AsciiRenderer:
    """Stateful frame-by-frame ASCII renderer with temporal smoothing."""

    def __init__(self, config: RenderConfig, target_size: tuple[int, int]) -> None:
        self.config = config
        self.target_w, self.target_h = target_size

        ramp_str = RAMPS.get(config.ramp, config.ramp)
        if not ramp_str:
            ramp_str = RAMPS["asciilicious"]

        self.atlas = GlyphAtlas(
            chars=ramp_str,
            cell_height=config.cell_height,
            font_path=config.font_path,
            calibrate=config.calibrate_ramp,
        )

        self.cols = max(8, self.target_w // self.atlas.cell_width)
        self.rows = max(8, self.target_h // self.atlas.cell_height)
        self.grid_w = self.cols * self.atlas.cell_width
        self.grid_h = self.rows * self.atlas.cell_height
        self.pad_x = (self.target_w - self.grid_w) // 2
        self.pad_y = (self.target_h - self.grid_h) // 2

        self._prev_grid: Optional[np.ndarray] = None

    def reset_temporal(self) -> None:
        self._prev_grid = None

    def render_frame(self, frame_bgr: np.ndarray, use_temporal: bool = True) -> np.ndarray:
        """Convert a single BGR frame into a pure-black RGB/BGR ASCII frame (BGR uint8)."""
        cfg = self.config
        fitted = fit_frame(frame_bgr, self.target_w, self.target_h, cfg.fit_mode)

        # Downsample onto the exact character cell grid using area averaging
        cell_bgr = cv2.resize(
            fitted, (self.cols, self.rows), interpolation=cv2.INTER_AREA
        ).astype(np.float32) / 255.0

        # Temporal smoothing reduces MPEG compression shimmer between adjacent frames
        if use_temporal and cfg.temporal_blend > 0.0 and self._prev_grid is not None:
            alpha = 1.0 - min(0.85, max(0.0, cfg.temporal_blend))
            cell_bgr = alpha * cell_bgr + (1.0 - alpha) * self._prev_grid
        if use_temporal:
            self._prev_grid = cell_bgr.copy()

        b = cell_bgr[..., 0]
        g = cell_bgr[..., 1]
        r = cell_bgr[..., 2]
        # Rec. 709 perceived luminance
        luma = 0.2126 * r + 0.7152 * g + 0.0722 * b

        if cfg.invert:
            luma = 1.0 - luma

        # Contrast around midpoint 0.5, brightness, and gamma
        luma = (luma - 0.5) * cfg.contrast + 0.5
        luma = np.clip(luma * cfg.brightness, 0.0, 1.0)
        if cfg.gamma != 1.0:
            luma = np.power(luma, cfg.gamma)

        # Optional edge detection at cell grid resolution for razor-sharp silhouettes
        edge_mag = None
        edge_gx = None
        edge_gy = None
        if cfg.edge_boost > 0.0 or cfg.edge_glyphs:
            edge_gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
            edge_gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
            edge_mag = np.hypot(edge_gx, edge_gy) * 0.5
            if cfg.edge_boost > 0.0:
                luma = np.clip(luma + cfg.edge_boost * edge_mag, 0.0, 1.0)

        # Apply black cutoff so dark areas stay pure #000000 space
        cutoff = max(0.0, min(0.95, cfg.black_cutoff))
        active_mask = luma > cutoff
        norm_luma = np.zeros_like(luma)
        if cutoff < 1.0:
            norm_luma[active_mask] = (luma[active_mask] - cutoff) / (1.0 - cutoff)

        # Map [0, 1] -> glyph index [0 .. num_glyphs - 1]
        max_idx = self.atlas.num_glyphs - 1
        glyph_idx = np.round(norm_luma * max_idx).astype(np.int32)
        glyph_idx[~active_mask] = 0

        # Optional directional edge characters ('|', '-', '/', '\')
        if cfg.edge_glyphs and edge_mag is not None and edge_gx is not None and edge_gy is not None:
            strong = active_mask & (edge_mag >= cfg.edge_threshold)
            if np.any(strong):
                angle = np.arctan2(edge_gy, edge_gx)  # [-pi, pi]
                # Tangent direction along edge is perpendicular to gradient
                tan_deg = (np.degrees(angle) + 90.0) % 180.0
                ei = self.atlas.edge_indices
                edge_char = np.full_like(glyph_idx, ei["-"])
                edge_char[(tan_deg >= 22.5) & (tan_deg < 67.5)] = ei["/"]
                edge_char[(tan_deg >= 67.5) & (tan_deg < 112.5)] = ei["|"]
                edge_char[(tan_deg >= 112.5) & (tan_deg < 157.5)] = ei["\\"]
                glyph_idx[strong] = edge_char[strong]

        # Compute per-cell BGR color in [0..255]
        cell_color_bgr = self._compute_cell_colors(cell_bgr, norm_luma, active_mask)

        # Vectorized tile assembly:
        # masks[glyph_idx] -> (rows, cols, cell_h, cell_w)
        cell_masks = self.atlas.masks[glyph_idx]  # uint8
        # Multiply uint16: (rows, cols, cell_h, cell_w, 1) * (rows, cols, 1, 1, 3) -> >> 8
        rendered_grid = (
            (cell_masks[..., None].astype(np.uint16) * cell_color_bgr[:, :, None, None, :].astype(np.uint16))
            >> 8
        ).astype(np.uint8)
        # Rearrange (rows, cols, cell_h, cell_w, 3) -> (rows * cell_h, cols * cell_w, 3)
        rendered = rendered_grid.transpose(0, 2, 1, 3, 4).reshape(self.grid_h, self.grid_w, 3)

        if self.grid_w == self.target_w and self.grid_h == self.target_h:
            canvas = rendered
        else:
            canvas = np.zeros((self.target_h, self.target_w, 3), dtype=np.uint8)
            canvas[
                self.pad_y : self.pad_y + self.grid_h,
                self.pad_x : self.pad_x + self.grid_w,
            ] = rendered

        if cfg.glow > 0.0:
            small_w = max(64, self.target_w // 4)
            small_h = max(64, self.target_h // 4)
            blur = cv2.resize(canvas, (small_w, small_h), interpolation=cv2.INTER_AREA)
            blur = cv2.GaussianBlur(blur, (0, 0), sigmaX=6.0, sigmaY=6.0)
            blur = cv2.resize(blur, (self.target_w, self.target_h), interpolation=cv2.INTER_LINEAR)
            canvas = cv2.addWeighted(canvas, 1.0, blur, float(cfg.glow), 0.0)

        return canvas

    def _compute_cell_colors(
        self,
        cell_bgr: np.ndarray,
        norm_luma: np.ndarray,
        active_mask: np.ndarray,
    ) -> np.ndarray:
        cfg = self.config
        rows, cols = norm_luma.shape
        out = np.zeros((rows, cols, 3), dtype=np.float32)

        if cfg.color_mode == "mono":
            # Crisp bright monochrome characters where glyph density carries shading
            val = cfg.color_floor + (1.0 - cfg.color_floor) * np.power(norm_luma, 0.55)
            val[~active_mask] = 0.0
            out[..., 0] = val
            out[..., 1] = val
            out[..., 2] = val
            return np.clip(out * 255.0, 0, 255).astype(np.uint8)

        if cfg.color_mode == "duotone":
            # Blend duotone_dark -> duotone_bright (RGB -> BGR)
            c0 = np.array(cfg.duotone_dark[::-1], dtype=np.float32) / 255.0
            c1 = np.array(cfg.duotone_bright[::-1], dtype=np.float32) / 255.0
            t = np.power(norm_luma, 0.75)[..., None]
            bright_scale = (cfg.color_floor + (1.0 - cfg.color_floor) * norm_luma)[..., None]
            out = (c0 + (c1 - c0) * t) * bright_scale
            out[~active_mask] = 0.0
            return np.clip(out * 255.0, 0, 255).astype(np.uint8)

        # Full color or selective accent color
        # Normalize chroma so dark saturated pixels don't disappear inside small glyphs
        max_c = np.max(cell_bgr, axis=2, keepdims=True)
        min_c = np.min(cell_bgr, axis=2, keepdims=True)
        chroma = max_c - min_c
        sat = np.where(max_c > 1e-4, chroma / np.maximum(max_c, 1e-4), 0.0)

        # Boost saturation relative to cell mean
        gray_cell = np.mean(cell_bgr, axis=2, keepdims=True)
        boosted = gray_cell + (cell_bgr - gray_cell) * cfg.saturation
        boosted = np.clip(boosted, 0.0, 1.0)
        b_max = np.maximum(np.max(boosted, axis=2, keepdims=True), 1e-4)
        pure_hue_bgr = boosted / b_max

        # Readable luminance floor so dark red/blue shades remain crisp on #000000
        lum_scale = (cfg.color_floor + (1.0 - cfg.color_floor) * np.power(norm_luma, 0.65))[..., None]
        colored = pure_hue_bgr * lum_scale

        if cfg.color_mode == "accent":
            # Keep vivid color where saturation >= threshold; neutral areas stay crisp white/gray
            mono_val = (0.25 + 0.75 * np.power(norm_luma, 0.60))[..., None]
            mono_bgr = np.repeat(mono_val, 3, axis=2)
            # Smooth transition around accent_threshold
            sat_2d = sat[..., 0]
            t = np.clip((sat_2d - cfg.accent_threshold) / 0.12, 0.0, 1.0)[..., None]
            out = mono_bgr * (1.0 - t) + colored * t
        else:
            out = colored

        out[~active_mask] = 0.0
        return np.clip(out * 255.0, 0, 255).astype(np.uint8)


_CAPS_CACHE: Optional[dict] = None


def _probe_ffmpeg_encoder(ffmpeg_bin: str, encoder: str) -> bool:
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=640x360:d=0.1",
            "-c:v",
            encoder,
            "-f",
            "null",
            "-",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc.returncode == 0


def detect_capabilities() -> dict:
    """Detect GPU shader rendering and FFmpeg NVENC hardware encoding capabilities."""
    global _CAPS_CACHE
    if _CAPS_CACHE is not None:
        return _CAPS_CACHE

    gpu_ok = False
    gpu_name = "CPU"
    try:
        from gpu_renderer import is_gpu_available

        gpu_ok, gpu_name = is_gpu_available()
    except Exception as exc:
        gpu_name = f"CPU ({exc})"

    ffmpeg_bin = shutil.which("ffmpeg")
    nvenc_h264 = bool(ffmpeg_bin and _probe_ffmpeg_encoder(ffmpeg_bin, "h264_nvenc"))
    nvenc_hevc = bool(ffmpeg_bin and _probe_ffmpeg_encoder(ffmpeg_bin, "hevc_nvenc"))

    _CAPS_CACHE = {
        "gpu_available": gpu_ok,
        "gpu_name": gpu_name if gpu_ok else None,
        "nvenc_h264": nvenc_h264,
        "nvenc_hevc": nvenc_hevc,
    }
    return _CAPS_CACHE


def resolve_codec(requested: str) -> str:
    """Resolve 'auto' to h264_nvenc when available, else libx264."""
    if requested and requested != "auto":
        return requested
    caps = detect_capabilities()
    return "h264_nvenc" if caps["nvenc_h264"] else "libx264"


def create_renderer(config: RenderConfig, target_size: tuple[int, int]):
    """Instantiate GPU (RTX ModernGL) or CPU (NumPy) renderer according to config.device."""
    dev = (config.device or "auto").lower()
    if dev in ("auto", "gpu"):
        try:
            from gpu_renderer import GpuAsciiRenderer

            return GpuAsciiRenderer(config, target_size)
        except Exception:
            if dev == "gpu":
                raise
    return AsciiRenderer(config, target_size)


def convert_image(
    input_path: str | Path,
    output_png: str | Path,
    config: RenderConfig,
) -> dict:
    """Render an image file to an ASCII art PNG at the configured resolution."""
    t0 = time.perf_counter()
    img = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if img is None:
        # Pillow fallback for webp/heic/etc.
        pil_img = Image.open(str(input_path)).convert("RGB")
        img = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)

    sh, sw = img.shape[:2]
    tw, th = parse_resolution(config.resolution, (sw, sh))
    renderer = create_renderer(config, (tw, th))
    try:
        out = renderer.render_frame(img, use_temporal=False)
        cols, rows = renderer.cols, renderer.rows
        device_used = getattr(renderer, "gpu_name", "CPU")
    finally:
        if hasattr(renderer, "close"):
            renderer.close()

    output_png = Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_png), out)

    elapsed = time.perf_counter() - t0
    png_size_mb = round(output_png.stat().st_size / (1024 * 1024), 2) if output_png.exists() else 0.0
    return {
        "input": str(input_path),
        "output_png": str(output_png),
        "resolution": [tw, th],
        "grid": [cols, rows],
        "device": device_used,
        "file_size_mb": png_size_mb,
        "elapsed_sec": round(elapsed, 3),
    }


def read_frame_at(
    input_path: str | Path, frame_index: Optional[int] = None, still_fraction: float = 0.25
) -> tuple[np.ndarray, int, dict]:
    """Read a single BGR frame from an image, GIF, WebP, or video."""
    info = probe_video_info(input_path)
    path = Path(input_path)
    if info["is_image"]:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            pil_img = Image.open(str(path)).convert("RGB")
            img = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
        return img, 0, info

    total = max(1, info["frame_count"])
    idx = (
        max(0, min(total - 1, int(frame_index)))
        if frame_index is not None
        else max(0, min(total - 1, int(round(total * still_fraction))))
    )
    ext = path.suffix.lower()
    if ext in (".webp", ".gif"):
        pil = Image.open(str(path))
        pil.seek(idx)
        frame = cv2.cvtColor(np.asarray(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
        return frame, idx, info

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError(f"Could not read frame {idx} from {path}")
        return frame, idx, info
    finally:
        cap.release()


def render_still_frame_png(
    input_path: str | Path,
    output_png: str | Path,
    config: RenderConfig,
    frame_index: Optional[int] = None,
    still_fraction: float = 0.25,
) -> dict:
    """Render a single still frame (up to 8K) from a video, GIF, WebP, or image as PNG only."""
    t0 = time.perf_counter()
    frame_bgr, used_idx, info = read_frame_at(input_path, frame_index, still_fraction)
    sh, sw = frame_bgr.shape[:2]
    tw, th = parse_resolution(config.resolution, (sw, sh))

    renderer = create_renderer(config, (tw, th))
    try:
        out = renderer.render_frame(frame_bgr, use_temporal=False)
        cols, rows = renderer.cols, renderer.rows
        device_used = getattr(renderer, "gpu_name", "CPU")
    finally:
        if hasattr(renderer, "close"):
            renderer.close()

    output_png = Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_png), out)

    elapsed = time.perf_counter() - t0
    png_size_mb = round(output_png.stat().st_size / (1024 * 1024), 2) if output_png.exists() else 0.0
    return {
        "input": str(input_path),
        "output_png": str(output_png),
        "resolution": [tw, th],
        "grid": [cols, rows],
        "frame_index": used_idx,
        "total_frames": info["frame_count"],
        "device": device_used,
        "file_size_mb": png_size_mb,
        "elapsed_sec": round(elapsed, 3),
        "png_only": True,
    }


def probe_video_info(input_path: str | Path) -> dict:
    """Inspect video/animated image metadata via OpenCV."""
    path = str(input_path)
    ext = Path(path).suffix.lower()
    if ext in (".png", ".jpg", ".jpeg", ".bmp"):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not open image: {path}")
        h, w = img.shape[:2]
        return {"width": w, "height": h, "fps": 30.0, "frame_count": 1, "is_image": True}

    if ext in (".webp", ".gif"):
        pil = Image.open(path)
        w, h = pil.size
        n_frames = int(getattr(pil, "n_frames", 1))
        dur_ms = pil.info.get("duration", 40) or 40
        fps = min(60.0, max(1.0, 1000.0 / float(dur_ms)))
        return {"width": w, "height": h, "fps": fps, "frame_count": n_frames, "is_image": n_frames <= 1}

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if frame_count <= 0:
        # Count frames for animated webp/gif if CAP_PROP_FRAME_COUNT isn't reported
        cap = cv2.VideoCapture(path)
        cnt = 0
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            cnt += 1
        cap.release()
        frame_count = max(1, cnt)
    return {
        "width": w,
        "height": h,
        "fps": fps if fps > 0 else 30.0,
        "frame_count": frame_count,
        "is_image": frame_count <= 1,
    }


def _iter_frames(input_path: str | Path):
    """Yield BGR uint8 frames from video, GIF, or animated WebP."""
    path = str(input_path)
    ext = Path(path).suffix.lower()
    if ext in (".webp", ".gif"):
        # Pillow handles animated WebP and GIF alpha/disposal reliably
        pil = Image.open(path)
        n_frames = getattr(pil, "n_frames", 1)
        for i in range(n_frames):
            pil.seek(i)
            rgb = pil.convert("RGB")
            yield cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
        return

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def _iter_frames_resampled(
    input_path: str | Path, src_fps: float, target_fps: float
):
    """Yield BGR frames resampled from src_fps to target_fps while preserving duration."""
    if src_fps <= 0 or target_fps <= 0 or abs(src_fps - target_fps) < 0.05:
        yield from _iter_frames(input_path)
        return

    out_idx = 0
    for in_idx, frame in enumerate(_iter_frames(input_path)):
        t_in = in_idx / src_fps
        while (out_idx / target_fps) <= t_in + 1e-6:
            yield frame
            out_idx += 1


def _parse_bitrate_bufsize(rate: str) -> tuple[str, str]:
    s = rate.strip().upper()
    if s.endswith("M"):
        val = max(1.0, float(s[:-1]))
        return f"{val:g}M", f"{val * 2:g}M"
    if s.endswith("K"):
        val = max(100.0, float(s[:-1]))
        return f"{val:g}K", f"{val * 2:g}K"
    return s, s


def convert_video(
    input_path: str | Path,
    output_mp4: str | Path,
    config: RenderConfig,
    output_png: Optional[str | Path] = None,
    output_webp: Optional[str | Path] = None,
    png_resolution: Optional[str] = None,
    still_frame_fraction: float = 0.25,
    progress_cb: Optional[Callable[[int, int, float], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> dict:
    """Convert any live wallpaper video/GIF/WebP into an ASCII MP4 (plus optional PNG & WebP)."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found in PATH")

    t0 = time.perf_counter()
    info = probe_video_info(input_path)
    sw, sh = info["width"], info["height"]
    if is_png_only_resolution(config.resolution, (sw, sh)):
        raise ValueError(
            f"Resolution '{config.resolution}' is PNG-only. Use render_still_frame_png() "
            "or choose 4k/1440p/1080p/720p for MP4 video."
        )
    src_fps = info["fps"]
    fps = float(config.fps) if (config.fps and config.fps > 0) else src_fps
    src_frames = info["frame_count"]
    total_frames = max(1, int(round((src_frames / max(src_fps, 1e-3)) * fps)))
    if config.max_duration and config.max_duration > 0:
        total_frames = min(total_frames, max(1, int(round(config.max_duration * fps))))

    tw, th = parse_resolution(config.resolution, (sw, sh))
    codec = resolve_codec(config.codec)
    renderer = create_renderer(config, (tw, th))
    is_gpu = hasattr(renderer, "render_frame_rgb_bytes")
    device_used = getattr(renderer, "gpu_name", "CPU")

    output_mp4 = Path(output_mp4)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    codec_args = ["-c:v", codec]
    if codec == "libx264":
        codec_args += ["-preset", "medium", "-crf", str(config.crf), "-tune", "animation"]
    elif codec == "libx265":
        codec_args += ["-preset", "medium", "-crf", str(config.crf)]
    elif codec in ("h264_nvenc", "hevc_nvenc"):
        codec_args += ["-preset", "p4", "-tune", "hq", "-rc", "vbr", "-cq", str(config.crf), "-b:v", "0"]

    if config.max_bitrate:
        maxrate, bufsize = _parse_bitrate_bufsize(config.max_bitrate)
        codec_args += ["-maxrate", maxrate, "-bufsize", bufsize]

    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24" if is_gpu else "bgr24",
        "-s",
        f"{tw}x{th}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
    ]
    if config.keep_audio and not info["is_image"]:
        cmd += ["-i", str(input_path), "-map", "0:v:0", "-map", "1:a?", "-c:a", "aac", "-shortest"]

    cmd += [
        *codec_args,
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    still_idx = max(0, min(total_frames - 1, int(round(total_frames * still_frame_fraction))))
    saved_still = False
    still_src_frame: Optional[np.ndarray] = None
    separate_png_res = bool(output_png and png_resolution and png_resolution != config.resolution)
    frames_written = 0

    try:
        for idx, frame in enumerate(_iter_frames_resampled(input_path, src_fps, fps)):
            if cancel_check and cancel_check():
                proc.terminate()
                raise InterruptedError("Render cancelled by user")
            if config.max_duration and idx >= total_frames:
                break

            if separate_png_res and still_src_frame is None and idx >= still_idx:
                still_src_frame = frame.copy()

            assert proc.stdin is not None
            if is_gpu:
                raw_rgb = renderer.render_frame_rgb_bytes(frame, use_temporal=True)
                proc.stdin.write(raw_rgb)
                if output_png and not separate_png_res and not saved_still and idx >= still_idx:
                    png_path = Path(output_png)
                    png_path.parent.mkdir(parents=True, exist_ok=True)
                    arr_rgb = np.frombuffer(raw_rgb, dtype=np.uint8).reshape(th, tw, 3)
                    cv2.imwrite(str(png_path), arr_rgb[:, :, ::-1])
                    saved_still = True
            else:
                ascii_frame = renderer.render_frame(frame, use_temporal=True)
                proc.stdin.write(ascii_frame.tobytes())
                if output_png and not separate_png_res and not saved_still and idx >= still_idx:
                    png_path = Path(output_png)
                    png_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(png_path), ascii_frame)
                    saved_still = True

            frames_written += 1

            if progress_cb:
                progress_cb(frames_written, max(total_frames, frames_written), time.perf_counter() - t0)

        if proc.stdin:
            proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        if proc.stderr:
            proc.stderr.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret}: {stderr_bytes.decode(errors='replace')}")
    except Exception:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
        if proc.stderr and not proc.stderr.closed:
            proc.stderr.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        raise
    finally:
        if hasattr(renderer, "close"):
            renderer.close()

    # Render separate higher-res (e.g. 8K) PNG still after video renderer context is closed
    if separate_png_res and output_png and still_src_frame is not None:
        png_cfg = RenderConfig(**{**config.to_dict(), "resolution": png_resolution})
        pw, ph = parse_resolution(png_resolution, (sw, sh))
        png_renderer = create_renderer(png_cfg, (pw, ph))
        try:
            png_frame = png_renderer.render_frame(still_src_frame, use_temporal=False)
        finally:
            if hasattr(png_renderer, "close"):
                png_renderer.close()
        png_path = Path(output_png)
        png_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(png_path), png_frame)
        saved_still = True

    # Optional animated WebP preview (960px wide for compact sharing like asciilicious README)
    if output_webp and frames_written > 0:
        webp_path = Path(output_webp)
        webp_path.parent.mkdir(parents=True, exist_ok=True)
        webp_cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(output_mp4),
            "-vf",
            "scale=960:-2:flags=lanczos",
            "-c:v",
            "libwebp_anim",
            "-loop",
            "0",
            "-q:v",
            "78",
            "-an",
            str(webp_path),
        ]
        subprocess.run(webp_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    elapsed = time.perf_counter() - t0
    file_size_mb = round(output_mp4.stat().st_size / (1024 * 1024), 2) if output_mp4.exists() else 0.0
    png_size_mb = (
        round(Path(output_png).stat().st_size / (1024 * 1024), 2)
        if output_png and saved_still and Path(output_png).exists()
        else None
    )
    return {
        "input": str(input_path),
        "output_mp4": str(output_mp4),
        "output_png": str(output_png) if output_png and saved_still else None,
        "output_webp": str(output_webp) if output_webp else None,
        "resolution": [tw, th],
        "grid": [renderer.cols, renderer.rows],
        "device": device_used,
        "codec": codec,
        "frames": frames_written,
        "fps": round(fps, 3),
        "file_size_mb": file_size_mb,
        "png_size_mb": png_size_mb,
        "elapsed_sec": round(elapsed, 3),
        "render_fps": round(frames_written / max(elapsed, 1e-6), 2),
    }
