# Asciify Wallpaper Studio

Convert any live wallpaper (`.mp4`, `.webm`, `.mkv`, `.mov`, `.gif`, `.webp`) or still image into crisp **4K animated ASCII art videos**, **4K PNG wallpapers**, and **animated WebP previews** on pure `#000000` black — inspired by [`vredix418/asciilicious`](https://github.com/vredix418/asciilicious).

## Features
- **RTX GPU Shader + NVENC Pipeline**: Runs area-averaged downsampling, temporal anti-shimmer, Sobel edge detection, color mapping, glyph atlas lookup, and bloom in GLSL shaders via `moderngl`, then encodes directly via `h264_nvenc` / `hevc_nvenc` (with automatic CPU `NumPy` + `libx264` fallback).
- **True Glyph-Rendered ASCII at 4K (`3840x2160`)**: Pre-rasterizes a calibrated monospace glyph atlas (`Consolas Bold` / system monospace) onto pure `#000000` black.
- **Style Presets**:
  - `vivid-color` — High-contrast luminous RGB characters on pure black
  - `katana-mono` — Crisp monochrome white/silver ASCII with edge sharpening
  - `katana-accent` — Monochrome shadows/backgrounds with vivid selective neon color accents + subtle bloom
  - `matrix` / `amber-crt` / `cyber-neon` — Duotone phosphor themes
- **Video-First Polish**: Temporal anti-shimmer blending, Sobel edge sharpening, optional directional edge glyphs (`| - / \`), aspect-preserving `cover` / `contain` / `stretch` fitting, and optional audio preservation.
- **CLI + Local Web Studio UI**: Drag & drop any live wallpaper in your browser with instant frame preview, 1:1 pixel zoom, live parameter tuning, and one-click 4K rendering.

## Quick Start

### 1. Web Studio UI
```bash
python server.py
```
Then open `http://127.0.0.1:8765` in your browser.

### 2. CLI
Convert a live wallpaper video to 4K ASCII MP4 + 4K PNG still + animated WebP:
```bash
python cli.py path/to/live-wallpaper.mp4 --preset katana-accent --png --webp
```

Export an ultra-detailed **8K PNG still** (`7680x4320`, PNG-only) from any video frame or image:
```bash
python cli.py path/to/live-wallpaper.mp4 --resolution 8k --preset katana-accent --frame 20
```

Convert a compact 1080p @ 30fps HEVC video while also exporting an 8K PNG still:
```bash
python cli.py path/to/live-wallpaper.mp4 --resolution 1080p --fps 30 --codec hevc_nvenc --crf 25 --png-8k
```
