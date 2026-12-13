"""Local Web Studio server for live preview & 4K ASCII wallpaper rendering."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import threading
import time
import urllib.parse
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from engine import (
    PRESETS,
    RAMPS,
    RESOLUTIONS,
    AsciiRenderer,
    RenderConfig,
    convert_video,
    create_renderer,
    detect_capabilities,
    is_png_only_resolution,
    parse_resolution,
    probe_video_info,
    render_still_frame_png,
)

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
WORK_DIR = ROOT_DIR / "studio_data"
UPLOAD_DIR = WORK_DIR / "uploads"
OUTPUT_DIR = WORK_DIR / "outputs"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

_FILES: dict[str, dict[str, Any]] = {}
_JOBS: dict[str, dict[str, Any]] = {}
_LOCK = threading.Lock()


def _safe_name(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._")
    return stem or "wallpaper"


def _read_single_frame(path: Path, frame_index: int) -> np.ndarray:
    ext = path.suffix.lower()
    if ext in (".png", ".jpg", ".jpeg", ".bmp"):
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Unable to decode image")
        return img

    if ext in (".webp", ".gif"):
        pil = Image.open(str(path))
        n = int(getattr(pil, "n_frames", 1))
        pil.seek(max(0, min(n - 1, frame_index)))
        return cv2.cvtColor(np.asarray(pil.convert("RGB")), cv2.COLOR_RGB2BGR)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Unable to open video")
    try:
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        target = max(0, min(total - 1, frame_index))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError("Unable to read video frame")
        return frame
    finally:
        cap.release()


def generate_demo_wallpaper(out_path: Path, seconds: float = 3.0, fps: int = 30) -> Path:
    """Synthesize a high-contrast animated neon-blade/aurora test wallpaper MP4."""
    w, h = 1280, 720
    n_frames = int(seconds * fps)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (w, h))

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - w * 0.5) / (h * 0.5)
    ny = (yy - h * 0.5) / (h * 0.5)
    r = np.hypot(nx, ny)
    theta = np.arctan2(ny, nx)

    for i in range(n_frames):
        phase = 2.0 * np.pi * (i / n_frames)
        # Layered dark space + glowing cyan/magenta energy arcs + silhouette ring
        wave1 = 0.5 + 0.5 * np.sin(r * 5.2 - phase * 2.0 + np.sin(theta * 3.0 + phase))
        wave2 = 0.5 + 0.5 * np.cos(nx * 2.8 + phase + np.sin(ny * 3.2 - phase))
        ring = np.exp(-((r - 0.58 - 0.05 * np.sin(theta * 4.0 + phase)) ** 2) / 0.008)
        core = np.exp(-(r ** 2) / 0.16)

        # Glowing diagonal slash beam (great for testing katana-accent & mono!)
        slash_dist = np.abs((ny - 0.12 * np.sin(nx * 2.2 + phase)) - (-0.28 * nx))
        slash = np.exp(-(slash_dist ** 2) / 0.0028) * (0.65 + 0.35 * np.sin(nx * 4.0 - phase * 2.0))

        # BGR channels
        b = np.clip(0.18 * wave1 + 0.85 * ring + 1.10 * slash + 0.40 * core, 0.0, 1.0)
        g = np.clip(0.08 * wave2 + 0.55 * ring + 0.95 * slash + 0.20 * core, 0.0, 1.0)
        red = np.clip(0.32 * wave2 + 0.65 * (1.0 - wave1) * core + 0.30 * ring, 0.0, 1.0)

        # Add crisp dark foreground silhouette shape for strong figure-ground contrast
        sil_mask = (np.hypot(nx + 0.15, ny - 0.15) < 0.34) & (slash < 0.25)
        b[sil_mask] *= 0.18
        g[sil_mask] *= 0.18
        red[sil_mask] *= 0.22

        frame = np.stack([b, g, red], axis=-1)
        writer.write(np.clip(frame * 255.0, 0, 255).astype(np.uint8))

    writer.release()
    return out_path


def _build_config(payload: dict[str, Any]) -> RenderConfig:
    preset = payload.get("preset") or "vivid-color"
    allowed = {
        "resolution",
        "fit_mode",
        "cell_height",
        "ramp",
        "calibrate_ramp",
        "color_mode",
        "contrast",
        "gamma",
        "brightness",
        "saturation",
        "black_cutoff",
        "color_floor",
        "accent_threshold",
        "duotone_dark",
        "duotone_bright",
        "edge_boost",
        "edge_glyphs",
        "edge_threshold",
        "glow",
        "temporal_blend",
        "invert",
        "fps",
        "crf",
        "max_bitrate",
        "device",
        "codec",
        "keep_audio",
        "max_duration",
    }
    overrides = {k: payload[k] for k in allowed if k in payload and payload[k] is not None}
    return RenderConfig.from_preset(preset, **overrides)


class StudioHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return  # Keep console clean

    def _send_json(self, data: Any, status: int = 200) -> None:
        raw = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(
        self, raw: bytes, content_type: str, extra_headers: dict[str, str] | None = None
    ) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            index_file = WEB_DIR / "index.html"
            self._send_bytes(index_file.read_bytes(), "text/html; charset=utf-8")
            return

        if path == "/api/presets":
            self._send_json(
                {
                    "presets": PRESETS,
                    "ramps": {k: v for k, v in RAMPS.items()},
                    "resolutions": list(RESOLUTIONS.keys()) + ["source"],
                    "capabilities": detect_capabilities(),
                }
            )
            return

        if path.startswith("/api/jobs/"):
            job_id = path.split("/")[-1]
            with _LOCK:
                job = _JOBS.get(job_id)
                snapshot = dict(job) if job else None
            if not snapshot:
                self._send_json({"error": "Job not found"}, 404)
            else:
                self._send_json(snapshot)
            return

        if path.startswith("/outputs/"):
            rel = urllib.parse.unquote(path[len("/outputs/") :])
            target = (OUTPUT_DIR / rel).resolve()
            if not str(target).startswith(str(OUTPUT_DIR.resolve())) or not target.is_file():
                self._send_json({"error": "File not found"}, 404)
                return
            mime, _ = mimetypes.guess_type(str(target))
            self._serve_file_range(target, mime or "application/octet-stream")
            return

        self._send_json({"error": "Not found"}, 404)

    def _serve_file_range(self, target: Path, mime: str) -> None:
        size = target.stat().st_size
        range_hdr = self.headers.get("Range")
        if range_hdr and range_hdr.startswith("bytes="):
            spec = range_hdr[6:].split(",")[0].strip()
            start_s, end_s = spec.split("-", 1)
            start = int(start_s) if start_s else 0
            end = int(end_s) if end_s else size - 1
            end = min(size - 1, max(start, end))
            chunk_len = end - start + 1
            with target.open("rb") as f:
                f.seek(start)
                data = f.read(chunk_len)
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Type", mime)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(chunk_len))
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(size))
        self.end_headers()
        with target.open("rb") as f:
            while True:
                buf = f.read(256 * 1024)
                if not buf:
                    break
                self.wfile.write(buf)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        try:
            if path == "/api/upload":
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    self._send_json({"error": "Empty upload"}, 400)
                    return
                raw_name = urllib.parse.unquote(self.headers.get("X-Filename", "wallpaper.mp4"))
                safe = _safe_name(raw_name)
                file_id = uuid.uuid4().hex[:12]
                dest = UPLOAD_DIR / f"{file_id}_{safe}"
                remaining = length
                with dest.open("wb") as f:
                    while remaining > 0:
                        chunk = self.rfile.read(min(1024 * 1024, remaining))
                        if not chunk:
                            break
                        f.write(chunk)
                        remaining -= len(chunk)
                info = probe_video_info(dest)
                with _LOCK:
                    _FILES[file_id] = {"path": dest, "filename": safe, "info": info}
                self._send_json({"file_id": file_id, "filename": safe, "info": info})
                return

            if path == "/api/demo":
                file_id = "demo_" + uuid.uuid4().hex[:8]
                dest = UPLOAD_DIR / f"{file_id}_neon_blade_demo.mp4"
                generate_demo_wallpaper(dest, seconds=3.0, fps=30)
                info = probe_video_info(dest)
                with _LOCK:
                    _FILES[file_id] = {
                        "path": dest,
                        "filename": "neon_blade_demo.mp4",
                        "info": info,
                    }
                self._send_json(
                    {"file_id": file_id, "filename": "neon_blade_demo.mp4", "info": info}
                )
                return

            if path == "/api/preview":
                payload = self._read_json_body()
                file_id = payload.get("file_id")
                with _LOCK:
                    entry = _FILES.get(file_id)
                if not entry:
                    self._send_json({"error": "Upload not found"}, 404)
                    return

                t0 = time.perf_counter()
                frame_idx = int(payload.get("frame_index", 0))
                zoom_crop = bool(payload.get("zoom_crop", False))
                cfg = _build_config(payload.get("config", {}))

                src_frame = _read_single_frame(entry["path"], frame_idx)
                sh, sw = src_frame.shape[:2]
                tw, th = parse_resolution(cfg.resolution, (sw, sh))

                # For responsive live preview, render at 1080p scale with proportional cell_height
                # unless user requests 1:1 4K pixel crop
                if zoom_crop:
                    renderer = create_renderer(cfg, (tw, th))
                    try:
                        out_bgr = renderer.render_frame(src_frame, use_temporal=False)
                    finally:
                        if hasattr(renderer, "close"):
                            renderer.close()
                    cx, cy = tw // 2, th // 2
                    half_w, half_h = min(480, tw // 2), min(270, th // 2)
                    preview_bgr = out_bgr[cy - half_h : cy + half_h, cx - half_w : cx + half_w]
                else:
                    scale = min(1.0, 1440.0 / max(tw, th))
                    pw = max(320, int(round(tw * scale)) & ~1)
                    ph = max(180, int(round(th * scale)) & ~1)
                    scaled_cfg = RenderConfig(**{**cfg.to_dict(), "cell_height": max(6, int(round(cfg.cell_height * scale)))})
                    renderer = AsciiRenderer(scaled_cfg, (pw, ph))
                    preview_bgr = renderer.render_frame(src_frame, use_temporal=False)

                ok, buf = cv2.imencode(".png", preview_bgr)
                if not ok:
                    self._send_json({"error": "Failed to encode preview"}, 500)
                    return

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                # Compute full-res grid info for display
                full_res_renderer = AsciiRenderer(cfg, (tw, th))
                self._send_bytes(
                    buf.tobytes(),
                    "image/png",
                    {
                        "X-Grid-Size": f"{full_res_renderer.cols}x{full_res_renderer.rows}",
                        "X-Target-Size": f"{tw}x{th}",
                        "X-Render-Ms": f"{elapsed_ms:.1f}",
                    },
                )
                return

            if path == "/api/render":
                payload = self._read_json_body()
                file_id = payload.get("file_id")
                with _LOCK:
                    entry = _FILES.get(file_id)
                if not entry:
                    self._send_json({"error": "Upload not found"}, 404)
                    return

                cfg = _build_config(payload.get("config", {}))
                export_png = bool(payload.get("export_png", True))
                export_webp = bool(payload.get("export_webp", False))
                png_resolution = payload.get("png_resolution") or None
                frame_index = payload.get("frame_index")
                still_frac = float(payload.get("still_fraction", 0.25))
                png_only = entry["info"]["is_image"] or is_png_only_resolution(
                    cfg.resolution, (entry["info"]["width"], entry["info"]["height"])
                )

                job_id = uuid.uuid4().hex[:12]
                stem = Path(entry["filename"]).stem
                res_tag = cfg.resolution.lower().replace("x", "-")
                base_name = f"{stem}_{res_tag}_{job_id[:6]}"

                with _LOCK:
                    _JOBS[job_id] = {
                        "job_id": job_id,
                        "status": "running",
                        "done": 0,
                        "total": 1 if png_only else entry["info"]["frame_count"],
                        "elapsed": 0.0,
                        "eta": 0.0,
                        "result": None,
                        "error": None,
                    }

                def run_job() -> None:
                    try:
                        src_path: Path = entry["path"]
                        if png_only:
                            out_png = OUTPUT_DIR / f"{base_name}.png"
                            res = render_still_frame_png(
                                src_path,
                                out_png,
                                cfg,
                                frame_index=int(frame_index) if frame_index is not None else None,
                                still_fraction=still_frac,
                            )
                            res["urls"] = {"png": f"/outputs/{out_png.name}"}
                        else:
                            out_mp4 = OUTPUT_DIR / f"{base_name}.mp4"
                            out_png = OUTPUT_DIR / f"{base_name}.png" if (export_png or png_resolution) else None
                            out_webp = OUTPUT_DIR / f"{base_name}.webp" if export_webp else None

                            def on_prog(done: int, total: int, elapsed: float) -> None:
                                fps = done / max(elapsed, 1e-6)
                                eta = (total - done) / max(fps, 1e-6) if total > done else 0.0
                                with _LOCK:
                                    _JOBS[job_id].update(
                                        {
                                            "done": done,
                                            "total": total,
                                            "elapsed": round(elapsed, 2),
                                            "eta": round(eta, 1),
                                        }
                                    )

                            res = convert_video(
                                src_path,
                                out_mp4,
                                cfg,
                                output_png=out_png,
                                output_webp=out_webp,
                                png_resolution=png_resolution,
                                still_frame_fraction=still_frac,
                                progress_cb=on_prog,
                            )
                            urls = {"mp4": f"/outputs/{out_mp4.name}"}
                            if res.get("output_png"):
                                urls["png"] = f"/outputs/{out_png.name}"
                            if res.get("output_webp"):
                                urls["webp"] = f"/outputs/{out_webp.name}"
                            res["urls"] = urls

                        with _LOCK:
                            _JOBS[job_id].update(
                                {
                                    "status": "done",
                                    "done": _JOBS[job_id]["total"],
                                    "result": res,
                                }
                            )
                    except Exception as exc:
                        with _LOCK:
                            _JOBS[job_id].update({"status": "error", "error": str(exc)})

                threading.Thread(target=run_job, daemon=True).start()
                self._send_json({"job_id": job_id})
                return

            self._send_json({"error": "Not found"}, 404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 500)


def main() -> None:
    p = argparse.ArgumentParser(description="Run Asciify Wallpaper Studio web UI.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    print(f"Asciify Wallpaper Studio running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
