"""GPU-accelerated ModernGL (OpenGL 3.3+ GLSL) ASCII renderer for NVIDIA RTX.

Loads nvcuda.dll prior to context creation so Windows Optimus systems bind
directly to the discrete NVIDIA RTX GPU, then runs the entire downsampling,
temporal anti-shimmer, Sobel edge detection, color mapping, glyph atlas lookup,
and optional phosphor bloom pass on the GPU.
"""

from __future__ import annotations

import ctypes
import math
import os
from typing import Optional

import cv2
import numpy as np

from engine import GlyphAtlas, RAMPS, RenderConfig

_QUAD_VERT = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    gl_Position = vec4(in_pos, 0.0, 1.0);
    v_uv = in_pos * 0.5 + 0.5;
}
"""

# Pass 1: Area-averaged downsampling onto (cols, rows) + temporal anti-shimmer
_GRID_FRAG = """
#version 330 core
uniform sampler2D u_src;
uniform sampler2D u_prev;
uniform vec2 u_grid_size;
uniform vec4 u_uv_rect;     // (offset_x, offset_y, scale_x, scale_y) for fit_mode
uniform int u_use_cover;    // 0 = contain (black outside [0,1]), 1 = cover/stretch
uniform float u_temporal;
uniform int u_has_prev;
in vec2 v_uv;
out vec4 out_color;

vec3 sample_src(vec2 uv) {
    // Map normalized target UV to fitted source UV
    vec2 suv = (uv - u_uv_rect.xy) / u_uv_rect.zw;
    if (u_use_cover == 0 && (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0)) {
        return vec3(0.0);
    }
    suv = clamp(suv, vec2(0.0), vec2(1.0));
    // Texture is uploaded top-down (row 0 at v=0)
    return texture(u_src, suv).rgb;
}

void main() {
    // 4x4 stratified supersampling inside each character cell for clean box downsampling
    vec2 cell_step = 1.0 / u_grid_size;
    vec2 base = (floor(v_uv * u_grid_size) + 0.125) * cell_step;
    vec3 acc = vec3(0.0);
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            vec2 off = vec2(float(i), float(j)) * 0.25 * cell_step;
            acc += sample_src(base + off);
        }
    }
    vec3 cur = acc / 16.0;
    if (u_has_prev == 1 && u_temporal > 0.0) {
        vec3 prev = texture(u_prev, v_uv).rgb;
        float a = 1.0 - clamp(u_temporal, 0.0, 0.85);
        cur = mix(prev, cur, a);
    }
    out_color = vec4(cur, 1.0);
}
"""

# Pass 2: Full-resolution ASCII glyph rendering directly on GPU
_ASCII_FRAG = """
#version 330 core
uniform sampler2D u_grid;
uniform sampler2DArray u_atlas;
uniform vec2 u_target_size;
uniform vec2 u_grid_size;
uniform vec2 u_cell_px;
uniform vec2 u_pad_px;
uniform int u_num_glyphs;
uniform int u_edge_idx[4];   // [pipe '|', dash '-', slash '/', backslash '\\']
uniform int u_color_mode;    // 0=color, 1=mono, 2=accent, 3=duotone
uniform float u_contrast;
uniform float u_gamma;
uniform float u_brightness;
uniform float u_saturation;
uniform float u_black_cutoff;
uniform float u_color_floor;
uniform float u_accent_thresh;
uniform vec3 u_duo_dark;
uniform vec3 u_duo_bright;
uniform float u_edge_boost;
uniform int u_edge_glyphs;
uniform float u_edge_thresh;
uniform int u_invert;
uniform int u_flip_y;

in vec2 v_uv;
out vec4 out_color;

float eval_luma(vec3 rgb) {
    float l = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
    if (u_invert == 1) l = 1.0 - l;
    l = (l - 0.5) * u_contrast + 0.5;
    l = clamp(l * u_brightness, 0.0, 1.0);
    if (u_gamma != 1.0) l = pow(max(l, 1e-6), u_gamma);
    return l;
}

float grid_luma(vec2 cell_coord, vec2 offset) {
    vec2 uv = (clamp(cell_coord + offset, vec2(0.0), u_grid_size - 1.0) + 0.5) / u_grid_size;
    return eval_luma(texture(u_grid, uv).rgb);
}

void main() {
    float py = (u_flip_y == 1) ? (1.0 - v_uv.y) * u_target_size.y : v_uv.y * u_target_size.y;
    float px = v_uv.x * u_target_size.x;
    vec2 rel = vec2(px, py) - u_pad_px;
    vec2 total_grid_px = u_grid_size * u_cell_px;

    if (rel.x < 0.0 || rel.y < 0.0 || rel.x >= total_grid_px.x || rel.y >= total_grid_px.y) {
        out_color = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    vec2 cell_f = rel / u_cell_px;
    vec2 cell = floor(cell_f);
    vec2 local_uv = fract(cell_f);
    vec2 cell_uv = (cell + 0.5) / u_grid_size;

    vec3 rgb = texture(u_grid, cell_uv).rgb;
    float luma = eval_luma(rgb);

    float edge_mag = 0.0;
    float gx = 0.0;
    float gy = 0.0;
    if (u_edge_boost > 0.0 || u_edge_glyphs == 1) {
        float tl = grid_luma(cell, vec2(-1.0, -1.0));
        float tc = grid_luma(cell, vec2( 0.0, -1.0));
        float tr = grid_luma(cell, vec2( 1.0, -1.0));
        float ml = grid_luma(cell, vec2(-1.0,  0.0));
        float mr = grid_luma(cell, vec2( 1.0,  0.0));
        float bl = grid_luma(cell, vec2(-1.0,  1.0));
        float bc = grid_luma(cell, vec2( 0.0,  1.0));
        float br = grid_luma(cell, vec2( 1.0,  1.0));
        gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
        gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);
        edge_mag = length(vec2(gx, gy)) * 0.5;
        if (u_edge_boost > 0.0) {
            luma = clamp(luma + u_edge_boost * edge_mag, 0.0, 1.0);
        }
    }

    float cutoff = clamp(u_black_cutoff, 0.0, 0.95);
    if (luma <= cutoff) {
        out_color = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    float norm_luma = (luma - cutoff) / max(1.0 - cutoff, 1e-4);

    int glyph_idx = int(round(norm_luma * float(u_num_glyphs - 1)));
    if (u_edge_glyphs == 1 && edge_mag >= u_edge_thresh) {
        float ang = degrees(atan(gy, gx));
        float tan_deg = mod(ang + 90.0 + 360.0, 180.0);
        if (tan_deg >= 22.5 && tan_deg < 67.5) {
            glyph_idx = u_edge_idx[2];      // '/'
        } else if (tan_deg >= 67.5 && tan_deg < 112.5) {
            glyph_idx = u_edge_idx[0];      // '|'
        } else if (tan_deg >= 112.5 && tan_deg < 157.5) {
            glyph_idx = u_edge_idx[3];      // '\'
        } else {
            glyph_idx = u_edge_idx[1];      // '-'
        }
    }

    vec3 out_rgb;
    if (u_color_mode == 1) {
        float val = u_color_floor + (1.0 - u_color_floor) * pow(max(norm_luma, 1e-5), 0.55);
        out_rgb = vec3(val);
    } else if (u_color_mode == 3) {
        float t = pow(max(norm_luma, 1e-5), 0.75);
        float bs = u_color_floor + (1.0 - u_color_floor) * norm_luma;
        out_rgb = mix(u_duo_dark, u_duo_bright, t) * bs;
    } else {
        float max_c = max(rgb.r, max(rgb.g, rgb.b));
        float min_c = min(rgb.r, min(rgb.g, rgb.b));
        float sat = (max_c > 1e-4) ? ((max_c - min_c) / max_c) : 0.0;
        vec3 gray_c = vec3((rgb.r + rgb.g + rgb.b) / 3.0);
        vec3 boosted = clamp(gray_c + (rgb - gray_c) * u_saturation, 0.0, 1.0);
        float b_max = max(boosted.r, max(boosted.g, boosted.b));
        vec3 pure_hue = (b_max > 1e-4) ? (boosted / b_max) : vec3(0.0);
        float lum_scale = u_color_floor + (1.0 - u_color_floor) * pow(max(norm_luma, 1e-5), 0.65);
        vec3 colored = pure_hue * lum_scale;
        if (u_color_mode == 2) {
            float mv = 0.25 + 0.75 * pow(max(norm_luma, 1e-5), 0.60);
            float t = clamp((sat - u_accent_thresh) / 0.12, 0.0, 1.0);
            out_rgb = mix(vec3(mv), colored, t);
        } else {
            out_rgb = colored;
        }
    }

    float mask = texture(u_atlas, vec3(local_uv, float(glyph_idx))).r;
    out_color = vec4(clamp(out_rgb * mask, 0.0, 1.0), 1.0);
}
"""

# Pass 3: Separable Gaussian blur + additive composite for neon glow
_BLUR_FRAG = """
#version 330 core
uniform sampler2D u_tex;
uniform vec2 u_dir;
in vec2 v_uv;
out vec4 out_color;
void main() {
    float weights[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    vec3 sum = texture(u_tex, v_uv).rgb * weights[0];
    for (int i = 1; i < 5; ++i) {
        vec2 off = u_dir * float(i);
        sum += texture(u_tex, clamp(v_uv + off, 0.0, 1.0)).rgb * weights[i];
        sum += texture(u_tex, clamp(v_uv - off, 0.0, 1.0)).rgb * weights[i];
    }
    out_color = vec4(sum, 1.0);
}
"""

_COMP_FRAG = """
#version 330 core
uniform sampler2D u_base;
uniform sampler2D u_bloom;
uniform float u_glow;
in vec2 v_uv;
out vec4 out_color;
void main() {
    vec3 c = texture(u_base, v_uv).rgb + texture(u_bloom, v_uv).rgb * u_glow;
    out_color = vec4(clamp(c, 0.0, 1.0), 1.0);
}
"""


def _enable_nvidia_gpu() -> None:
    """Force Windows Optimus to route OpenGL to the discrete NVIDIA RTX GPU."""
    os.environ.setdefault("SHIM_MCCOMPAT", "0x800000001")
    for dll in ("nvcuda.dll", "nvapi64.dll"):
        try:
            lib = ctypes.WinDLL(dll)
            if dll == "nvcuda.dll" and hasattr(lib, "cuInit"):
                lib.cuInit(0)
        except OSError:
            pass


def is_gpu_available() -> tuple[bool, str]:
    """Return (available, renderer_name) for ModernGL GPU rendering."""
    try:
        _enable_nvidia_gpu()
        import moderngl

        ctx = moderngl.create_standalone_context()
        name = str(ctx.info.get("GL_RENDERER", "Unknown GPU"))
        ctx.release()
        return True, name
    except Exception as exc:
        return False, str(exc)


class GpuAsciiRenderer:
    """OpenGL 3.3+ ModernGL ASCII renderer executing on NVIDIA RTX."""

    def __init__(self, config: RenderConfig, target_size: tuple[int, int]) -> None:
        _enable_nvidia_gpu()
        import moderngl

        self.config = config
        self._mgl = moderngl
        self.target_w, self.target_h = target_size
        self.ctx = moderngl.create_standalone_context()
        self.gpu_name = str(self.ctx.info.get("GL_RENDERER", "GPU"))

        ramp_str = RAMPS.get(config.ramp, config.ramp) or RAMPS["asciilicious"]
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

        # Upload glyph atlas as Texture2DArray: (cell_w, cell_h, N_layers)
        # Transpose masks (N, H, W) -> (N, H, W) contiguous R8 bytes
        n_layers, ch, cw = self.atlas.masks.shape
        atlas_bytes = np.ascontiguousarray(self.atlas.masks).tobytes()
        self.atlas_tex = self.ctx.texture_array((cw, ch, n_layers), 1, data=atlas_bytes)
        self.atlas_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.atlas_tex.repeat_x = False
        self.atlas_tex.repeat_y = False

        # Fullscreen quad
        quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self.vbo = self.ctx.buffer(quad.tobytes())

        self.prog_grid = self.ctx.program(vertex_shader=_QUAD_VERT, fragment_shader=_GRID_FRAG)
        self.prog_ascii = self.ctx.program(vertex_shader=_QUAD_VERT, fragment_shader=_ASCII_FRAG)
        self.prog_blur = self.ctx.program(vertex_shader=_QUAD_VERT, fragment_shader=_BLUR_FRAG)
        self.prog_comp = self.ctx.program(vertex_shader=_QUAD_VERT, fragment_shader=_COMP_FRAG)

        self.vao_grid = self.ctx.simple_vertex_array(self.prog_grid, self.vbo, "in_pos")
        self.vao_ascii = self.ctx.simple_vertex_array(self.prog_ascii, self.vbo, "in_pos")
        self.vao_blur = self.ctx.simple_vertex_array(self.prog_blur, self.vbo, "in_pos")
        self.vao_comp = self.ctx.simple_vertex_array(self.prog_comp, self.vbo, "in_pos")

        # Ping-pong grid textures for GPU temporal smoothing
        self.grid_tex = [
            self.ctx.texture((self.cols, self.rows), 4, dtype="f2"),
            self.ctx.texture((self.cols, self.rows), 4, dtype="f2"),
        ]
        for tex in self.grid_tex:
            tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            tex.repeat_x = False
            tex.repeat_y = False
        self.grid_fbo = [self.ctx.framebuffer([t]) for t in self.grid_tex]
        self._grid_idx = 0
        self._has_prev = False

        # Output RGB8 target FBO (and optional bloom FBOs)
        self.out_tex = self.ctx.texture((self.target_w, self.target_h), 3)
        self.out_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.out_fbo = self.ctx.framebuffer([self.out_tex])

        self._bloom_init = False
        self.bloom_w = max(64, self.target_w // 4)
        self.bloom_h = max(64, self.target_h // 4)
        if config.glow > 0.0:
            self._init_bloom()

        self._src_tex = None
        self._src_size: Optional[tuple[int, int]] = None

    def _init_bloom(self) -> None:
        if self._bloom_init:
            return
        moderngl = self._mgl
        self.bloom_tex_a = self.ctx.texture((self.bloom_w, self.bloom_h), 3)
        self.bloom_tex_b = self.ctx.texture((self.bloom_w, self.bloom_h), 3)
        for t in (self.bloom_tex_a, self.bloom_tex_b):
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = False
            t.repeat_y = False
        self.bloom_fbo_a = self.ctx.framebuffer([self.bloom_tex_a])
        self.bloom_fbo_b = self.ctx.framebuffer([self.bloom_tex_b])
        self.comp_tex = self.ctx.texture((self.target_w, self.target_h), 3)
        self.comp_fbo = self.ctx.framebuffer([self.comp_tex])
        self._bloom_init = True

    def reset_temporal(self) -> None:
        self._has_prev = False

    def _ensure_src_tex(self, sw: int, sh: int) -> None:
        moderngl = self._mgl

        if self._src_tex is not None and self._src_size == (sw, sh):
            return
        if self._src_tex is not None:
            self._src_tex.release()
        self._src_tex = self.ctx.texture((sw, sh), 3)
        self._src_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._src_tex.repeat_x = False
        self._src_tex.repeat_y = False
        self._src_size = (sw, sh)

    def _compute_uv_rect(self, sw: int, sh: int) -> tuple[tuple[float, float, float, float], int]:
        """Compute normalized target-space UV rect for cover/contain/stretch."""
        tw, th = self.target_w, self.target_h
        mode = self.config.fit_mode
        if mode == "stretch":
            return (0.0, 0.0, 1.0, 1.0), 1
        if mode == "contain":
            scale = min(tw / sw, th / sh)
            sx = (sw * scale) / tw
            sy = (sh * scale) / th
            ox = (1.0 - sx) * 0.5
            oy = (1.0 - sy) * 0.5
            return (ox, oy, sx, sy), 0
        # cover
        scale = max(tw / sw, th / sh)
        sx = (sw * scale) / tw
        sy = (sh * scale) / th
        ox = (1.0 - sx) * 0.5
        oy = (1.0 - sy) * 0.5
        return (ox, oy, sx, sy), 1

    def render_frame(self, frame_bgr: np.ndarray, use_temporal: bool = True) -> np.ndarray:
        """Render frame_bgr on the RTX GPU and return BGR uint8 array."""
        raw = self.render_frame_rgb_bytes(frame_bgr, use_temporal=use_temporal)
        arr_rgb = np.frombuffer(raw, dtype=np.uint8).reshape(self.target_h, self.target_w, 3)
        return np.ascontiguousarray(arr_rgb[:, :, ::-1])

    def render_frame_rgb_bytes(self, frame_bgr: np.ndarray, use_temporal: bool = True) -> bytes:
        """Render on the RTX GPU and return top-down RGB24 bytes directly for FFmpeg."""
        moderngl = self._mgl

        sh, sw = frame_bgr.shape[:2]
        self._ensure_src_tex(sw, sh)
        frame_rgb = np.ascontiguousarray(frame_bgr[..., ::-1])
        self._src_tex.write(frame_rgb.tobytes())

        cfg = self.config
        uv_rect, use_cover = self._compute_uv_rect(sw, sh)
        cur_idx = self._grid_idx
        prev_idx = 1 - cur_idx

        # Pass 1: Area-averaged downsampling + temporal anti-shimmer -> (cols, rows)
        self.grid_fbo[cur_idx].use()
        self.ctx.viewport = (0, 0, self.cols, self.rows)
        self._src_tex.use(0)
        self.grid_tex[prev_idx].use(1)
        self.prog_grid["u_src"].value = 0
        self.prog_grid["u_prev"].value = 1
        self.prog_grid["u_grid_size"].value = (float(self.cols), float(self.rows))
        self.prog_grid["u_uv_rect"].value = uv_rect
        self.prog_grid["u_use_cover"].value = use_cover
        self.prog_grid["u_temporal"].value = float(cfg.temporal_blend) if use_temporal else 0.0
        self.prog_grid["u_has_prev"].value = 1 if (use_temporal and self._has_prev) else 0
        self.vao_grid.render(moderngl.TRIANGLE_STRIP)

        if use_temporal:
            self._has_prev = True
            self._grid_idx = prev_idx

        use_glow = cfg.glow > 0.0
        if use_glow:
            self._init_bloom()

        # Pass 2: Full-resolution ASCII glyph shader (upside-down so FBO.read() is top-down)
        self.out_fbo.use()
        self.ctx.viewport = (0, 0, self.target_w, self.target_h)
        self.grid_tex[cur_idx].use(0)
        self.atlas_tex.use(1)

        color_map = {"color": 0, "mono": 1, "accent": 2, "duotone": 3}
        ei = self.atlas.edge_indices
        p = self.prog_ascii
        p["u_grid"].value = 0
        p["u_atlas"].value = 1
        p["u_target_size"].value = (float(self.target_w), float(self.target_h))
        p["u_grid_size"].value = (float(self.cols), float(self.rows))
        p["u_cell_px"].value = (float(self.atlas.cell_width), float(self.atlas.cell_height))
        p["u_pad_px"].value = (float(self.pad_x), float(self.pad_y))
        p["u_num_glyphs"].value = int(self.atlas.num_glyphs)
        p["u_edge_idx"].value = [ei["|"], ei["-"], ei["/"], ei["\\"]]
        p["u_color_mode"].value = color_map.get(cfg.color_mode, 0)
        p["u_contrast"].value = float(cfg.contrast)
        p["u_gamma"].value = float(cfg.gamma)
        p["u_brightness"].value = float(cfg.brightness)
        p["u_saturation"].value = float(cfg.saturation)
        p["u_black_cutoff"].value = float(cfg.black_cutoff)
        p["u_color_floor"].value = float(cfg.color_floor)
        p["u_accent_thresh"].value = float(cfg.accent_threshold)
        p["u_duo_dark"].value = tuple(c / 255.0 for c in cfg.duotone_dark)
        p["u_duo_bright"].value = tuple(c / 255.0 for c in cfg.duotone_bright)
        p["u_edge_boost"].value = float(cfg.edge_boost)
        p["u_edge_glyphs"].value = 1 if cfg.edge_glyphs else 0
        p["u_edge_thresh"].value = float(cfg.edge_threshold)
        p["u_invert"].value = 1 if cfg.invert else 0
        p["u_flip_y"].value = 0  # fbo.read() starts at v_uv.y=0, so py=0 there outputs top-down
        self.vao_ascii.render(moderngl.TRIANGLE_STRIP)

        read_fbo = self.out_fbo
        if use_glow:
            # Pass A: Tight blur (1/4 res)
            self.bloom_fbo_a.use()
            self.ctx.viewport = (0, 0, self.bloom_w, self.bloom_h)
            self.out_tex.use(0)
            self.prog_blur["u_tex"].value = 0
            self.prog_blur["u_dir"].value = (1.5 / self.bloom_w, 0.0)
            self.vao_blur.render(moderngl.TRIANGLE_STRIP)

            self.bloom_fbo_b.use()
            self.bloom_tex_a.use(0)
            self.prog_blur["u_dir"].value = (0.0, 1.5 / self.bloom_h)
            self.vao_blur.render(moderngl.TRIANGLE_STRIP)

            # Pass B: Wider halo pass for smooth high-intensity neon bloom
            self.bloom_fbo_a.use()
            self.bloom_tex_b.use(0)
            self.prog_blur["u_dir"].value = (3.2 / self.bloom_w, 0.0)
            self.vao_blur.render(moderngl.TRIANGLE_STRIP)

            self.bloom_fbo_b.use()
            self.bloom_tex_a.use(0)
            self.prog_blur["u_dir"].value = (0.0, 3.2 / self.bloom_h)
            self.vao_blur.render(moderngl.TRIANGLE_STRIP)

            self.comp_fbo.use()
            self.ctx.viewport = (0, 0, self.target_w, self.target_h)
            self.out_tex.use(0)
            self.bloom_tex_b.use(1)
            self.prog_comp["u_base"].value = 0
            self.prog_comp["u_bloom"].value = 1
            self.prog_comp["u_glow"].value = float(cfg.glow)
            self.vao_comp.render(moderngl.TRIANGLE_STRIP)
            read_fbo = self.comp_fbo

        return read_fbo.read(components=3, alignment=1)

    def close(self) -> None:
        if hasattr(self, "ctx") and self.ctx is not None:
            self.ctx.release()
            self.ctx = None
