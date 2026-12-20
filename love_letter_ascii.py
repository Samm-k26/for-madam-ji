"""
Neon-Pink/Purple ASCII-Style Love Letter Animation (720x720 @ 60 FPS, 22s Loop)

Requirements:
    pip install opencv-python numpy

Controls:
    Press 'q' (or Esc) or close the window to exit cleanly.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
WIDTH = 720
HEIGHT = 720
FPS = 60
LOOP_DURATION = 22.0
WINDOW_NAME = "ASCII Love Letter"

# ASCII grid: 120 cols x 90 rows of 6x8 monospace cells (exact divisor of 720)
CELL_W = 6
CELL_H = 8
COLS = WIDTH // CELL_W
ROWS = HEIGHT // CELL_H
ASCII_CHARS = ".:-=+*#%@01"

# Exact phase boundaries (seconds)
PHASE1_END = 3.4   # Envelope Arrival (0.0s - 3.4s)
PHASE2_END = 4.6   # Flap Opening (3.4s - 4.6s)
PHASE3_START = 4.6
PHASE3_END = 8.2   # Letters Flight (4.6s - 8.2s)
PHASE4_START = 4.8
PHASE4_END = 20.5  # Heart Burst & Glowing Heart Frame (4.8s - 20.5s)
PHASE5_START = 20.5  # Fade Out (20.5s - 22.0s)

# Envelope base dimensions (scale = 1.0)
ENV_W = 290.0
ENV_H = 186.0
ENV_CX = WIDTH * 0.5
ENV_START_Y = HEIGHT + 130.0
ENV_HERO_Y = 380.0
ENV_OPEN_Y = 596.0
ENV_OPEN_SCALE = 0.50

# Parametric heart frame placement (centered around "I LOVE" / "YOU")
HEART_CX = WIDTH * 0.5
HEART_CY = 228.0
HEART_SCALE = 12.2
NUM_BEAD_HEARTS = 44
NUM_BURST_HEARTS = 45
NUM_AMBIENT_SPARKLES = 58
NUM_FRAME_SPARKLES = 22

# Typography for "I LOVE" / "YOU"
FONT_FACE = cv2.FONT_HERSHEY_DUPLEX
FONT_SCALE = 1.95
FONT_THICKNESS = 5
ROW_TOP_TEXT = "I LOVE"
ROW_BOT_TEXT = "YOU"
ROW_TOP_Y = 220.0
ROW_BOT_Y = 286.0
LETTER_TRACKING = 8.0
SPACE_ADVANCE = 22.0


# ---------------------------------------------------------------------------
# Math & Easing Helpers
# ---------------------------------------------------------------------------
def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else (hi if x > hi else x)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_color(
    c0: Tuple[float, float, float],
    c1: Tuple[float, float, float],
    t: float,
) -> Tuple[int, int, int]:
    u = clamp(t)
    return (
        int(clamp(c0[0] + (c1[0] - c0[0]) * u, 0.0, 255.0)),
        int(clamp(c0[1] + (c1[1] - c0[1]) * u, 0.0, 255.0)),
        int(clamp(c0[2] + (c1[2] - c0[2]) * u, 0.0, 255.0)),
    )


def scale_color(
    c: Tuple[float, float, float], s: float
) -> Tuple[int, int, int]:
    return (
        int(clamp(c[0] * s, 0.0, 255.0)),
        int(clamp(c[1] * s, 0.0, 255.0)),
        int(clamp(c[2] * s, 0.0, 255.0)),
    )


def smoothstep(t: float) -> float:
    u = clamp(t)
    return u * u * (3.0 - 2.0 * u)


def ease_out_cubic(t: float) -> float:
    u = clamp(t)
    inv = 1.0 - u
    return 1.0 - inv * inv * inv


def ease_in_out_cubic(t: float) -> float:
    u = clamp(t)
    if u < 0.5:
        return 4.0 * u * u * u
    inv = -2.0 * u + 2.0
    return 1.0 - (inv * inv * inv) * 0.5


def ease_out_back(t: float, overshoot: float = 1.70158) -> float:
    u = clamp(t) - 1.0
    return 1.0 + (overshoot + 1.0) * u * u * u + overshoot * u * u


def ease_out_elastic_flap(t: float) -> float:
    """Smooth rotation from 0 -> 1 with a graceful elastic overshoot past 1."""
    u = clamp(t)
    if u == 0.0 or u == 1.0:
        return u
    return ease_out_back(smoothstep(u), overshoot=1.55)


def quad_bezier(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    t: float,
) -> Tuple[float, float]:
    inv = 1.0 - t
    a = inv * inv
    b = 2.0 * inv * t
    c = t * t
    return (
        a * p0[0] + b * p1[0] + c * p2[0],
        a * p0[1] + b * p1[1] + c * p2[1],
    )


def heartbeat_pulse(t: float, period: float = 1.35) -> float:
    """Gentle double-peak lub-dub pulse in [0, 1]."""
    p = (t % period) / period
    lub = math.exp(-((p - 0.12) / 0.065) ** 2)
    dub = 0.62 * math.exp(-((p - 0.28) / 0.075) ** 2)
    return min(1.0, lub + dub)


# ---------------------------------------------------------------------------
# Parametric Geometry & Precomputation
# ---------------------------------------------------------------------------
def heart_point(theta: float) -> Tuple[float, float]:
    """Classic parametric heart curve (screen coords: +y is downward)."""
    s = math.sin(theta)
    x = 16.0 * s * s * s
    y = -(
        13.0 * math.cos(theta)
        - 5.0 * math.cos(2.0 * theta)
        - 2.0 * math.cos(3.0 * theta)
        - math.cos(4.0 * theta)
    )
    return x, y


def sample_heart_arc_length(
    num_points: int, start_theta: float = math.pi
) -> np.ndarray:
    """Sample evenly spaced points by cumulative arc length along the heart."""
    dense_n = 2048
    thetas = np.linspace(
        start_theta, start_theta + 2.0 * math.pi, dense_n, endpoint=True
    )
    pts = np.array([heart_point(float(th)) for th in thetas], dtype=np.float64)
    deltas = np.diff(pts, axis=0)
    seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = cum[-1]

    targets = np.linspace(0.0, total_len, num_points, endpoint=False)
    xs = np.interp(targets, cum, pts[:, 0])
    ys = np.interp(targets, cum, pts[:, 1])
    return np.column_stack((xs, ys)).astype(np.float32)


def make_unit_heart_polygon(num_vertices: int = 36) -> np.ndarray:
    """Unit-normalized heart vertices centered roughly at (0, 0), radius ~1."""
    raw = sample_heart_arc_length(num_vertices, start_theta=0.0)
    # Center vertically around the visual midpoint of the heart
    raw[:, 1] -= 2.5
    raw /= 16.0
    return raw


def build_ascii_glyph_bank() -> np.ndarray:
    """
    Pre-render the ASCII character mask bank (11, CELL_H, CELL_W) once at startup.
    Uses 4x supersampling + INTER_AREA downsampling for crisp monospace glyphs.
    """
    ss = 4
    hi_w, hi_h = CELL_W * ss, CELL_H * ss
    glyphs = np.zeros((len(ASCII_CHARS), CELL_H, CELL_W), dtype=np.float32)

    for idx, ch in enumerate(ASCII_CHARS):
        canvas = np.zeros((hi_h, hi_w), dtype=np.uint8)
        # Slightly bolder stroke for dense/bright characters so neon cores shine
        scale = 0.90
        thickness = 2 if idx < 3 else (3 if idx < 7 else 4)
        (tw, th), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        # Center the glyph inside the high-res cell (keep '.' slightly lower)
        x = (hi_w - tw) // 2
        y = (hi_h + th) // 2
        if ch == ".":
            y = min(hi_h - 4, y + 6)
        elif ch == ":":
            y = (hi_h + th) // 2

        cv2.putText(
            canvas,
            ch,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            255,
            thickness,
            cv2.LINE_AA,
        )
        small = cv2.resize(canvas, (CELL_W, CELL_H), interpolation=cv2.INTER_AREA)
        g = small.astype(np.float32) * (1.0 / 255.0)
        peak = float(g.max())
        if peak > 1e-4:
            g = np.clip(g / peak, 0.0, 1.0)
        # Subtle internal cell floor on brightest glyphs prevents dark holes
        level = idx / float(max(1, len(ASCII_CHARS) - 1))
        if idx >= 4:
            floor = 0.05 + 0.16 * ((level - 0.36) / 0.64)
            g = np.clip(g * 0.94 + floor, 0.0, 1.0)
        glyphs[idx] = g

    return glyphs


def build_vignette_scanlines() -> np.ndarray:
    """Precompute subtle dark radial vignette + faint CRT scanline mask."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    nx = (xx - WIDTH * 0.5) / (WIDTH * 0.5)
    ny = (yy - HEIGHT * 0.5) / (HEIGHT * 0.5)
    r2 = nx * nx + ny * ny
    vignette = np.clip(1.0 - 0.24 * r2, 0.68, 1.0)

    scan = np.ones((HEIGHT, 1), dtype=np.float32)
    scan[1::2, 0] = 0.94
    return (vignette * scan)[:, :, None].astype(np.float32)


def draw_heart(
    canvas: np.ndarray,
    unit_poly: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    angle_rad: float,
    color_bgr: Tuple[int, int, int],
    outline_bgr: Tuple[int, int, int] | None = None,
    outline_thickness: int = 1,
) -> None:
    """Render a filled concave heart polygon with optional neon rim."""
    if radius < 1.2 or max(color_bgr) <= 1:
        return
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    px = unit_poly[:, 0] * radius
    py = unit_poly[:, 1] * radius
    rx = px * c - py * s + cx
    ry = px * s + py * c + cy
    pts = np.column_stack((rx, ry)).astype(np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(canvas, [pts], color_bgr, lineType=cv2.LINE_AA)
    if outline_bgr is not None and max(outline_bgr) > 2:
        cv2.polylines(
            canvas, [pts], True, outline_bgr, outline_thickness, lineType=cv2.LINE_AA
        )


# ---------------------------------------------------------------------------
# Pre-rendered Entities
# ---------------------------------------------------------------------------
@dataclass
class LetterEntity:
    char: str
    index: int
    target_x: float
    target_y: float
    launch_time: float
    flight_dur: float
    ctrl_offset_x: float
    ctrl_y: float
    wobble_amp_x: float
    wobble_amp_rot: float
    wobble_freq: float
    mouth_jitter_x: float
    body_mask: np.ndarray
    core_mask: np.ndarray
    sprite_size: int


@dataclass
class BurstHeart:
    launch_time: float
    lifetime: float
    start_jitter_x: float
    vx: float
    vy: float
    sway_amp: float
    sway_freq: float
    sway_phase: float
    rot_base: float
    rot_amp: float
    rot_freq: float
    radius: float
    color_bgr: Tuple[float, float, float]
    rim_bgr: Tuple[float, float, float]
    twinkle_phase: float


@dataclass
class BeadHeart:
    index: int
    rank: int
    target_x: float
    target_y: float
    launch_time: float
    flight_dur: float
    ctrl_x: float
    ctrl_y: float
    mouth_jitter_x: float
    tilt_sign: float
    color_bgr: Tuple[float, float, float]


@dataclass
class Sparkle:
    x: float
    y: float
    vy: float
    sway_amp: float
    sway_freq: float
    phase: float
    size: int
    brightness: float
    color_bgr: Tuple[float, float, float]


def create_letter_sprite(ch: str) -> Tuple[np.ndarray, np.ndarray, int]:
    """Pre-render a bold letter mask + inner bright core filament mask."""
    (tw, th), baseline = cv2.getTextSize(ch, FONT_FACE, FONT_SCALE, FONT_THICKNESS)
    side = int(max(tw, th + baseline) * 1.85) + 28
    # Keep even side dimension for clean centering
    if side % 2 == 1:
        side += 1

    body = np.zeros((side, side), dtype=np.uint8)
    core = np.zeros((side, side), dtype=np.uint8)
    ox = (side - tw) // 2
    oy = (side + th) // 2 - 1

    cv2.putText(
        body, ch, (ox, oy), FONT_FACE, FONT_SCALE, 255, FONT_THICKNESS + 2, cv2.LINE_AA
    )
    cv2.putText(
        core, ch, (ox, oy), FONT_FACE, FONT_SCALE, 255, max(2, FONT_THICKNESS - 2), cv2.LINE_AA
    )
    return (
        body.astype(np.float32) * (1.0 / 255.0),
        core.astype(np.float32) * (1.0 / 255.0),
        side,
    )


def layout_letters() -> List[LetterEntity]:
    """Compute exact centered positions and Bézier flights for 'I LOVE' / 'YOU'."""
    rows = [(ROW_TOP_TEXT, ROW_TOP_Y), (ROW_BOT_TEXT, ROW_BOT_Y)]
    entries: List[Tuple[str, float, float]] = []

    for text, cy in rows:
        advances: List[float] = []
        for ch in text:
            if ch == " ":
                advances.append(SPACE_ADVANCE)
            else:
                (tw, _), _ = cv2.getTextSize(ch, FONT_FACE, FONT_SCALE, FONT_THICKNESS)
                advances.append(float(tw))
        total_w = sum(advances) + LETTER_TRACKING * max(0, len(text) - 1)
        cursor_x = WIDTH * 0.5 - total_w * 0.5
        for ch, adv in zip(text, advances):
            if ch != " ":
                entries.append((ch, cursor_x + adv * 0.5, cy))
            cursor_x += adv + LETTER_TRACKING

    # 8 letters launch across 4.60s -> 6.56s, landing by ~7.71s, settled by 8.20s
    letters: List[LetterEntity] = []
    side_swings = [-145.0, 128.0, -108.0, 138.0, -118.0, 112.0, -135.0, 122.0]
    mouth_offsets = [-14.0, 10.0, -6.0, 13.0, -10.0, 8.0, -12.0, 11.0]

    for i, (ch, tx, ty) in enumerate(entries):
        body, core, side = create_letter_sprite(ch)
        launch_time = PHASE3_START + i * 0.28
        flight_dur = 1.15
        # Control point biases gracefully outward so letters fan into place
        ctrl_offset = (tx - ENV_CX) * 0.55 + side_swings[i] * 0.55
        ctrl_y = lerp(ENV_OPEN_Y - 85.0, ty, 0.58) - (26.0 if i < 5 else 18.0)
        letters.append(
            LetterEntity(
                char=ch,
                index=i,
                target_x=tx,
                target_y=ty,
                launch_time=launch_time,
                flight_dur=flight_dur,
                ctrl_offset_x=ctrl_offset,
                ctrl_y=ctrl_y,
                wobble_amp_x=16.0 if i % 2 == 0 else -16.0,
                wobble_amp_rot=18.0 if i % 2 == 0 else -18.0,
                wobble_freq=2.6,
                mouth_jitter_x=mouth_offsets[i],
                body_mask=body,
                core_mask=core,
                sprite_size=side,
            )
        )
    return letters


def blend_letter_sprite(
    canvas: np.ndarray,
    entity: LetterEntity,
    cx: float,
    cy: float,
    scale: float,
    angle_deg: float,
    body_bgr: Tuple[float, float, float],
    core_bgr: Tuple[float, float, float],
    alpha: float,
) -> None:
    """Warp & additive-composite a pre-rendered glowing letter into the canvas."""
    if alpha <= 0.01 or scale <= 0.04:
        return
    s = entity.sprite_size
    half = s * 0.5
    mat = cv2.getRotationMatrix2D((half, half), angle_deg, scale)
    warped_body = cv2.warpAffine(
        entity.body_mask, mat, (s, s), flags=cv2.INTER_LINEAR, borderValue=0.0
    )
    warped_core = cv2.warpAffine(
        entity.core_mask, mat, (s, s), flags=cv2.INTER_LINEAR, borderValue=0.0
    )

    x0 = int(round(cx - half))
    y0 = int(round(cy - half))
    x1 = x0 + s
    y1 = y0 + s

    # Clip cleanly against canvas edges
    cx0 = max(0, x0)
    cy0 = max(0, y0)
    cx1 = min(WIDTH, x1)
    cy1 = min(HEIGHT, y1)
    if cx1 <= cx0 or cy1 <= cy0:
        return

    sx0 = cx0 - x0
    sy0 = cy0 - y0
    sx1 = sx0 + (cx1 - cx0)
    sy1 = sy0 + (cy1 - cy0)

    b_mask = (warped_body[sy0:sy1, sx0:sx1] * alpha)[:, :, None]
    c_mask = (warped_core[sy0:sy1, sx0:sx1] * alpha)[:, :, None]

    roi = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
    b_col = np.array(body_bgr, dtype=np.float32)
    c_col = np.array(core_bgr, dtype=np.float32)
    # Composite rich neon body then hot white-pink filament core
    roi = roi * (1.0 - np.clip(b_mask, 0.0, 1.0)) + b_mask * b_col
    roi += c_mask * (c_col - b_col * 0.35)
    canvas[cy0:cy1, cx0:cx1] = np.clip(roi, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Main Renderer
# ---------------------------------------------------------------------------
class LoveLetterRenderer:
    def __init__(self) -> None:
        self.rng = np.random.default_rng(20260214)

        # Pre-rendered ASCII mask bank and reusable buffers
        self.glyphs = build_ascii_glyph_bank()
        self.vignette_scan = build_vignette_scanlines()
        self.scene = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.unit_heart = make_unit_heart_polygon(36)

        # High-res heart outline curve for the faint glowing ribbon behind beads
        raw_ribbon = sample_heart_arc_length(220, start_theta=math.pi)
        self.ribbon_pts = np.column_stack(
            (
                HEART_CX + raw_ribbon[:, 0] * HEART_SCALE,
                HEART_CY + raw_ribbon[:, 1] * HEART_SCALE,
            )
        ).astype(np.float32)

        # Letters ("I LOVE" / "YOU")
        self.letters = layout_letters()

        # 44 heart beads evenly spaced along the parametric heart outline
        self.beads = self._create_beads()

        # 45 random heart burst particles
        self.burst_hearts = self._create_burst_hearts()

        # Ambient background sparkles & framing sparkles
        self.ambient_sparkles = self._create_ambient_sparkles()
        self.frame_sparkles = self._create_frame_sparkles()

    def _create_beads(self) -> List[BeadHeart]:
        raw = sample_heart_arc_length(NUM_BEAD_HEARTS, start_theta=math.pi)
        palette = [
            (205.0, 52.0, 255.0),  # vivid hot magenta-pink
            (238.0, 62.0, 245.0),  # electric orchid
            (182.0, 48.0, 255.0),  # neon rose
        ]
        beads: List[BeadHeart] = []
        for i in range(NUM_BEAD_HEARTS):
            tx = float(HEART_CX + raw[i, 0] * HEART_SCALE)
            ty = float(HEART_CY + raw[i, 1] * HEART_SCALE)
            # Symmetric pair ranking: 0 = bottom tip, 1..21 = side pairs, 22 = cusp
            rank = min(i, NUM_BEAD_HEARTS - i)
            launch_time = 4.82 + rank * 0.125
            flight_dur = 1.22

            # Flare Bézier control point outward around the "I LOVE YOU" text
            side_sign = 0.0
            if i != 0 and i != NUM_BEAD_HEARTS // 2:
                side_sign = 1.0 if tx >= HEART_CX else -1.0
            flare_x = side_sign * (155.0 + 75.0 * (rank / 22.0))
            if rank == 0:
                ctrl_x = HEART_CX + 18.0
                ctrl_y = 492.0
            elif rank == NUM_BEAD_HEARTS // 2:
                ctrl_x = HEART_CX - 34.0
                ctrl_y = 265.0
            else:
                ctrl_x = lerp(ENV_CX, tx, 0.55) + flare_x * 0.55
                ctrl_y = lerp(ENV_OPEN_Y - 55.0, ty, 0.45) + 38.0

            col = palette[i % len(palette)]
            beads.append(
                BeadHeart(
                    index=i,
                    rank=rank,
                    target_x=tx,
                    target_y=ty,
                    launch_time=launch_time,
                    flight_dur=flight_dur,
                    ctrl_x=ctrl_x,
                    ctrl_y=ctrl_y,
                    mouth_jitter_x=float(self.rng.uniform(-16.0, 16.0)),
                    tilt_sign=-1.0 if side_sign < 0 else 1.0,
                    color_bgr=col,
                )
            )
        return beads

    def _create_burst_hearts(self) -> List[BurstHeart]:
        palette = [
            ((155.0, 42.0, 255.0), (245.0, 165.0, 255.0)),  # neon rose
            ((205.0, 58.0, 255.0), (255.0, 185.0, 255.0)),  # hot magenta
            ((250.0, 82.0, 232.0), (255.0, 200.0, 255.0)),  # electric orchid
            ((255.0, 108.0, 198.0), (255.0, 215.0, 248.0)), # lavender pink
            ((135.0, 34.0, 248.0), (235.0, 150.0, 255.0)),  # deep ruby pink
        ]
        hearts: List[BurstHeart] = []
        for i in range(NUM_BURST_HEARTS):
            # First energetic fountain (30 hearts), then gentler trailing drift (15)
            if i < 30:
                launch_time = float(self.rng.uniform(4.80, 6.95))
                speed_y = float(self.rng.uniform(155.0, 265.0))
                spread_x = float(self.rng.uniform(-148.0, 148.0))
                lifetime = float(self.rng.uniform(3.2, 5.1))
            else:
                launch_time = float(self.rng.uniform(7.0, 13.8))
                speed_y = float(self.rng.uniform(118.0, 205.0))
                spread_x = float(self.rng.uniform(-118.0, 118.0))
                lifetime = float(self.rng.uniform(3.6, 5.6))

            col, rim = palette[int(self.rng.integers(0, len(palette)))]
            hearts.append(
                BurstHeart(
                    launch_time=launch_time,
                    lifetime=lifetime,
                    start_jitter_x=float(self.rng.uniform(-20.0, 20.0)),
                    vx=spread_x,
                    vy=-speed_y,
                    sway_amp=float(self.rng.uniform(10.0, 28.0)),
                    sway_freq=float(self.rng.uniform(1.8, 3.6)),
                    sway_phase=float(self.rng.uniform(0.0, 2.0 * math.pi)),
                    rot_base=float(self.rng.uniform(-0.22, 0.22)),
                    rot_amp=float(self.rng.uniform(0.14, 0.34)),
                    rot_freq=float(self.rng.uniform(2.0, 3.8)),
                    radius=float(self.rng.uniform(6.2, 12.8)),
                    color_bgr=col,
                    rim_bgr=rim,
                    twinkle_phase=float(self.rng.uniform(0.0, 2.0 * math.pi)),
                )
            )
        return hearts

    def _create_ambient_sparkles(self) -> List[Sparkle]:
        palette = [
            (185.0, 50.0, 215.0),
            (225.0, 82.0, 240.0),
            (145.0, 42.0, 235.0),
            (245.0, 115.0, 210.0),
        ]
        sparkles: List[Sparkle] = []
        for _ in range(NUM_AMBIENT_SPARKLES):
            sparkles.append(
                Sparkle(
                    x=float(self.rng.uniform(16.0, WIDTH - 16.0)),
                    y=float(self.rng.uniform(0.0, HEIGHT)),
                    vy=float(self.rng.uniform(9.0, 24.0)),
                    sway_amp=float(self.rng.uniform(4.0, 14.0)),
                    sway_freq=float(self.rng.uniform(0.4, 1.1)),
                    phase=float(self.rng.uniform(0.0, 2.0 * math.pi)),
                    size=int(self.rng.choice([2, 3, 4])),
                    brightness=float(self.rng.uniform(0.28, 0.65)),
                    color_bgr=palette[int(self.rng.integers(0, len(palette)))],
                )
            )
        return sparkles

    def _create_frame_sparkles(self) -> List[Sparkle]:
        """Twinkling star sparkles orbiting loosely around the finished heart."""
        sparkles: List[Sparkle] = []
        for _ in range(NUM_FRAME_SPARKLES):
            theta = float(self.rng.uniform(0.0, 2.0 * math.pi))
            hx, hy = heart_point(theta)
            radial = float(self.rng.uniform(1.10, 1.32))
            sparkles.append(
                Sparkle(
                    x=HEART_CX + hx * HEART_SCALE * radial,
                    y=HEART_CY + hy * HEART_SCALE * radial,
                    vy=0.0,
                    sway_amp=float(self.rng.uniform(3.0, 8.0)),
                    sway_freq=float(self.rng.uniform(1.2, 2.4)),
                    phase=float(self.rng.uniform(0.0, 2.0 * math.pi)),
                    size=int(self.rng.choice([3, 4, 5])),
                    brightness=float(self.rng.uniform(0.55, 1.0)),
                    color_bgr=(238.0, 130.0, 255.0),
                )
            )
        return sparkles

    # ------------------------------------------------------------------
    # Envelope Kinematics
    # ------------------------------------------------------------------
    def _envelope_state(
        self, t: float
    ) -> Tuple[float, float, float, float, float, float, float]:
        """
        Return (cx, cy, sx, sy, tilt_rad, flap_angle_rad, seal_alpha).
        """
        cx = ENV_CX
        flap_angle = 0.0
        seal_alpha = 1.0
        sx = 1.0
        sy = 1.0

        if t < PHASE1_END:
            # Phase 1: Damped spring-bounce entry from below bottom edge
            decay = math.exp(-1.90 * t)
            spring_cos = math.cos(4.65 * t)
            spring_sin = math.sin(4.65 * t)
            cy = ENV_HERO_Y + (ENV_START_Y - ENV_HERO_Y) * decay * spring_cos

            # Gentle idle float fades in as spring settles
            bob_blend = smoothstep((t - 1.1) / 1.4)
            cy += 7.0 * bob_blend * math.sin(2.15 * t)

            # Subtle squash & stretch linked to vertical spring motion
            vel_term = decay * (1.90 * spring_cos + 4.65 * spring_sin)
            squash = clamp(vel_term * 0.022, -0.06, 0.06)
            sx = 1.0 + squash
            sy = 1.0 - squash

            # Subtle damped arrival wobble settling into a gentle floating tilt
            arrival_tilt = -12.0 * math.exp(-1.85 * t) * math.cos(3.75 * t + 0.35)
            float_tilt = 2.9 * bob_blend * math.sin(1.85 * t - 0.4)
            tilt_rad = math.radians(arrival_tilt + float_tilt)

        elif t < PHASE2_END:
            # Phase 2: Flap rotates open with elastic overshoot; envelope shrinks & drops
            u = (t - PHASE1_END) / (PHASE2_END - PHASE1_END)
            flap_progress = ease_out_elastic_flap(u)
            flap_angle = flap_progress * math.pi

            # Slight delayed ease down makes flap opening feel expressive & natural
            shift_u = ease_in_out_cubic((u - 0.08) / 0.92)
            start_bob = 7.0 * math.sin(2.15 * PHASE1_END)
            start_y = ENV_HERO_Y + start_bob
            cy = lerp(start_y, ENV_OPEN_Y, shift_u)

            sc = lerp(1.0, ENV_OPEN_SCALE, shift_u)
            sx = sc
            sy = sc

            start_tilt = 2.9 * math.sin(1.85 * PHASE1_END - 0.4)
            tilt_rad = math.radians(lerp(start_tilt, 0.0, shift_u))

            # Heart seal fades gracefully before the flap flips past vertical
            seal_alpha = clamp(1.0 - smoothstep((flap_angle - 0.14 * math.pi) / (0.34 * math.pi)))

        else:
            # Phases 3-5: Open envelope rests low with subtle living float
            flap_angle = math.pi
            seal_alpha = 0.0
            bob_t = t - PHASE2_END
            cy = ENV_OPEN_Y + 3.2 * math.sin(1.65 * bob_t)
            sx = ENV_OPEN_SCALE
            sy = ENV_OPEN_SCALE
            tilt_rad = math.radians(1.15 * math.sin(1.15 * bob_t))

        return cx, cy, sx, sy, tilt_rad, flap_angle, seal_alpha

    # ------------------------------------------------------------------
    # Drawing Helpers
    # ------------------------------------------------------------------
    def _env_to_world(
        self,
        lx: float,
        ly: float,
        cx: float,
        cy: float,
        sx: float,
        sy: float,
        cos_a: float,
        sin_a: float,
    ) -> Tuple[float, float]:
        px = lx * sx
        py = ly * sy
        return (cx + px * cos_a - py * sin_a, cy + px * sin_a + py * cos_a)

    def _poly_pts(
        self,
        local_pts: List[Tuple[float, float]],
        cx: float,
        cy: float,
        sx: float,
        sy: float,
        cos_a: float,
        sin_a: float,
    ) -> np.ndarray:
        world = [
            self._env_to_world(px, py, cx, cy, sx, sy, cos_a, sin_a)
            for px, py in local_pts
        ]
        return np.array(world, dtype=np.int32).reshape((-1, 1, 2))

    def _draw_ambient_sparkles(self, t: float) -> None:
        for sp in self.ambient_sparkles:
            y = (sp.y - t * sp.vy) % HEIGHT
            x = sp.x + sp.sway_amp * math.sin(t * sp.sway_freq + sp.phase)
            twinkle = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * 2.8 + sp.phase * 2.0))
            val = sp.brightness * twinkle
            col = scale_color(sp.color_bgr, val)
            ix, iy = int(round(x)), int(round(y))
            if 2 <= ix < WIDTH - 2 and 2 <= iy < HEIGHT - 2:
                cv2.circle(self.scene, (ix, iy), sp.size, col, -1, lineType=cv2.LINE_AA)

    def _draw_envelope_shadow(
        self, cx: float, cy: float, sx: float, sy: float, t: float
    ) -> None:
        shadow_y = cy + ENV_H * 0.5 * sy + 24.0 * sy
        if shadow_y > HEIGHT + 40:
            return
        pulse = 0.85 + 0.15 * math.sin(t * 2.4)
        rx = max(6, int(ENV_W * 0.44 * sx * pulse))
        ry = max(3, int(13.0 * sy))
        cv2.ellipse(
            self.scene,
            (int(cx), int(shadow_y)),
            (rx, ry),
            0.0,
            0.0,
            360.0,
            scale_color((145.0, 22.0, 175.0), 0.35),
            -1,
            lineType=cv2.LINE_AA,
        )

    def _draw_envelope_flap(
        self,
        cx: float,
        cy: float,
        sx: float,
        sy: float,
        cos_a: float,
        sin_a: float,
        flap_angle: float,
        seal_alpha: float,
        t: float,
        draw_back_side: bool,
    ) -> None:
        is_back = flap_angle >= math.pi * 0.5
        if is_back != draw_back_side:
            return

        hw = ENV_W * 0.5
        hh = ENV_H * 0.5
        flap_len = ENV_H * 0.59

        # Subtle 2.5D perspective hinge around top edge y = -hh
        ca = math.cos(flap_angle)
        sa = math.sin(flap_angle)
        cam_d = 540.0
        tip_z = flap_len * sa * 0.55
        persp = cam_d / max(180.0, cam_d - tip_z)
        tip_y = -hh + flap_len * ca * persp
        # Slight widening at mid-swing adds convincing 3D depth
        left_x = -hw * (1.0 + 0.03 * max(0.0, sa))
        right_x = hw * (1.0 + 0.03 * max(0.0, sa))

        flap_poly = self._poly_pts(
            [(left_x, -hh), (right_x, -hh), (0.0, tip_y)],
            cx,
            cy,
            sx,
            sy,
            cos_a,
            sin_a,
        )

        if is_back:
            # Inner lining of open flap (deep velvet violet-magenta)
            fill_col = (128, 22, 118)
            edge_col = (242, 92, 232)
        else:
            # Outer front-facing flap (bright luminous purple-magenta)
            fill_col = (212, 56, 182)
            edge_col = (255, 138, 245)

        cv2.fillPoly(self.scene, [flap_poly], fill_col, lineType=cv2.LINE_AA)
        edge_w = max(2, int(round(3.5 * sx)))
        cv2.polylines(
            self.scene, [flap_poly], True, edge_col, edge_w, lineType=cv2.LINE_AA
        )

        # Glowing heart seal on the closed flap
        if not is_back and seal_alpha > 0.02:
            seal_ly = -hh + (tip_y + hh) * 0.88
            wx, wy = self._env_to_world(0.0, seal_ly, cx, cy, sx, sy, cos_a, sin_a)
            beat = heartbeat_pulse(t, period=1.35)
            # Scale vertically with cos(angle) slightly for believable flap foreshortening
            seal_r = (21.5 + 3.8 * beat) * sx * (0.45 + 0.55 * max(0.0, ca))
            # Outer wax-seal halo disc
            wax_r = max(2, int(round(seal_r * 1.18)))
            wax_col = scale_color((175.0, 25.0, 255.0), 0.72 * seal_alpha)
            cv2.circle(
                self.scene,
                (int(round(wx)), int(round(wy))),
                wax_r,
                wax_col,
                -1,
                lineType=cv2.LINE_AA,
            )
            wax_rim = scale_color((255.0, 128.0, 255.0), (0.65 + 0.35 * beat) * seal_alpha)
            cv2.circle(
                self.scene,
                (int(round(wx)), int(round(wy))),
                wax_r,
                wax_rim,
                max(1, int(round(2.0 * sx))),
                lineType=cv2.LINE_AA,
            )
            # Glowing neon heart emblem on seal
            heart_col = lerp_color(
                (215.0, 62.0, 255.0), (255.0, 185.0, 255.0), beat * 0.65
            )
            heart_col = scale_color(heart_col, seal_alpha)
            core_col = scale_color((255.0, 225.0, 255.0), (0.65 + 0.35 * beat) * seal_alpha)
            draw_heart(
                self.scene,
                self.unit_heart,
                wx,
                wy,
                seal_r * 0.78,
                math.atan2(sin_a, cos_a),
                heart_col,
                outline_bgr=core_col,
                outline_thickness=max(1, int(round(2.0 * sx))),
            )

    def _draw_envelope_back(
        self,
        cx: float,
        cy: float,
        sx: float,
        sy: float,
        cos_a: float,
        sin_a: float,
    ) -> None:
        hw = ENV_W * 0.5
        hh = ENV_H * 0.5
        back = self._poly_pts(
            [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)],
            cx,
            cy,
            sx,
            sy,
            cos_a,
            sin_a,
        )
        # Deep dark plum interior so emerging neon letters & hearts pop sharply
        cv2.fillPoly(self.scene, [back], (62, 10, 74), lineType=cv2.LINE_AA)
        # Subtle warm interior rim inside top opening
        inner_top = self._poly_pts(
            [(-hw * 0.92, -hh), (hw * 0.92, -hh), (0.0, -hh + ENV_H * 0.30)],
            cx,
            cy,
            sx,
            sy,
            cos_a,
            sin_a,
        )
        cv2.fillPoly(self.scene, [inner_top], (88, 16, 98), lineType=cv2.LINE_AA)

    def _draw_envelope_front(
        self,
        cx: float,
        cy: float,
        sx: float,
        sy: float,
        cos_a: float,
        sin_a: float,
    ) -> None:
        hw = ENV_W * 0.5
        hh = ENV_H * 0.5
        seam_y = ENV_H * 0.03
        tip_y = -ENV_H * 0.04
        edge_w = max(2, int(round(3.0 * sx)))

        left_tri = self._poly_pts(
            [(-hw, -hh), (-hw, hh), (0.0, seam_y)],
            cx,
            cy,
            sx,
            sy,
            cos_a,
            sin_a,
        )
        right_tri = self._poly_pts(
            [(hw, -hh), (hw, hh), (0.0, seam_y)],
            cx,
            cy,
            sx,
            sy,
            cos_a,
            sin_a,
        )
        bottom_tri = self._poly_pts(
            [(-hw, hh), (hw, hh), (0.0, tip_y)],
            cx,
            cy,
            sx,
            sy,
            cos_a,
            sin_a,
        )

        # Side folds (shaded purple-magenta for subtle origami volume)
        cv2.fillPoly(self.scene, [left_tri], (182, 36, 152), lineType=cv2.LINE_AA)
        cv2.fillPoly(self.scene, [right_tri], (160, 28, 138), lineType=cv2.LINE_AA)
        cv2.polylines(
            self.scene, [left_tri], True, (242, 92, 224), edge_w, lineType=cv2.LINE_AA
        )
        cv2.polylines(
            self.scene, [right_tri], True, (236, 86, 218), edge_w, lineType=cv2.LINE_AA
        )

        # Front bottom triangle fold (brightest body surface)
        cv2.fillPoly(self.scene, [bottom_tri], (218, 58, 186), lineType=cv2.LINE_AA)
        cv2.polylines(
            self.scene,
            [bottom_tri],
            True,
            (255, 128, 240),
            edge_w,
            lineType=cv2.LINE_AA,
        )

        # Crisp luminous outer frame
        outer = self._poly_pts(
            [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)],
            cx,
            cy,
            sx,
            sy,
            cos_a,
            sin_a,
        )
        cv2.polylines(
            self.scene,
            [outer],
            True,
            (255, 150, 248),
            max(2, int(round(3.6 * sx))),
            lineType=cv2.LINE_AA,
        )

    def _draw_letters(
        self,
        t: float,
        mouth_cx: float,
        mouth_y: float,
        emerging_pass: bool,
    ) -> None:
        if t < PHASE3_START:
            return

        for ent in self.letters:
            age = t - ent.launch_time
            if age < 0.0:
                continue

            u = age / ent.flight_dur
            p0 = (mouth_cx + ent.mouth_jitter_x, mouth_y + 20.0)
            p2 = (ent.target_x, ent.target_y)
            p1 = (ENV_CX + ent.ctrl_offset_x, ent.ctrl_y)

            if u < 1.0:
                s = ease_out_cubic(u)
                bx, by = quad_bezier(p0, p1, p2, s)
                is_emerging = by > mouth_y - 10.0 and u < 0.35
                if is_emerging != emerging_pass:
                    continue

                # Slight lateral & rotational wobble during flight
                wob_env = math.sin(u * math.pi)
                bx += ent.wobble_amp_x * wob_env * math.sin(
                    u * math.pi * ent.wobble_freq
                )
                angle_deg = ent.wobble_amp_rot * wob_env * math.sin(
                    u * math.pi * (ent.wobble_freq * 0.85)
                )
                scale = lerp(0.28, 1.0, ease_out_back(u, overshoot=1.08))
                alpha = smoothstep(u / 0.10)
                body_bgr = lerp_color((225.0, 75.0, 255.0), (236.0, 125.0, 255.0), s)
                core_bgr = (255.0, 215.0, 255.0)

                # Subtle sparkling Bézier trail while flying above envelope mouth
                if not is_emerging:
                    for k in range(1, 5):
                        tu = max(0.0, u - k * 0.042)
                        ts = ease_out_cubic(tu)
                        tx, ty = quad_bezier(p0, p1, p2, ts)
                        if ty < mouth_y - 4.0:
                            r = max(1, 5 - k)
                            tc = scale_color((220.0, 82.0, 255.0), (1.0 - k * 0.22) * 0.85)
                            cv2.circle(
                                self.scene,
                                (int(round(tx)), int(round(ty))),
                                r,
                                tc,
                                -1,
                                lineType=cv2.LINE_AA,
                            )
            else:
                if emerging_pass:
                    continue
                # Settled: quick landing wobble + gentle living heartbeat pulse
                post = age - ent.flight_dur
                settle = math.exp(-6.5 * post)
                pop = 1.0 + 0.13 * math.sin(post * 12.5) * settle
                angle_deg = 7.5 * math.sin(post * 11.0) * settle

                pulse_wave = 0.5 + 0.5 * math.sin(
                    2.0 * math.pi * (t - 7.7) / 1.9 - ent.index * 0.26
                )
                hb = heartbeat_pulse(t, period=1.55)
                scale = pop * (1.0 + 0.038 * pulse_wave + 0.032 * hb)
                bx = ent.target_x
                by = ent.target_y - 2.2 * math.sin(1.9 * t + ent.index * 0.45)
                alpha = 1.0
                glow_mix = clamp(0.45 * pulse_wave + 0.55 * hb)
                body_bgr = lerp_color(
                    (226.0, 96.0, 255.0), (255.0, 172.0, 255.0), glow_mix * 0.72
                )
                core_bgr = lerp_color(
                    (255.0, 200.0, 255.0), (255.0, 245.0, 255.0), glow_mix
                )

            blend_letter_sprite(
                self.scene,
                ent,
                bx,
                by,
                scale,
                angle_deg,
                body_bgr,
                core_bgr,
                alpha,
            )

    def _wave_phase_norm(self, t: float) -> float:
        """Normalized wave progress [0, 1) shared by beads and heart ribbon."""
        return ((t - 4.9) * (19.5 / NUM_BEAD_HEARTS)) % 1.0

    def _heart_wave_pulse(self, idx: int, t: float) -> float:
        """Continuous travelling neon pulse wave running around the 44 heart beads."""
        wave_u = self._wave_phase_norm(t)
        pos_u = idx / float(NUM_BEAD_HEARTS)
        sigma_u = 3.1 / float(NUM_BEAD_HEARTS)

        d1 = abs(pos_u - wave_u)
        d1 = min(d1, 1.0 - d1)
        d2 = abs(pos_u - ((wave_u + 0.5) % 1.0))
        d2 = min(d2, 1.0 - d2)

        w1 = math.exp(-0.5 * (d1 / sigma_u) ** 2)
        w2 = 0.48 * math.exp(-0.5 * (d2 / sigma_u) ** 2)
        return clamp(w1 + w2, 0.0, 1.0)

    def _draw_heart_ribbon(self, t: float) -> None:
        """Faint glowing parametric heart filament connecting the landed beads."""
        if t < 6.0:
            return
        n_seg = len(self.ribbon_pts)
        # Smooth overall reveal as the 44 beads lock around the outline
        reveal = smoothstep((t - 6.0) / 2.9)
        if reveal <= 0.01:
            return

        hb = heartbeat_pulse(t, period=1.55)
        swell = 1.0 + 0.022 * hb
        wave_u = self._wave_phase_norm(t)
        wave_u2 = (wave_u + 0.5) % 1.0
        sigma_u = 3.1 / float(NUM_BEAD_HEARTS)

        for i in range(n_seg):
            p_a = self.ribbon_pts[i]
            p_b = self.ribbon_pts[(i + 1) % n_seg]
            # Symmetric reveal from bottom tip (i=0) upward to cusp (i=n_seg//2)
            sym_frac = min(i, n_seg - i) / (n_seg * 0.5)
            seg_vis = smoothstep((reveal * 1.18 - sym_frac) / 0.22)
            if seg_vis <= 0.02:
                continue

            pos_u = i / float(n_seg)
            d1 = abs(pos_u - wave_u)
            d1 = min(d1, 1.0 - d1)
            d2 = abs(pos_u - wave_u2)
            d2 = min(d2, 1.0 - d2)
            pulse = clamp(
                math.exp(-0.5 * (d1 / sigma_u) ** 2)
                + 0.45 * math.exp(-0.5 * (d2 / sigma_u) ** 2)
            )
            col = lerp_color((118.0, 22.0, 168.0), (255.0, 132.0, 255.0), pulse)
            col = scale_color(col, seg_vis * (0.68 + 0.32 * pulse))

            ax = int(round(HEART_CX + (p_a[0] - HEART_CX) * swell))
            ay = int(round(HEART_CY + (p_a[1] - HEART_CY) * swell))
            bx = int(round(HEART_CX + (p_b[0] - HEART_CX) * swell))
            by = int(round(HEART_CY + (p_b[1] - HEART_CY) * swell))
            cv2.line(
                self.scene,
                (ax, ay),
                (bx, by),
                col,
                2 if pulse < 0.45 else 3,
                lineType=cv2.LINE_AA,
            )

    def _draw_bead_hearts(
        self,
        t: float,
        mouth_cx: float,
        mouth_y: float,
        emerging_pass: bool,
    ) -> None:
        if t < PHASE4_START:
            return
        hb = heartbeat_pulse(t, period=1.55)
        swell = 1.0 + 0.022 * hb

        for bead in self.beads:
            age = t - bead.launch_time
            if age < 0.0:
                continue

            u = age / bead.flight_dur
            if u < 1.0:
                s = ease_out_cubic(u)
                p0 = (mouth_cx + bead.mouth_jitter_x, mouth_y + 18.0)
                p1 = (bead.ctrl_x, bead.ctrl_y)
                p2 = (
                    HEART_CX + (bead.target_x - HEART_CX) * swell,
                    HEART_CY + (bead.target_y - HEART_CY) * swell,
                )
                px, py = quad_bezier(p0, p1, p2, s)
                is_emerging = py > mouth_y - 8.0 and u < 0.35
                if is_emerging != emerging_pass:
                    continue

                alpha = smoothstep(u / 0.12)
                radius = lerp(4.2, 8.8, ease_out_back(u, overshoot=1.0))
                angle = bead.tilt_sign * 0.35 * math.sin(u * math.pi)
                col = lerp_color(bead.color_bgr, (255.0, 175.0, 255.0), 0.25 * (1.0 - s))
                rim = (255.0, 205.0, 255.0)
                # Subtle streak dot behind flying heart bead
                if not is_emerging:
                    tu = max(0.0, u - 0.055)
                    tx, ty = quad_bezier(p0, p1, p2, ease_out_cubic(tu))
                    if ty < mouth_y - 4.0:
                        cv2.circle(
                            self.scene,
                            (int(round(tx)), int(round(ty))),
                            2,
                            scale_color(bead.color_bgr, 0.72),
                            -1,
                            lineType=cv2.LINE_AA,
                        )
            else:
                if emerging_pass:
                    continue
                post = age - bead.flight_dur
                land_blend = smoothstep(post / 0.35)
                pulse = self._heart_wave_pulse(bead.index, t) * land_blend
                pop = 1.0 + 0.18 * math.sin(post * 13.0) * math.exp(-7.0 * post)

                px = HEART_CX + (bead.target_x - HEART_CX) * swell
                py = HEART_CY + (bead.target_y - HEART_CY) * swell
                radius = (8.6 + 3.8 * pulse) * pop
                angle = 0.06 * math.sin(t * 2.2 + bead.index * 0.35)
                alpha = 1.0
                col = lerp_color(
                    bead.color_bgr, (255.0, 212.0, 255.0), pulse * 0.82
                )
                rim = lerp_color(
                    (255.0, 125.0, 248.0), (255.0, 248.0, 255.0), pulse
                )

            draw_heart(
                self.scene,
                self.unit_heart,
                px,
                py,
                radius,
                angle,
                scale_color(col, alpha),
                outline_bgr=scale_color(rim, alpha * 0.9),
                outline_thickness=1,
            )

    def _draw_burst_hearts(
        self,
        t: float,
        mouth_cx: float,
        mouth_y: float,
        emerging_pass: bool,
    ) -> None:
        if t < PHASE4_START:
            return
        for h in self.burst_hearts:
            age = t - h.launch_time
            if age < 0.0 or age > h.lifetime:
                continue

            u = age / h.lifetime

            # Horizontal velocity decays gracefully with air drag + gentle flutter
            drag_x = (1.0 - math.exp(-1.25 * age)) / 1.25
            drag_y = (1.0 - math.exp(-0.52 * age)) / 0.52
            x = (
                mouth_cx
                + h.start_jitter_x
                + h.vx * drag_x
                + h.sway_amp * math.sin(h.sway_freq * age + h.sway_phase) * smoothstep(u * 3.0)
            )
            # Buoyant upward rise slowing gracefully inside the upper canvas
            y = mouth_y + 14.0 + h.vy * drag_y
            is_emerging = y > mouth_y - 6.0 and u < 0.30
            if is_emerging != emerging_pass:
                continue
            if y < -24.0:
                continue

            fade_in = smoothstep(u / 0.10)
            fade_out = (1.0 - smoothstep((u - 0.35) / 0.65)) ** 1.35
            twinkle = 0.78 + 0.22 * math.sin(t * 7.5 + h.twinkle_phase)
            alpha = fade_in * fade_out * twinkle

            scale = lerp(0.32, 1.05, ease_out_cubic(min(1.0, u * 4.5))) * (1.0 - 0.18 * u)
            angle = h.rot_base + h.rot_amp * math.sin(h.rot_freq * age + h.sway_phase)

            draw_heart(
                self.scene,
                self.unit_heart,
                x,
                y,
                h.radius * scale,
                angle,
                scale_color(h.color_bgr, alpha),
                outline_bgr=scale_color(h.rim_bgr, alpha * 0.9),
                outline_thickness=1,
            )

    def _draw_frame_sparkles(self, t: float) -> None:
        if t < 8.0:
            return
        vis = smoothstep((t - 8.0) / 1.4)
        for sp in self.frame_sparkles:
            tw = max(0.0, math.sin(t * 3.2 + sp.phase * 2.5)) ** 2
            alpha = vis * sp.brightness * tw
            if alpha < 0.08:
                continue
            sx = int(round(sp.x + sp.sway_amp * math.cos(t * sp.sway_freq + sp.phase)))
            sy = int(round(sp.y + sp.sway_amp * math.sin(t * sp.sway_freq + sp.phase)))
            arm = max(2, int(round(sp.size * (0.8 + 0.8 * tw))))
            col = scale_color(sp.color_bgr, alpha)
            cv2.line(self.scene, (sx - arm, sy), (sx + arm, sy), col, 1, cv2.LINE_AA)
            cv2.line(self.scene, (sx, sy - arm), (sx, sy + arm), col, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # ASCII Mask + Gaussian Neon Glow Pipeline
    # ------------------------------------------------------------------
    def _apply_ascii_neon(self, fade: float) -> np.ndarray:
        if fade <= 0.002:
            return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

        # Downsample rendered scene to the monospace cell grid (120 x 90)
        small_u8 = cv2.resize(self.scene, (COLS, ROWS), interpolation=cv2.INTER_AREA)
        small_f = small_u8.astype(np.float32) * (1.0 / 255.0)

        # Perceptual-ish max-channel luminance preserves saturated pink/purple density
        max_ch = np.maximum(
            small_f[:, :, 0], np.maximum(small_f[:, :, 1], small_f[:, :, 2])
        )
        lum = max_ch * 0.72 + small_f.mean(axis=2) * 0.28

        n_chars = len(ASCII_CHARS)
        char_idx = np.clip((lum * (n_chars - 1) + 0.25).astype(np.int32), 0, n_chars - 1)

        # Assemble full 720x720 ASCII mask from pre-rendered glyph bank
        ascii_mask = self.glyphs[char_idx].transpose(0, 2, 1, 3).reshape(HEIGHT, WIDTH)
        active = (lum > 0.035).astype(np.float32)
        active_full = cv2.resize(active, (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST)
        ascii_mask *= active_full

        # Color each ASCII glyph by its cell's rendered color
        cell_colors = cv2.resize(small_f, (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST)
        ascii_layer = cell_colors * (ascii_mask[:, :, None] * 1.42)

        # Tight direct Gaussian bloom + fast downscaled wide neon halo
        glow_tight = cv2.GaussianBlur(ascii_layer, (0, 0), sigmaX=2.8)
        tiny = cv2.resize(ascii_layer, (180, 180), interpolation=cv2.INTER_AREA)
        tiny_glow = cv2.GaussianBlur(tiny, (0, 0), sigmaX=5.2)
        glow_wide = cv2.resize(tiny_glow, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)

        # Blend ASCII layer, subtle smooth shape anchor, and neon glow layers
        scene_f = self.scene.astype(np.float32) * (1.0 / 255.0)
        comp = ascii_layer * 1.05 + scene_f * 0.14 + glow_tight * 0.62 + glow_wide * 0.88

        # Gentle shoulder tone mapping keeps pink/purple hues rich instead of clipping
        comp = (comp * 1.30) / (1.0 + 0.36 * comp)
        comp *= self.vignette_scan
        if fade < 0.999:
            comp *= fade

        return np.clip(comp * 255.0, 0.0, 255.0).astype(np.uint8)

    # ------------------------------------------------------------------
    # Public Frame Entry Point
    # ------------------------------------------------------------------
    def render(self, t: float) -> np.ndarray:
        t = t % LOOP_DURATION
        self.scene.fill(0)

        # Phase 5: Smooth fade to black before looping (20.5s - 22.0s)
        fade = 1.0
        if t >= PHASE5_START:
            fade = 1.0 - smoothstep((t - PHASE5_START) / (LOOP_DURATION - PHASE5_START))

        self._draw_ambient_sparkles(t)

        cx, cy, sx, sy, tilt_rad, flap_angle, seal_alpha = self._envelope_state(t)
        cos_a = math.cos(tilt_rad)
        sin_a = math.sin(tilt_rad)
        mouth_cx, mouth_y = self._env_to_world(
            0.0, -ENV_H * 0.5, cx, cy, sx, sy, cos_a, sin_a
        )

        # Soft floating magenta shadow underneath envelope
        self._draw_envelope_shadow(cx, cy, sx, sy, t)

        # Open flap renders behind the envelope mouth & emerging objects
        self._draw_envelope_flap(
            cx, cy, sx, sy, cos_a, sin_a, flap_angle, seal_alpha, t, draw_back_side=True
        )

        # Envelope dark interior pocket
        self._draw_envelope_back(cx, cy, sx, sy, cos_a, sin_a)

        # Pass 1: Objects just emerging from inside the envelope (behind front pocket)
        self._draw_burst_hearts(t, mouth_cx, mouth_y, emerging_pass=True)
        self._draw_bead_hearts(t, mouth_cx, mouth_y, emerging_pass=True)
        self._draw_letters(t, mouth_cx, mouth_y, emerging_pass=True)

        # Envelope front folds + outer glowing border
        self._draw_envelope_front(cx, cy, sx, sy, cos_a, sin_a)

        # Closed/closing flap + glowing heart seal render in front
        self._draw_envelope_flap(
            cx, cy, sx, sy, cos_a, sin_a, flap_angle, seal_alpha, t, draw_back_side=False
        )

        # Heart ribbon glow + floating sparkles around completed heart frame
        self._draw_heart_ribbon(t)
        self._draw_frame_sparkles(t)

        # Pass 2: Free-flying & landed burst hearts, 44 heart beads, and "I LOVE YOU"
        self._draw_burst_hearts(t, mouth_cx, mouth_y, emerging_pass=False)
        self._draw_bead_hearts(t, mouth_cx, mouth_y, emerging_pass=False)
        self._draw_letters(t, mouth_cx, mouth_y, emerging_pass=False)

        return self._apply_ascii_neon(fade)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    renderer = LoveLetterRenderer()
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)

    frame_dt = 1.0 / FPS
    start_time = time.perf_counter()
    next_frame_time = start_time

    try:
        while True:
            now = time.perf_counter()
            t = (now - start_time) % LOOP_DURATION
            frame = renderer.render(t)
            cv2.imshow(WINDOW_NAME, frame)

            next_frame_time += frame_dt
            remaining = next_frame_time - time.perf_counter()
            if remaining < -0.1:
                next_frame_time = time.perf_counter()
                remaining = 0.0

            wait_ms = max(1, int(remaining * 1000.0) - 2) if remaining > 0.004 else 1
            key = cv2.waitKey(wait_ms) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) == 0:
                break

            # Fine-grain sleep for accurate 60 FPS pacing on Windows/Linux/macOS
            while time.perf_counter() < next_frame_time - 0.0008:
                time.sleep(0.0005)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
