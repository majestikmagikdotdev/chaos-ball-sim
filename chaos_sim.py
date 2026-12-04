"""
Chaos Ball Draw Simulator — PyScript / Browser
==================================================
Physics core only. Rendering is handled by index.html via PyScript.

No random libraries used during simulation — all chaos emerges
from deterministic nonlinear dynamics. Entropy is injected ONLY
at initialization via a timestamp seed.

Author: Jamil Matheny
"""

import time
from typing import List, Optional

import numpy as np


# =============================================================================
# CONFIGURATION CONSTANTS
# =============================================================================

DRUM_CENTER_X: float = 50.0
DRUM_CENTER_Y: float = 20.0
DRUM_RADIUS: float = 18.0

NUM_BALLS: int = 69
BALL_RADIUS: float = 0.8
BALL_MASS: float = 1.0
MAX_VELOCITY: float = 60.0
DAMPING: float = 0.997
RESTITUTION: float = 0.85

TURBULENCE_AMPLITUDE: float = 160.0
TURBULENCE_FREQUENCIES: np.ndarray = np.array([1.9, 3.1, 5.7, 8.3, 13.1, 17.9, 23.3])
TURBULENCE_PHASE_SCALE: float = 1.8

GRAVITY_STRENGTH: float = 75.0
DRUM_ROTATION_SPEED: float = 7.0

DT: float = 0.005
SUBSTEPS: int = 8
TARGET_FPS: int = 60

EXIT_CHUTE_ANGLE: float = np.pi / 2
EXIT_CHUTE_WIDTH: float = 0.8
EXIT_CHUTE_MIN_SPEED: float = 2.0
EXIT_CHUTE_MAX_SPEED: float = 15.0

NUM_WHITE_BALLS: int = 5
NUM_RED_BALL: int = 1
TOTAL_DRAWS: int = NUM_WHITE_BALLS + NUM_RED_BALL

FIXED_SEED: Optional[int] = None

POSITION_JITTER_MAX: float = 0.5
VELOCITY_JITTER_MAX: float = 2.0

MIN_DRAW_TIME: float = 3.0
DRAW_COOLDOWN: float = 3.0


# =============================================================================
# ENTROPY SEED GENERATOR
# =============================================================================

def generate_seed(fixed_seed: Optional[int] = None) -> int:
    if fixed_seed is not None:
        return fixed_seed
    return time.time_ns()


def create_init_rng(seed: int) -> np.random.Generator:
    masked = abs(seed) & ((1 << 128) - 1)
    return np.random.Generator(np.random.PCG64(masked))


# =============================================================================
# TURBULENCE VECTOR FIELD
# =============================================================================

class TurbulenceField:
    """
    Deterministic, spatially-varying, multi-frequency sinusoidal force field.

    F_x = A · Σ_i sin(ω_i·t + φ·(x·sin(i·ϕ) + y·cos(i·ϕ))) / N
    F_y = A · Σ_i cos(ω_i·t·1.1 + 0.5 + same spatial phase)  / N
    """

    def __init__(
        self,
        amplitude: float = TURBULENCE_AMPLITUDE,
        frequencies: Optional[np.ndarray] = None,
        phase_scale: float = TURBULENCE_PHASE_SCALE,
    ):
        self.amplitude = amplitude
        self.frequencies = (
            frequencies if frequencies is not None
            else TURBULENCE_FREQUENCIES.copy()
        )
        self.phase_scale = phase_scale
        self.num_modes = len(self.frequencies)

        phi = 1.618033988749895
        idx = np.arange(self.num_modes, dtype=np.float64)
        self.mode_sin = np.sin(idx * phi)
        self.mode_cos = np.cos(idx * phi)

    def compute_forces(self, positions: np.ndarray, t: float) -> np.ndarray:
        rel_x = positions[:, 0] - DRUM_CENTER_X
        rel_y = positions[:, 1] - DRUM_CENTER_Y

        spatial = self.phase_scale * (
            np.outer(rel_x, self.mode_sin)
            + np.outer(rel_y, self.mode_cos)
        )
        temporal = self.frequencies[np.newaxis, :] * t
        phase = temporal + spatial

        fx = self.amplitude * np.sum(np.sin(phase), axis=1) / self.num_modes
        fy = self.amplitude * np.sum(
            np.cos(phase * 1.1 + 0.5), axis=1
        ) / self.num_modes

        return np.column_stack((fx, fy))


# =============================================================================
# PHYSICS ENGINE
# =============================================================================

class PhysicsEngine:
    """
    2D drum physics: turbulence + rotating gravity + elastic collisions.
    RNG used ONLY in _initialize_positions(); every step() call is RNG-free.
    """

    def __init__(self, seed: int):
        self.seed = seed
        self.turbulence = TurbulenceField()
        self.time: float = 0.0

        self.positions = np.zeros((NUM_BALLS, 2), dtype=np.float64)
        self.velocities = np.zeros((NUM_BALLS, 2), dtype=np.float64)
        self.masses = np.full(NUM_BALLS, BALL_MASS, dtype=np.float64)
        self.ball_ids = np.arange(1, NUM_BALLS + 1)
        self.active = np.ones(NUM_BALLS, dtype=bool)

        self._initialize_positions(seed)

    def _initialize_positions(self, seed: int):
        rng = create_init_rng(seed)

        golden_angle = np.pi * (3.0 - np.sqrt(5.0))

        pos_jitter = rng.uniform(
            -POSITION_JITTER_MAX, POSITION_JITTER_MAX, size=(NUM_BALLS, 2)
        )
        vel_jitter = rng.uniform(
            -VELOCITY_JITTER_MAX, VELOCITY_JITTER_MAX, size=(NUM_BALLS, 2)
        )
        angle_jitter = rng.uniform(-0.3, 0.3, size=NUM_BALLS)

        idx = np.arange(NUM_BALLS, dtype=np.float64)
        r = DRUM_RADIUS * 0.70 * np.sqrt((idx + 0.5) / NUM_BALLS)
        theta = idx * golden_angle + angle_jitter

        self.positions[:, 0] = DRUM_CENTER_X + r * np.cos(theta)
        self.positions[:, 1] = DRUM_CENTER_Y + r * np.sin(theta)
        self.positions += pos_jitter

        dx = self.positions[:, 0] - DRUM_CENTER_X
        dy = self.positions[:, 1] - DRUM_CENTER_Y
        dist = np.sqrt(dx ** 2 + dy ** 2)
        max_r = DRUM_RADIUS - BALL_RADIUS * 2
        outside = dist > max_r
        if np.any(outside):
            s = max_r / (dist[outside] + 1e-10)
            self.positions[outside, 0] = DRUM_CENTER_X + dx[outside] * s
            self.positions[outside, 1] = DRUM_CENTER_Y + dy[outside] * s

        base_speed = 12.0 + 8.0 * np.sin(idx * 0.7)
        vel_angle = theta + np.pi / 2
        self.velocities[:, 0] = base_speed * np.cos(vel_angle)
        self.velocities[:, 1] = base_speed * np.sin(vel_angle)
        self.velocities += vel_jitter

    def step(self, dt: float):
        active = self.active
        if not np.any(active):
            return

        forces = self.turbulence.compute_forces(self.positions, self.time)
        grav_angle = DRUM_ROTATION_SPEED * self.time
        grav = np.array([
            GRAVITY_STRENGTH * np.sin(grav_angle),
            GRAVITY_STRENGTH * np.cos(grav_angle),
        ])
        forces += grav[np.newaxis, :]
        forces[~active] = 0.0

        acc = forces / self.masses[:, np.newaxis]
        self.velocities[active] += acc[active] * dt
        self.velocities[active] *= DAMPING

        speeds = np.linalg.norm(self.velocities, axis=1)
        too_fast = speeds > MAX_VELOCITY
        clamp = np.where(too_fast, MAX_VELOCITY / (speeds + 1e-10), 1.0)
        self.velocities *= clamp[:, np.newaxis]

        self.positions[active] += self.velocities[active] * dt

        self._resolve_wall_collisions()
        self._resolve_ball_collisions()
        self.time += dt

    def _resolve_wall_collisions(self):
        dx = self.positions[:, 0] - DRUM_CENTER_X
        dy = self.positions[:, 1] - DRUM_CENTER_Y
        dist = np.sqrt(dx ** 2 + dy ** 2)
        max_d = DRUM_RADIUS - BALL_RADIUS

        outside = self.active & (dist > max_d)
        if not np.any(outside):
            return

        nx = dx[outside] / (dist[outside] + 1e-10)
        ny = dy[outside] / (dist[outside] + 1e-10)

        self.positions[outside, 0] = DRUM_CENTER_X + nx * max_d
        self.positions[outside, 1] = DRUM_CENTER_Y + ny * max_d

        vn = self.velocities[outside, 0] * nx + self.velocities[outside, 1] * ny
        reflect = vn > 0
        if np.any(reflect):
            idx_all = np.where(outside)[0]
            idx_ref = idx_all[reflect]
            self.velocities[idx_ref, 0] -= (1 + RESTITUTION) * vn[reflect] * nx[reflect]
            self.velocities[idx_ref, 1] -= (1 + RESTITUTION) * vn[reflect] * ny[reflect]

    def _resolve_ball_collisions(self):
        active_idx = np.where(self.active)[0]
        n = len(active_idx)
        if n < 2:
            return

        pos = self.positions[active_idx]
        vel = self.velocities[active_idx]
        mass = self.masses[active_idx]

        diff = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]
        dist_sq = np.sum(diff ** 2, axis=2)
        min_d = 2 * BALL_RADIUS

        i_arr, j_arr = np.where(np.triu(dist_sq < min_d ** 2, k=1))
        if len(i_arr) == 0:
            return

        for ii, jj in zip(i_arr, j_arr):
            delta = pos[ii] - pos[jj]
            d = np.sqrt(np.sum(delta ** 2))
            if d < 1e-10:
                delta = np.array([1.0, 0.0])
                d = 1.0

            normal = delta / d
            rel_v = vel[ii] - vel[jj]
            vn = np.dot(rel_v, normal)
            if vn > 0:
                continue

            m1, m2 = mass[ii], mass[jj]
            impulse = -(1 + RESTITUTION) * vn / (1 / m1 + 1 / m2)
            vel[ii] += (impulse / m1) * normal
            vel[jj] -= (impulse / m2) * normal

            overlap = min_d - d
            if overlap > 0:
                sep = normal * (overlap / 2 + 0.01)
                pos[ii] += sep
                pos[jj] -= sep

        self.positions[active_idx] = pos
        self.velocities[active_idx] = vel

    def check_exit_chute(self) -> Optional[int]:
        if not np.any(self.active):
            return None

        cx = DRUM_CENTER_X + (DRUM_RADIUS - 1.0) * np.cos(EXIT_CHUTE_ANGLE)
        cy = DRUM_CENTER_Y + (DRUM_RADIUS - 1.0) * np.sin(EXIT_CHUTE_ANGLE)

        dx = self.positions[:, 0] - cx
        dy = self.positions[:, 1] - cy
        dist = np.sqrt(dx ** 2 + dy ** 2)
        speeds = np.linalg.norm(self.velocities, axis=1)

        candidates = (
            self.active
            & (dist < EXIT_CHUTE_WIDTH)
            & (speeds > EXIT_CHUTE_MIN_SPEED)
            & (speeds < EXIT_CHUTE_MAX_SPEED)
        )
        if not np.any(candidates):
            return None

        idx = np.where(candidates)[0]
        closest = idx[np.argmin(dist[candidates])]
        self.active[closest] = False
        self.velocities[closest] = 0.0
        return int(self.ball_ids[closest])

    def reset_for_red_ball(self, drawn_white: List[int]):
        self.active[:] = False
        local_idx = 0
        for i in range(NUM_BALLS):
            bid = int(self.ball_ids[i])
            if bid <= 26 and bid not in drawn_white:
                self.active[i] = True
                angle = local_idx * 0.618 * 2 * np.pi
                self.velocities[i] = [
                    5.0 * np.cos(angle),
                    5.0 * np.sin(angle),
                ]
                r = DRUM_RADIUS * 0.5 * np.sqrt((local_idx + 0.5) / 26)
                self.positions[i] = [
                    DRUM_CENTER_X + r * np.cos(angle),
                    DRUM_CENTER_Y + r * np.sin(angle),
                ]
                local_idx += 1


# =============================================================================
# DRAW MANAGER
# =============================================================================

class DrawManager:
    """
    Manages the two-phase draw sequence.
    Phase 1: 5 white balls from 1-69
    Phase 2: 1 red ball from 1-26
    """

    def __init__(self):
        self.drawn_balls: List[int] = []
        self.phase: str = "white"
        self.last_draw_time: float = -DRAW_COOLDOWN

    @property
    def is_complete(self) -> bool:
        return self.phase == "done"

    def try_draw(self, engine: PhysicsEngine) -> Optional[int]:
        if self.phase == "done":
            return None
        if engine.time < MIN_DRAW_TIME:
            return None
        if (engine.time - self.last_draw_time) < DRAW_COOLDOWN:
            return None

        drawn_id = engine.check_exit_chute()
        if drawn_id is None:
            return None

        if self.phase == "white" and len(self.drawn_balls) < NUM_WHITE_BALLS:
            self.drawn_balls.append(drawn_id)
            self.last_draw_time = engine.time

            if len(self.drawn_balls) == NUM_WHITE_BALLS:
                self.phase = "red_ball"
                engine.reset_for_red_ball(self.drawn_balls)

            return drawn_id

        elif self.phase == "red_ball":
            if drawn_id <= 26:
                self.drawn_balls.append(drawn_id)
                self.last_draw_time = engine.time
                self.phase = "done"
                return drawn_id
            else:
                idx = np.where(engine.ball_ids == drawn_id)[0]
                if len(idx):
                    engine.active[idx[0]] = False
                    engine.velocities[idx[0]] = 0.0

        return None

    def white_balls(self) -> List[int]:
        return self.drawn_balls[:NUM_WHITE_BALLS]

    def red_ball(self) -> Optional[int]:
        if len(self.drawn_balls) > NUM_WHITE_BALLS:
            return self.drawn_balls[NUM_WHITE_BALLS]
        return None

    def winning_text(self) -> str:
        if not self.drawn_balls:
            return "(none yet)"
        white = sorted(self.white_balls())
        white_str = " ".join(f"{b:02d}" for b in white)
        pb = self.red_ball()
        if pb is not None:
            return f"White: {white_str}  |  PB: {pb:02d}"
        return f"White: {white_str}"
