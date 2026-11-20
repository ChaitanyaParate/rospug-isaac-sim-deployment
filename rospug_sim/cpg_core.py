#!/usr/bin/env python3
"""Shared ROSpug Stage 1 CPG-RL kinematics, observer, and policy utilities.

Matches the exact observation/action contract and CPG parameters of:
  - rospug/robots/cpg.py
  - rospug/tasks/direct/rospug/rospug_env.py
  - rospug/tasks/direct/rospug_nav/rospug_nav_env.py
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import yaml


PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent


def _resolve_share_dir() -> Path:
    if (REPO_ROOT / "policies").is_dir() and (REPO_ROOT / "config").is_dir():
        return REPO_ROOT
    try:
        from ament_index_python.packages import get_package_share_directory

        share = Path(get_package_share_directory("rospug_sim"))
        if (share / "policies").is_dir():
            return share
    except Exception:
        pass
    return REPO_ROOT


def _resolve_logs_dir() -> Path:
    if (REPO_ROOT / "policies").is_dir():
        return REPO_ROOT / "logs"
    return Path.home() / ".ros" / "rospug_sim" / "logs"


PACKAGE_SHARE_DIR = _resolve_share_dir()
DEPLOYMENT_DIR = PACKAGE_SHARE_DIR
POLICIES_DIR = PACKAGE_SHARE_DIR / "policies"
CONFIG_DIR = PACKAGE_SHARE_DIR / "config"
LOGS_DIR = _resolve_logs_dir()

# Leg and joint ordering (exact Isaac Lab USD joint ordering)
LEG_ORDER = ["lf", "lb", "rf", "rb"]

JOINT_NAMES = [
    "lf_joint",
    "lb_joint",
    "rf_joint",
    "rb_joint",
    "lf_thigh",
    "lb_thigh",
    "rf_thigh",
    "rb_thigh",
    "lf_calf",
    "lb_calf",
    "rf_calf",
    "rb_calf",
]

# CPG internal oscillator indices (leg-first ordering)
IDX = {
    "lf": (0, 1, 2),
    "lb": (3, 4, 5),
    "rf": (6, 7, 8),
    "rb": (9, 10, 11),
}

# Joint output indices in JOINT_NAMES (type-grouped)
JOINT_IDX = {
    "lf": (0, 4, 8),
    "lb": (1, 5, 9),
    "rf": (2, 6, 10),
    "rb": (3, 7, 11),
}

# Coordinate signs (from cpg.py)
HIP_SIGN = {"lf": +1.0, "lb": -1.0, "rf": +1.0, "rb": -1.0}
THIGH_SIGN = {"lf": -1.0, "lb": -1.0, "rf": +1.0, "rb": +1.0}
CALF_SIGN = {"lf": -1.0, "lb": -1.0, "rf": +1.0, "rb": +1.0}

# Hardware-calibrated calf safety bounds in simulator joint coordinates
CALF_CTRL_SAFE_LIMITS = {
    "lf": (-0.5960, 0.4583),
    "rf": (-0.7847, 0.6002),
    "lb": (-0.4408, 0.5199),
    "rb": (-0.5401, 0.6100),
}

# Absolute physical joint limits (relative to default_joint_pos = 0.0, from rospug_env.py)
_PWM_TO_RAD = 238.73
JOINT_LO_ABS = np.array(
    [
        # hips [lf, lb, rf, rb]
        (325.0 - 500.0) / _PWM_TO_RAD,
        (500.0 - 655.0) / _PWM_TO_RAD,
        (500.0 - 655.0) / _PWM_TO_RAD,
        (330.0 - 500.0) / _PWM_TO_RAD,
        # thighs [lf, lb, rf, rb]
        (260.0 - 700.0) / _PWM_TO_RAD,
        (700.0 - 770.0) / _PWM_TO_RAD,
        (130.0 - 300.0) / _PWM_TO_RAD,
        (300.0 - 770.0) / _PWM_TO_RAD,
        # calves [lf, lb, rf, rb]
        -0.581,
        -0.672,
        -0.913,
        -0.695,
    ],
    dtype=np.float32,
)

JOINT_HI_ABS = np.array(
    [
        # hips
        (550.0 - 500.0) / _PWM_TO_RAD,
        (500.0 - 465.0) / _PWM_TO_RAD,
        (500.0 - 440.0) / _PWM_TO_RAD,
        (550.0 - 500.0) / _PWM_TO_RAD,
        # thighs
        (855.0 - 700.0) / _PWM_TO_RAD,
        (700.0 - 240.0) / _PWM_TO_RAD,
        (770.0 - 300.0) / _PWM_TO_RAD,
        (300.0 - 30.0) / _PWM_TO_RAD,
        # calves
        0.719,
        0.628,
        0.728,
        0.798,
    ],
    dtype=np.float32,
)

CPG_ALPHA = 10.0
CPG_K_INTER = 0.15
CPG_K_INTRA = 0.50
CPG_TROT_PERIOD = 1.25


@dataclass
class Stage1Config:
    """Low-level PMTG, CPG, and observer parameters synced with env.yaml."""

    pmtg_thigh_amp_min: float = 0.06
    pmtg_thigh_amp_max: float = 0.35
    pmtg_thigh_offset_max: float = 0.20
    pmtg_hip_amp_max: float = 0.20
    pmtg_hip_command_limit: float = 0.15
    pmtg_roll_comp_gain: float = 0.35
    pmtg_calf_amp_min: float = 0.38
    pmtg_calf_amp_max_front: float = 0.46
    pmtg_calf_amp_max_rear: float = 0.75
    pmtg_calf_stance_amp_max: float = 0.35
    pmtg_calf_stance_ctrl_limit: float = 0.20
    pmtg_calf_swing_ctrl_limit_front: float = 0.30
    pmtg_calf_swing_ctrl_limit_rear: float = 0.50

    cpg_nom_vx: float = 0.20
    cpg_k_yaw_thigh: float = 0.11
    cpg_k_yaw_hip: float = 0.08
    cpg_k_crab_hip: float = 1.50

    observer_type: str = "nominal_1st_order"
    observer_wn: float = 22.492
    observer_zeta: float = 0.889
    observer_tau_nom: float = 0.04


def load_stage1_config_from_yaml(yaml_path: Optional[Path]) -> Stage1Config:
    """Load PMTG/CPG/observer parameters from an Isaac Lab env.yaml file."""
    cfg = Stage1Config()
    if yaml_path is None or not yaml_path.is_file():
        return cfg

    # env.yaml contains python/tuple tags, so FullLoader or UnsafeLoader is needed
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.load(f, Loader=yaml.UnsafeLoader) or {}

    for field_name in cfg.__dataclass_fields__:
        if field_name in data and data[field_name] is not None:
            current = getattr(cfg, field_name)
            val = data[field_name]
            if isinstance(current, float):
                setattr(cfg, field_name, float(val))
            elif isinstance(current, str):
                setattr(cfg, field_name, str(val))
    return cfg


def quat_rotate_inverse_xyzw(
    x: float,
    y: float,
    z: float,
    w: float,
    vx: float = 0.0,
    vy: float = 0.0,
    vz: float = -1.0,
) -> tuple[float, float, float]:
    """Rotate vector (vx, vy, vz) by inverse of unit quaternion (x, y, z, w).

    Matches isaaclab.utils.math.quat_apply_inverse exactly.
    """
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm > 1e-8:
        inv_norm = 1.0 / norm
        x *= inv_norm
        y *= inv_norm
        z *= inv_norm
        w *= inv_norm
    else:
        return vx, vy, vz

    qx, qy, qz = -x, -y, -z
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + w * tx + (qy * tz - qz * ty),
        vy + w * ty + (qz * tx - qx * tz),
        vz + w * tz + (qx * ty - qy * tx),
    )


def gravity_to_roll_pitch(gx: float, gy: float) -> tuple[float, float]:
    """Extract roll and pitch matching RospugEnv / RospugNavEnv conventions."""
    pitch = math.asin(-max(-1.0, min(1.0, gx)))
    roll = -math.asin(max(-1.0, min(1.0, gy)))
    return roll, pitch


class HopfCPGTrot:
    """Single-robot NumPy Hopf oscillator matching VectorizedCPGController (gait_id=1)."""

    def __init__(self, period: float = CPG_TROT_PERIOD):
        self.period = float(period)
        self.omega = 2.0 * math.pi / self.period
        self.alpha = CPG_ALPHA

        phi = np.zeros((12, 12), dtype=np.float64)
        adj = np.zeros((12, 12), dtype=np.float64)

        lf_t, lb_t, rf_t, rb_t = 1, 4, 7, 10
        phase = {lf_t: 0.0, lb_t: np.pi, rf_t: np.pi, rb_t: 0.0}
        thighs = [lf_t, lb_t, rf_t, rb_t]
        for i in thighs:
            for j in thighs:
                if i < j:
                    p = phase[j] - phase[i]
                    phi[i, j] = p
                    phi[j, i] = -p
                    adj[i, j] = 1.0
                    adj[j, i] = 1.0

        for _, t, c in [(0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11)]:
            phi[t, c] = -np.pi / 2.0
            phi[c, t] = np.pi / 2.0
            adj[t, c] = 1.0
            adj[c, t] = 1.0

        cos_inter = adj * np.cos(phi) * CPG_K_INTER
        sin_inter = adj * np.sin(phi) * CPG_K_INTER
        scale = CPG_K_INTRA / max(CPG_K_INTER, 1e-9)
        for _, t, c in [(0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11)]:
            cos_inter[t, c] *= scale
            cos_inter[c, t] *= scale
            sin_inter[t, c] *= scale
            sin_inter[c, t] *= scale

        np.fill_diagonal(cos_inter, 0.0)
        np.fill_diagonal(sin_inter, 0.0)
        self._cos_inter = cos_inter
        self._sin_inter = sin_inter

        self.x = np.zeros(12, dtype=np.float64)
        self.y = np.zeros(12, dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        self.x.fill(0.0)
        self.y.fill(0.0)
        init_phases = {
            1: 0.0,        # lf_t
            10: 0.0,       # rb_t
            7: math.pi,    # rf_t
            4: math.pi,    # lb_t
            2: 0.0,        # lf_c
            11: 0.0,       # rb_c
            8: math.pi,    # rf_c
            5: math.pi,    # lb_c
            0: math.pi / 2.0,       # lf_h
            9: math.pi / 2.0,       # rb_h
            6: 3.0 * math.pi / 2.0, # rf_h
            3: 3.0 * math.pi / 2.0, # lb_h
        }
        for idx, p0 in init_phases.items():
            self.x[idx] = math.cos(p0)
            self.y[idx] = math.sin(p0)

    def step(self, dt: float) -> np.ndarray:
        r2 = self.x * self.x + self.y * self.y
        dx = self.alpha * (1.0 - r2) * self.x - self.omega * self.y
        dy = self.alpha * (1.0 - r2) * self.y + self.omega * self.x

        dx += self._cos_inter @ self.x - self._sin_inter @ self.y
        dy += self._sin_inter @ self.x + self._cos_inter @ self.y

        self.x += dx * dt
        self.y += dy * dt
        return self.y.copy()

    def get_thigh_phase_sin_cos(self) -> tuple[np.ndarray, np.ndarray]:
        thighs = [1, 4, 7, 10]
        ang = np.arctan2(self.y[thighs], self.x[thighs])
        return np.sin(ang).astype(np.float32), np.cos(ang).astype(np.float32)


class SoftwareActuatorObserver:
    """Software actuator observer matching RospugEnv (1st-order LPF or 2nd-order Tustin)."""

    def __init__(self, cfg: Stage1Config, dt_ctrl: float = 0.05):
        self.dt_ctrl = float(dt_ctrl)
        self.observer_type = cfg.observer_type
        self.tau_nom = float(cfg.observer_tau_nom)
        self.wn = float(cfg.observer_wn)
        self.zeta = float(cfg.observer_zeta)
        self.lpf_alpha = self.dt_ctrl / (self.tau_nom + self.dt_ctrl)

        self._tustin_dt = -1.0
        self._update_tustin_coeffs(self.dt_ctrl)

        self.pos = np.zeros(12, dtype=np.float32)
        self.vel = np.zeros(12, dtype=np.float32)
        self._u_prev1 = np.zeros(12, dtype=np.float64)
        self._u_prev2 = np.zeros(12, dtype=np.float64)
        self._y_prev1 = np.zeros(12, dtype=np.float64)
        self._y_prev2 = np.zeros(12, dtype=np.float64)

    def _update_tustin_coeffs(self, dt: float) -> None:
        if abs(dt - self._tustin_dt) < 1e-6:
            return
        self._tustin_dt = dt
        wn, zeta = self.wn, self.zeta
        denom = (4.0 / (dt**2)) + (4.0 * zeta * wn / dt) + (wn**2)
        self.b0 = (wn**2) / denom
        self.b1 = (2.0 * wn**2) / denom
        self.b2 = (wn**2) / denom
        self.a1 = (-8.0 / (dt**2) + 2.0 * (wn**2)) / denom
        self.a2 = (4.0 / (dt**2) - 4.0 * zeta * wn / dt + (wn**2)) / denom

    def reset(self) -> None:
        self.pos.fill(0.0)
        self.vel.fill(0.0)
        self._u_prev1.fill(0.0)
        self._u_prev2.fill(0.0)
        self._y_prev1.fill(0.0)
        self._y_prev2.fill(0.0)

    def update(
        self, rel_ctrl: np.ndarray, dt: Optional[float] = None
    ) -> tuple[np.ndarray, np.ndarray]:
        dt_eff = float(dt) if (dt is not None and dt > 1e-4) else self.dt_ctrl
        u = np.asarray(rel_ctrl, dtype=np.float64)
        if self.observer_type == "calibrated_2nd_order":
            self._update_tustin_coeffs(dt_eff)
            new_pos = (
                self.b0 * u
                + self.b1 * self._u_prev1
                + self.b2 * self._u_prev2
                - self.a1 * self._y_prev1
                - self.a2 * self._y_prev2
            )
            self._u_prev2[:] = self._u_prev1
            self._u_prev1[:] = u
            self._y_prev2[:] = self._y_prev1
            self._y_prev1[:] = new_pos
        else:
            alpha = dt_eff / (self.tau_nom + dt_eff)
            new_pos = (1.0 - alpha) * self.pos.astype(np.float64) + alpha * u

        new_pos_f32 = new_pos.astype(np.float32)
        self.vel = ((new_pos_f32 - self.pos) / dt_eff).astype(np.float32)
        self.pos = new_pos_f32
        return self.pos, self.vel


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def decode_pmtg_and_cpg(
    raw_actions: np.ndarray,
    cmd_vel: np.ndarray,
    roll: float,
    theta_trot: np.ndarray,
    cfg: Stage1Config,
    roll_rate: float = 0.0,
    roll_damping_gain: float = 0.05,
    hip_res_scale: float = 0.5,
    calf_scale: float = 1.0,
    apply_gpo_tanh: bool = True,
) -> np.ndarray:
    """Convert 16D policy logits + cmd_vel + CPG state into 12D absolute joint targets."""
    raw = np.asarray(raw_actions, dtype=np.float64)
    if apply_gpo_tanh:
        raw = np.tanh(raw)
    safe_actions = np.clip(raw, -3.0, 3.0)
    thigh_logits = safe_actions[0:4]
    hip_logits = safe_actions[4:8]
    calf_logits = safe_actions[8:12]
    thigh_offset_logits = safe_actions[12:16]

    thigh_amp = cfg.pmtg_thigh_amp_min + (
        cfg.pmtg_thigh_amp_max - cfg.pmtg_thigh_amp_min
    ) * _sigmoid(thigh_logits)
    hip_signed = hip_res_scale * cfg.pmtg_hip_amp_max * np.tanh(hip_logits)

    calf_max = np.array(
        [
            cfg.pmtg_calf_amp_max_front,
            cfg.pmtg_calf_amp_max_rear,
            cfg.pmtg_calf_amp_max_front,
            cfg.pmtg_calf_amp_max_rear,
        ],
        dtype=np.float64,
    )
    calf_amp = calf_scale * (
        cfg.pmtg_calf_amp_min + (calf_max - cfg.pmtg_calf_amp_min) * _sigmoid(calf_logits)
    )
    thigh_offset = cfg.pmtg_thigh_offset_max * _sigmoid(thigh_offset_logits)

    cmd_vx = float(cmd_vel[0])
    cmd_vy = float(cmd_vel[1])
    cmd_wz = float(cmd_vel[2])
    v = abs(cmd_vx) + abs(cmd_vy) + 0.15 * abs(cmd_wz)
    vx_scale = max(0.0, min(1.4, cmd_vx / max(cfg.cpg_nom_vx, 1e-4)))
    dynamic_duty_factor = max(0.52, min(0.75, 0.60 - 0.10 * (v - 0.20)))

    ctrl = np.zeros(12, dtype=np.float32)

    for i, leg in enumerate(LEG_ORDER):
        _, cpg_thigh, cpg_calf = IDX[leg]
        j_hip, j_thigh, j_calf = JOINT_IDX[leg]

        hs = HIP_SIGN[leg]
        ts = THIGH_SIGN[leg]
        cs = CALF_SIGN[leg]

        curr_thigh_amp = float(thigh_amp[i])
        curr_hip_amp = float(hip_signed[i])
        c_amp = float(calf_amp[i])
        calf_offset = c_amp * math.sin(math.pi * (dynamic_duty_factor - 0.5))

        roll_term = cfg.pmtg_roll_comp_gain * roll + roll_damping_gain * roll_rate
        hip_base = roll_term if leg in ("lf", "lb") else -roll_term
        aa_sign = 1.0 if leg in ("lf", "rb") else -1.0
        crab_sign = 1.0 if leg in ("lf", "lb") else -1.0
        kin_hip_amp = aa_sign * cfg.cpg_k_yaw_hip * cmd_wz + crab_sign * cfg.cpg_k_crab_hip * cmd_vy

        hip_val = (hs * curr_hip_amp + kin_hip_amp) * float(theta_trot[cpg_thigh]) + hip_base
        ctrl[j_hip] = max(-cfg.pmtg_hip_command_limit, min(cfg.pmtg_hip_command_limit, hip_val))

        side_sign = -1.0 if leg in ("lf", "lb") else 1.0
        eff_thigh_amp = max(-0.45, min(0.45, curr_thigh_amp * vx_scale + side_sign * cfg.cpg_k_yaw_thigh * cmd_wz))
        ctrl[j_thigh] = ts * (eff_thigh_amp * float(theta_trot[cpg_thigh]) + float(thigh_offset[i]))

        calf_wave = c_amp * float(theta_trot[cpg_calf]) - calf_offset
        stance_amp = min(c_amp, cfg.pmtg_calf_stance_amp_max)
        stance_limit = min(
            stance_amp * math.sin(math.pi * (dynamic_duty_factor - 0.5)),
            cfg.pmtg_calf_stance_ctrl_limit,
        )
        swing_limit = (
            cfg.pmtg_calf_swing_ctrl_limit_front
            if leg in ("lf", "rf")
            else cfg.pmtg_calf_swing_ctrl_limit_rear
        )

        calf_ctrl = cs * calf_wave
        if cs > 0:
            calf_ctrl = max(-stance_limit, min(swing_limit, calf_ctrl))
        else:
            calf_ctrl = max(-swing_limit, min(stance_limit, calf_ctrl))
        safe_lo, safe_hi = CALF_CTRL_SAFE_LIMITS[leg]
        ctrl[j_calf] = max(safe_lo, min(safe_hi, calf_ctrl))

    return np.clip(ctrl, JOINT_LO_ABS, JOINT_HI_ABS).astype(np.float32)


def load_policy_runner(
    pt_path: Optional[Path] = None,
    onnx_path: Optional[Path] = None,
    backend: str = "auto",
) -> tuple[Callable[[np.ndarray], np.ndarray], str]:
    """Load an exported policy (.pt TorchScript or .onnx ONNX Runtime) into a callable.

    Returns (predict_fn(obs_1xD) -> action_D, backend_description).
    """
    use_onnx = backend in ("auto", "onnx") and onnx_path is not None and onnx_path.is_file()
    if use_onnx:
        try:
            import onnxruntime as ort  # type: ignore

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
            input_name = sess.get_inputs()[0].name

            def _run_onnx(obs_np: np.ndarray) -> np.ndarray:
                outs = sess.run(None, {input_name: obs_np.astype(np.float32, copy=False)})
                return np.asarray(outs[0], dtype=np.float32).reshape(-1)

            return _run_onnx, f"onnxruntime ({onnx_path.name})"
        except ImportError:
            if backend == "onnx":
                raise RuntimeError("onnxruntime is not installed; use --backend torch or install onnxruntime.")

    if pt_path is not None and pt_path.is_file():
        jit_model = torch.jit.load(str(pt_path), map_location="cpu")
        jit_model.eval()

        def _run_jit(obs_np: np.ndarray) -> np.ndarray:
            with torch.inference_mode():
                t_in = torch.from_numpy(obs_np.astype(np.float32, copy=False))
                out = jit_model(t_in)
            return out.squeeze(0).cpu().numpy().astype(np.float32)

        return _run_jit, f"torchscript ({pt_path.name})"

    raise FileNotFoundError(
        f"Could not load policy model (checked pt={pt_path}, onnx={onnx_path}, backend={backend})."
    )

