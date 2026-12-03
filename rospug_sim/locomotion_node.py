#!/usr/bin/env python3
"""Stage 1 Low-Level Omnidirectional CPG-RL Locomotion Node (ROS 2 Jazzy, 20 Hz).

Bridges Isaac Sim (/imu, /joint_states, /joint_command) with the trained Stage 1
CPG-RL policy (60D obs -> 16D PMTG logits -> 12D joint commands).

Usage:
  source /opt/ros/jazzy/setup.bash
  python3 -m rospug_sim.locomotion_node --profile scratch_omni
  python3 -m rospug_sim.locomotion_node --profile rear_swing --init-cmd 0.20 0.0 0.0
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time
from typing import Optional

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.utilities import remove_ros_args
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Imu, JointState
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rospug_sim.cpg_core import (
    HopfCPGTrot,
    JOINT_NAMES,
    LOGS_DIR,
    POLICIES_DIR,
    SoftwareActuatorObserver,
    Stage1Config,
    decode_pmtg_and_cpg,
    gravity_to_roll_pitch,
    load_policy_runner,
    load_stage1_config_from_yaml,
    quat_rotate_inverse_xyzw,
)


PROFILE_DIRS = {
    "rear_swing": POLICIES_DIR / "stage1_rear_swing",
    "scratch_omni": POLICIES_DIR / "stage1_scratch_omni",
}


class RospugLocomotionNode(Node):
    """20 Hz Stage 1 CPG-RL low-level controller for ROSpug in Isaac Sim."""

    def __init__(
        self,
        policy_dir: Optional[Path] = None,
        profile: str = "scratch_omni",
        backend: str = "auto",
        actuation_mode: str = "position",
        cmd_timeout_s: float = 1.0,
        init_cmd: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rate_hz: float = 20.0,
        hip_res_scale: float = 1.0,
        calf_scale: float = 1.0,
        roll_damping_gain: float = 0.0,
        roll_comp_gain: Optional[float] = None,
        stand_when_idle: bool = True,
        enable_log: bool = False,
        log_dir: Optional[Path] = None,
        quiet: bool = False,
    ):
        super().__init__("rospug_locomotion_node")

        self.declare_parameter("profile", str(profile))
        self.declare_parameter("policy_dir", str(policy_dir) if policy_dir is not None else "")
        self.declare_parameter("backend", str(backend))
        self.declare_parameter("actuation_mode", str(actuation_mode))
        self.declare_parameter("cmd_timeout", float(cmd_timeout_s))
        self.declare_parameter("init_cmd", [float(x) for x in init_cmd])
        self.declare_parameter("rate_hz", float(rate_hz))
        self.declare_parameter("hip_res_scale", float(hip_res_scale))
        self.declare_parameter("calf_scale", float(calf_scale))
        self.declare_parameter("roll_damping_gain", float(roll_damping_gain))
        self.declare_parameter("roll_comp_gain", -1.0 if roll_comp_gain is None else float(roll_comp_gain))
        self.declare_parameter("stand_when_idle", bool(stand_when_idle))
        self.declare_parameter("enable_log", bool(enable_log))
        self.declare_parameter("log_dir", str(log_dir) if log_dir is not None else "")
        self.declare_parameter("quiet", bool(quiet))

        resolved_profile = str(self.get_parameter("profile").value)
        policy_dir_param = str(self.get_parameter("policy_dir").value).strip()
        if policy_dir_param:
            resolved_policy_dir = Path(policy_dir_param)
        else:
            if resolved_profile not in PROFILE_DIRS:
                raise ValueError(f"Unknown Stage 1 profile '{resolved_profile}'. Choices: {sorted(PROFILE_DIRS)}")
            resolved_policy_dir = PROFILE_DIRS[resolved_profile]
        if not resolved_policy_dir.is_dir():
            raise FileNotFoundError(f"Policy directory not found: {resolved_policy_dir}")

        resolved_backend = str(self.get_parameter("backend").value)
        self.policy_name = resolved_policy_dir.name
        self.rate_hz = float(self.get_parameter("rate_hz").value)
        self.dt_ctrl = 1.0 / self.rate_hz
        self.actuation_mode = str(self.get_parameter("actuation_mode").value)
        self.cmd_timeout_s = float(self.get_parameter("cmd_timeout").value)
        self.hip_res_scale = float(self.get_parameter("hip_res_scale").value)
        self.calf_scale = float(self.get_parameter("calf_scale").value)
        self.roll_damping_gain = float(self.get_parameter("roll_damping_gain").value)
        self.stand_when_idle = bool(self.get_parameter("stand_when_idle").value)
        self.quiet = bool(self.get_parameter("quiet").value)

        env_yaml = resolved_policy_dir / "env.yaml"
        self.cfg: Stage1Config = load_stage1_config_from_yaml(env_yaml)
        rcg_param = float(self.get_parameter("roll_comp_gain").value)
        if rcg_param >= 0.0:
            self.cfg.pmtg_roll_comp_gain = rcg_param

        pt_path = resolved_policy_dir / "policy.pt"
        onnx_path = resolved_policy_dir / "policy.onnx"
        engine_path = resolved_policy_dir / "policy.engine"
        self.predict_fn, backend_desc = load_policy_runner(
            pt_path=pt_path, onnx_path=onnx_path, engine_path=engine_path, backend=resolved_backend
        )

        self.actuator_net = None
        if self.actuation_mode == "actuator_net":
            anet_path = POLICIES_DIR / "actuator_net.pt"
            if not anet_path.is_file():
                raise FileNotFoundError(f"ActuatorNet file not found: {anet_path}")
            self.actuator_net = torch.jit.load(str(anet_path), map_location="cpu").eval()

        # CPG & software observer state
        self.cpg = HopfCPGTrot()
        self.observer = SoftwareActuatorObserver(self.cfg, dt_ctrl=self.dt_ctrl)
        self.previous_actions = np.zeros(16, dtype=np.float32)
        self._current_raw_actions = np.zeros(16, dtype=np.float32)
        self._last_target_pos: Optional[np.ndarray] = None
        self._in_stand_mode: bool = False
        self._substeps_in_window = 0
        self._decimation = 6

        # Latest sensor buffers
        self.imu_received = False
        self.imu_stamp_sec = 0.0
        self._last_imu_sim_sec: Optional[float] = None
        self._waiting_log_count = 0
        self.imu_quat_xyzw = [0.0, 0.0, 0.0, 1.0]
        self.imu_lin_acc = np.zeros(3, dtype=np.float32)
        self.imu_ang_vel = np.zeros(3, dtype=np.float32)
        self.imu_proj_grav = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        self.imu_roll = 0.0
        self.imu_pitch = 0.0

        self.joint_states_received = False
        self.joint_pos_act = np.zeros(12, dtype=np.float32)
        self.joint_vel_act = np.zeros(12, dtype=np.float32)
        self.joint_eff_act = np.zeros(12, dtype=np.float32)

        init_cmd_val = list(self.get_parameter("init_cmd").value)
        if len(init_cmd_val) != 3:
            init_cmd_val = [0.0, 0.0, 0.0]
        self.cmd_vel = np.array(init_cmd_val, dtype=np.float32)
        self.last_cmd_rx_time: Optional[float] = None
        self.step_count = 0

        # JSONL telemetry logger
        resolved_log_dir: Optional[Path] = None
        if bool(self.get_parameter("enable_log").value):
            log_dir_param = str(self.get_parameter("log_dir").value).strip()
            if log_dir_param:
                resolved_log_dir = Path(log_dir_param)
            else:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                resolved_log_dir = LOGS_DIR / f"locomotion_{ts}"
        self.log_dir = resolved_log_dir
        self._log_fp = None
        self._log_path: Optional[Path] = None
        self._roll_hist: list[float] = []
        self._pitch_hist: list[float] = []
        self._pos_err_rms_hist: list[float] = []
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self._log_path = self.log_dir / "locomotion_debug.jsonl"
            self._log_fp = open(self._log_path, "w", encoding="utf-8")

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )

        self.joint_cmd_pub = self.create_publisher(JointState, "/joint_command", qos)
        self.imu_sub = self.create_subscription(Imu, "/imu", self._cb_imu, qos)
        self.cmd_sub = self.create_subscription(Twist, "/cmd_vel", self._cb_cmd_vel, qos)
        self.js_sub = self.create_subscription(JointState, "/joint_states", self._cb_joint_states, qos)

        self.timer = self.create_timer(1.0, self._on_wait_timer)

        self.get_logger().info(
            f"Locomotion node started @ {self.rate_hz:.1f} Hz policy / 120 Hz CPG substeps | "
            f"policy={resolved_policy_dir.name} [{backend_desc}] | actuation={self.actuation_mode} | "
            f"observer={self.cfg.observer_type} | "
            f"calf_max=(F:{self.cfg.pmtg_calf_amp_max_front:.2f}, R:{self.cfg.pmtg_calf_amp_max_rear:.2f})"
        )

    def _on_wait_timer(self) -> None:
        if not self.imu_received:
            if self._waiting_log_count % 2 == 0:
                self.get_logger().info("Waiting for /imu from Isaac Sim (press Play in Isaac Sim)...")
            self._waiting_log_count += 1

    def _cb_imu(self, msg: Imu) -> None:
        q = msg.orientation
        self.imu_stamp_sec = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        self.imu_quat_xyzw = [float(q.x), float(q.y), float(q.z), float(q.w)]
        gx, gy, gz = quat_rotate_inverse_xyzw(q.x, q.y, q.z, q.w, 0.0, 0.0, -1.0)
        self.imu_proj_grav[0] = gx
        self.imu_proj_grav[1] = gy
        self.imu_proj_grav[2] = gz
        self.imu_roll, self.imu_pitch = gravity_to_roll_pitch(gx, gy)

        self.imu_ang_vel[0] = float(msg.angular_velocity.x)
        self.imu_ang_vel[1] = float(msg.angular_velocity.y)
        self.imu_ang_vel[2] = float(msg.angular_velocity.z)
        self.imu_lin_acc[0] = float(msg.linear_acceleration.x)
        self.imu_lin_acc[1] = float(msg.linear_acceleration.y)
        self.imu_lin_acc[2] = float(msg.linear_acceleration.z)
        self.imu_received = True
        self._process_imu_tick()

    def _cb_cmd_vel(self, msg: Twist) -> None:
        self.cmd_vel[0] = float(np.clip(msg.linear.x, -0.10, 0.28))
        self.cmd_vel[1] = float(np.clip(msg.linear.y, -0.08, 0.08))
        self.cmd_vel[2] = float(np.clip(msg.angular.z, -0.45, 0.45))
        self.last_cmd_rx_time = time.monotonic()

    def _cb_joint_states(self, msg: JointState) -> None:
        name_to_idx = {name: i for i, name in enumerate(msg.name)}
        for j_out, j_name in enumerate(JOINT_NAMES):
            idx = name_to_idx.get(j_name)
            if idx is None:
                continue
            if idx < len(msg.position):
                self.joint_pos_act[j_out] = float(msg.position[idx])
            if idx < len(msg.velocity):
                self.joint_vel_act[j_out] = float(msg.velocity[idx])
            if idx < len(msg.effort):
                self.joint_eff_act[j_out] = float(msg.effort[idx])
        self.joint_states_received = True

    def _publish_joint_targets(self, target_pos: np.ndarray) -> None:
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(JOINT_NAMES)

        if self.actuation_mode == "actuator_net" and self.actuator_net is not None:
            q_err = target_pos - self.joint_pos_act
            dq = self.joint_vel_act
            inp = np.stack([q_err, dq], axis=1).astype(np.float32)  # (12, 2)
            with torch.inference_mode():
                torques = self.actuator_net(torch.from_numpy(inp)).squeeze(-1).numpy()
            torques = np.clip(torques, -2.94, 2.94)
            msg.effort = [float(t) for t in torques]
        else:
            msg.position = [float(p) for p in target_pos]

        self.joint_cmd_pub.publish(msg)

    def _evaluate_policy(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Run one 20 Hz Stage 1 policy inference matching RospugEnv._get_observations()."""
        cpg_sin, cpg_cos = self.cpg.get_thigh_phase_sin_cos()
        lin_vel_proxy = np.array([self.cmd_vel[0], self.cmd_vel[1], 0.0], dtype=np.float32)

        obs_60 = np.concatenate(
            [
                self.cmd_vel,              # 3
                lin_vel_proxy,             # 3 (commanded velocity proxy)
                self.imu_ang_vel,          # 3
                self.imu_proj_grav,        # 3
                self.observer.pos,         # 12
                self.observer.vel,         # 12
                self.previous_actions,     # 16
                cpg_sin,                   # 4
                cpg_cos,                   # 4
            ]
        ).reshape(1, 60)

        t0 = time.perf_counter()
        raw_actions = self.predict_fn(obs_60)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        self.previous_actions[:] = raw_actions
        self._current_raw_actions = raw_actions
        return raw_actions, cpg_sin, cpg_cos, infer_ms

    def _is_idle_cmd(self) -> bool:
        return (
            self.stand_when_idle
            and abs(float(self.cmd_vel[0])) < 0.01
            and abs(float(self.cmd_vel[1])) < 0.01
            and abs(float(self.cmd_vel[2])) < 0.02
        )

    def _record_step_telemetry(
        self,
        target_pos: np.ndarray,
        cpg_sin: np.ndarray,
        cpg_cos: np.ndarray,
        raw_actions: np.ndarray,
        infer_ms: float,
        dt_sim: float,
        is_stand: bool = False,
    ) -> None:
        self.step_count += 1
        roll_deg = float(np.degrees(self.imu_roll))
        pitch_deg = float(np.degrees(self.imu_pitch))
        pos_err = target_pos - self.joint_pos_act
        pos_err_rms = float(np.sqrt(np.mean(pos_err * pos_err)))
        self._roll_hist.append(roll_deg)
        self._pitch_hist.append(pitch_deg)
        self._pos_err_rms_hist.append(pos_err_rms)

        if self._log_fp is not None:
            record = {
                "t_wall": round(time.time(), 4),
                "t_sim_sec": round(self.imu_stamp_sec, 4),
                "dt_step": round(dt_sim, 5),
                "step": self.step_count,
                "policy": self.policy_name,
                "actuation_mode": self.actuation_mode,
                "stand_mode": bool(is_stand),
                "cmd_vel": [round(float(x), 4) for x in self.cmd_vel],
                "imu": {
                    "orientation_xyzw": [round(x, 5) for x in self.imu_quat_xyzw],
                    "proj_grav": [round(float(x), 5) for x in self.imu_proj_grav],
                    "roll_deg": round(roll_deg, 3),
                    "pitch_deg": round(pitch_deg, 3),
                    "ang_vel_xyz": [round(float(x), 4) for x in self.imu_ang_vel],
                    "lin_acc_xyz": [round(float(x), 4) for x in self.imu_lin_acc],
                },
                "cpg": {
                    "sin": [round(float(x), 5) for x in cpg_sin],
                    "cos": [round(float(x), 5) for x in cpg_cos],
                },
                "policy_raw_actions_16": [round(float(x), 5) for x in raw_actions],
                "infer_ms": round(infer_ms, 3),
                "joints": {
                    "names": list(JOINT_NAMES),
                    "target_pos": [round(float(x), 5) for x in target_pos],
                    "actual_pos": [round(float(x), 5) for x in self.joint_pos_act],
                    "actual_vel": [round(float(x), 4) for x in self.joint_vel_act],
                    "actual_eff": [round(float(x), 4) for x in self.joint_eff_act],
                    "pos_err": [round(float(x), 5) for x in pos_err],
                    "pos_err_rms": round(pos_err_rms, 5),
                    "observer_pos": [round(float(x), 5) for x in self.observer.pos],
                    "observer_vel": [round(float(x), 4) for x in self.observer.vel],
                },
            }
            self._log_fp.write(json.dumps(record) + "\n")
            if self.step_count % 20 == 0:
                self._log_fp.flush()

        if not self.quiet and self.step_count % 20 == 0:
            if is_stand:
                self.get_logger().info(
                    f"[LL:STAND] cmd=({self.cmd_vel[0]:+.2f},{self.cmd_vel[1]:+.2f},{self.cmd_vel[2]:+.2f}) | "
                    f"rp=({roll_deg:+.1f},{pitch_deg:+.1f})deg | wz={self.imu_ang_vel[2]:+.2f} | "
                    f"jerr_rms={pos_err_rms:.3f}rad"
                )
            else:
                self.get_logger().info(
                    f"[LL] cmd=({self.cmd_vel[0]:+.2f},{self.cmd_vel[1]:+.2f},{self.cmd_vel[2]:+.2f}) | "
                    f"rp=({roll_deg:+.1f},{pitch_deg:+.1f})deg | wz={self.imu_ang_vel[2]:+.2f} | "
                    f"jerr_rms={pos_err_rms:.3f}rad | infer={infer_ms:.2f}ms"
                )

    def _process_imu_tick(self) -> None:
        # Handle Isaac Sim reset/restart cleanly
        if self._last_imu_sim_sec is not None and self.imu_stamp_sec < (self._last_imu_sim_sec - 1e-4):
            self.cpg.reset()
            self.observer.reset()
            self.previous_actions.fill(0.0)
            self._current_raw_actions.fill(0.0)
            self._last_target_pos = None
            self._in_stand_mode = False
            self._substeps_in_window = 0
            self._last_imu_sim_sec = None

        if self._last_imu_sim_sec is None:
            self._last_imu_sim_sec = self.imu_stamp_sec
            n_sub = 1
            dt_imu = 1.0 / 120.0
        else:
            dt_imu = self.imu_stamp_sec - self._last_imu_sim_sec
            if dt_imu <= 1e-4:
                return
            self._last_imu_sim_sec = self.imu_stamp_sec
            n_sub = max(1, min(12, int(round(dt_imu * 120.0))))

        if self.last_cmd_rx_time is not None and self.cmd_timeout_s > 0.0:
            if (time.monotonic() - self.last_cmd_rx_time) > self.cmd_timeout_s:
                self.cmd_vel.fill(0.0)

        target_pos: Optional[np.ndarray] = None
        pending_log: Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, bool]] = None
        stand_target = np.zeros(12, dtype=np.float32)
        dt_sub = 1.0 / 120.0
        blend_alpha = 1.0 - math.exp(-dt_sub / 0.10)

        # Match Isaac Lab DirectRLEnv.step() decimation loop:
        # evaluate policy once every 6 physics substeps (20 Hz sim time), and advance
        # cpg.step(dt_ctrl) + SoftwareActuatorObserver on every physics substep.
        for _ in range(n_sub):
            if self._is_idle_cmd():
                if self._last_target_pos is None:
                    target_pos = stand_target.copy()
                else:
                    target_pos = (
                        (1.0 - blend_alpha) * self._last_target_pos + blend_alpha * stand_target
                    ).astype(np.float32)
                    if float(np.max(np.abs(target_pos))) < 1e-4:
                        target_pos.fill(0.0)
                self._last_target_pos = target_pos.copy()
                self.cpg.reset()
                self.previous_actions.fill(0.0)
                self._current_raw_actions.fill(0.0)
                self.observer.update(target_pos, dt=self.dt_ctrl)
                self._in_stand_mode = True
                if self._substeps_in_window == 0:
                    cpg_sin, cpg_cos = self.cpg.get_thigh_phase_sin_cos()
                    pending_log = (
                        target_pos.copy(),
                        cpg_sin,
                        cpg_cos,
                        np.zeros(16, dtype=np.float32),
                        0.0,
                        True,
                    )
            else:
                if self._in_stand_mode:
                    self._in_stand_mode = False
                    self._substeps_in_window = 0

                just_evaluated = False
                if self._substeps_in_window == 0:
                    raw_actions, cpg_sin, cpg_cos, infer_ms = self._evaluate_policy()
                    just_evaluated = True

                theta_trot = self.cpg.step(self.dt_ctrl)
                target_pos = decode_pmtg_and_cpg(
                    raw_actions=self._current_raw_actions,
                    cmd_vel=self.cmd_vel,
                    roll=self.imu_roll,
                    theta_trot=theta_trot,
                    cfg=self.cfg,
                    roll_rate=float(self.imu_ang_vel[0]),
                    roll_damping_gain=self.roll_damping_gain,
                    hip_res_scale=self.hip_res_scale,
                    calf_scale=self.calf_scale,
                    apply_gpo_tanh=True,
                )
                self.observer.update(target_pos, dt=self.dt_ctrl)
                self._last_target_pos = target_pos.copy()

                if just_evaluated:
                    pending_log = (target_pos.copy(), cpg_sin, cpg_cos, raw_actions, infer_ms, False)

            self._substeps_in_window += 1
            if self._substeps_in_window >= self._decimation:
                self._substeps_in_window = 0

        if target_pos is not None:
            self._publish_joint_targets(target_pos)
        if pending_log is not None:
            tgt_log, cpg_sin, cpg_cos, raw_actions, infer_ms, is_stand = pending_log
            self._record_step_telemetry(
                tgt_log, cpg_sin, cpg_cos, raw_actions, infer_ms, dt_imu, is_stand=is_stand
            )

    def close_logs(self) -> None:
        if self._log_fp is not None:
            try:
                self._log_fp.flush()
                self._log_fp.close()
            except Exception:
                pass
            self._log_fp = None
        if self.log_dir is not None and self._roll_hist:
            rolls = np.asarray(self._roll_hist, dtype=np.float64)
            pitches = np.asarray(self._pitch_hist, dtype=np.float64)
            jerrs = np.asarray(self._pos_err_rms_hist, dtype=np.float64)
            summary = {
                "policy": self.policy_name,
                "actuation_mode": self.actuation_mode,
                "total_steps": int(self.step_count),
                "roll_deg": {
                    "mean": round(float(rolls.mean()), 3),
                    "std": round(float(rolls.std()), 3),
                    "min": round(float(rolls.min()), 3),
                    "max": round(float(rolls.max()), 3),
                    "abs_p95": round(float(np.percentile(np.abs(rolls), 95)), 3),
                },
                "pitch_deg": {
                    "mean": round(float(pitches.mean()), 3),
                    "std": round(float(pitches.std()), 3),
                    "min": round(float(pitches.min()), 3),
                    "max": round(float(pitches.max()), 3),
                    "abs_p95": round(float(np.percentile(np.abs(pitches), 95)), 3),
                },
                "joint_pos_err_rms_rad": {
                    "mean": round(float(jerrs.mean()), 4),
                    "max": round(float(jerrs.max()), 4),
                },
                "jsonl_file": str(self._log_path) if self._log_path else None,
            }
            try:
                (self.log_dir / "locomotion_summary.json").write_text(
                    json.dumps(summary, indent=2), encoding="utf-8"
                )
            except Exception:
                pass

    def send_neutral_stand(self) -> None:
        if not rclpy.ok():
            return
        try:
            self._publish_joint_targets(np.zeros(12, dtype=np.float32))
        except Exception:
            pass


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ROSpug Stage 1 CPG-RL Locomotion ROS 2 Node (20 Hz)")
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILE_DIRS.keys()),
        default="scratch_omni",
        help="Stage 1 checkpoint profile copied under ./policies/ (default: scratch_omni)",
    )
    parser.add_argument(
        "--policy-dir",
        type=Path,
        default=None,
        help="Optional custom directory containing policy.engine/policy.onnx/policy.pt and env.yaml",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "tensorrt", "trt", "torch", "onnx"],
        default="auto",
        help="Inference backend (default: auto; prefers TensorRT .engine if available, else ONNX/TorchScript)",
    )
    parser.add_argument(
        "--actuation-mode",
        choices=["position", "actuator_net"],
        default="position",
        help="Send position targets to USD drives (default) or ActuatorNet effort torques",
    )
    parser.add_argument(
        "--cmd-timeout",
        type=float,
        default=1.0,
        help="Seconds without /cmd_vel before zeroing velocity command (0 disables timeout)",
    )
    parser.add_argument(
        "--init-cmd",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        metavar=("VX", "VY", "WZ"),
        help="Initial [vx, vy, wz] command before /cmd_vel messages arrive",
    )
    parser.add_argument("--rate-hz", type=float, default=20.0, help="Control loop rate in Hz (default: 20.0)")
    parser.add_argument("--hip-res-scale", type=float, default=1.0, help="Scale on policy hip residual (default: 1.0)")
    parser.add_argument("--calf-scale", type=float, default=1.0, help="Scale on calf swing amplitude (default: 1.0)")
    parser.add_argument("--roll-damping-gain", type=float, default=0.0, help="Roll-rate damping on hip abduction (default: 0.0)")
    parser.add_argument("--roll-comp-gain", type=float, default=None, help="Override pmtg_roll_comp_gain (default: env.yaml 0.35)")
    parser.add_argument(
        "--no-stand-when-idle",
        action="store_true",
        help="Disable neutral standing hold when cmd_vel is zero (run CPG trot continuously)",
    )
    parser.add_argument("--log-dir", type=Path, default=None, help="Directory for locomotion_debug.jsonl/summary.json")
    parser.add_argument("--log", action="store_true", help="Enable JSONL/JSON debug telemetry logging")
    parser.add_argument("--no-log", action="store_true", help="Disable JSON debug logging (default)")
    parser.add_argument("--quiet", action="store_true", help="Suppress 1 Hz periodic info logs")
    return parser.parse_args(argv)


def main() -> int:
    cli_args = remove_ros_args(args=sys.argv)[1:]
    args = parse_args(cli_args)

    rclpy.init(args=sys.argv)
    node: Optional[RospugLocomotionNode] = None
    try:
        node = RospugLocomotionNode(
            policy_dir=args.policy_dir,
            profile=args.profile,
            backend=args.backend,
            actuation_mode=args.actuation_mode,
            cmd_timeout_s=args.cmd_timeout,
            init_cmd=tuple(args.init_cmd),
            rate_hz=args.rate_hz,
            hip_res_scale=args.hip_res_scale,
            calf_scale=args.calf_scale,
            roll_damping_gain=args.roll_damping_gain,
            roll_comp_gain=args.roll_comp_gain,
            stand_when_idle=not args.no_stand_when_idle,
            enable_log=(args.log or args.log_dir is not None) and not args.no_log,
            log_dir=args.log_dir,
            quiet=args.quiet,
        )
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    finally:
        if node is not None:
            node.send_neutral_stand()
            node.close_logs()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
