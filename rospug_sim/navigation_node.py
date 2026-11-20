#!/usr/bin/env python3
"""Stage 2B High-Level Navigation & Obstacle Avoidance Node (ROS 2 Jazzy, 4 Hz / 10 Hz).

Supports three operating modes:
  - neural (default): Stage 2B PPO navigation policy (48D obs -> 3D [vx, vy, wz])
  - classical:        5-zone reactive obstacle avoidance + IMU heading-lock PID
  - teleop:           Interactive keyboard WASD/QE + presets 1..8

Publishes velocity setpoints on /cmd_vel and RViz2 HUD markers on /scan_200/nav_hud.
"""

from __future__ import annotations

import argparse
import atexit
from datetime import datetime
import json
import math
from pathlib import Path
import select
import sys
import termios
import threading
import time
import tty
from typing import Optional

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.utilities import remove_ros_args
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point, Twist
from sensor_msgs.msg import Imu, LaserScan
from visualization_msgs.msg import Marker, MarkerArray
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rospug_sim.cpg_core import (
    LOGS_DIR,
    POLICIES_DIR,
    gravity_to_roll_pitch,
    load_policy_runner,
    quat_rotate_inverse_xyzw,
)


DEFAULT_NAV_POLICY_DIR = POLICIES_DIR / "stage2b_nav"


def wrap_to_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _apply_deadband(value: float, deadband: float) -> float:
    if deadband <= 0.0:
        return value
    if abs(value) <= deadband:
        return 0.0
    return math.copysign(abs(value) - deadband, value)


class TerminalTeleop:
    """Non-blocking keyboard listener for Stage 1 teleoperation testing."""

    def __init__(self, initial_cmd: tuple[float, float, float] = (0.0, 0.0, 0.0)):
        self.cmd_vx, self.cmd_vy, self.cmd_yaw = initial_cmd
        self.running = False
        self._thread: Optional[threading.Thread] = None
        self._old_settings = None
        self.last_key_desc = "Idle (Press 1 or W to walk)"

    def start(self) -> None:
        if not sys.stdin.isatty():
            print("[WARN] stdin is not a TTY; keyboard teleop disabled.")
            return
        try:
            self._old_settings = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
            self.running = True
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()
            atexit.register(self.stop)
            self._print_hud()
        except Exception as exc:
            print(f"[WARN] Could not initialize terminal teleop: {exc}")

    def stop(self) -> None:
        self.running = False
        if self._old_settings is not None:
            try:
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old_settings)
            except Exception:
                pass
            self._old_settings = None

    @staticmethod
    def _print_hud() -> None:
        print("\n" + "=" * 74)
        print("           ROSpug INTERACTIVE KEYBOARD TELEOPERATION")
        print("=" * 74)
        print("      [W] Faster (+vx)          [Q] Turn Left  (+wz)    [1] Fwd Trot")
        print("  [A] Crab Left (+vy)           [E] Turn Right (-wz)    [2] Arc Left   [3] Arc Right")
        print("  [D] Crab Right (-vy)                                  [4] Pivot Left [5] Pivot Right")
        print("      [S] Slower / Rev (-vx)    [SPACE] STOP (Zero All) [6] Crab Left  [7] Crab Right")
        print("                                                        [8] Fast Arc Left")
        print("=" * 74 + "\n")

    def _worker(self) -> None:
        while self.running:
            try:
                rlist, _, _ = select.select([sys.stdin], [], [], 0.05)
                if not rlist:
                    continue
                ch = sys.stdin.read(1)
                if not ch:
                    break
                ch = ch.lower()
                if ch == "w":
                    self.cmd_vx = round(min(0.28, self.cmd_vx + 0.04), 2)
                    self.last_key_desc = "Speed Up (W)"
                elif ch == "s":
                    self.cmd_vx = round(max(-0.06, self.cmd_vx - 0.04), 2)
                    self.last_key_desc = "Slow Down (S)"
                elif ch == "a":
                    self.cmd_vy = round(min(0.08, self.cmd_vy + 0.02), 2)
                    self.last_key_desc = "Crab Left (A)"
                elif ch == "d":
                    self.cmd_vy = round(max(-0.08, self.cmd_vy - 0.02), 2)
                    self.last_key_desc = "Crab Right (D)"
                elif ch == "q":
                    self.cmd_yaw = round(min(0.45, self.cmd_yaw + 0.08), 2)
                    self.last_key_desc = "Turn Left (Q)"
                elif ch == "e":
                    self.cmd_yaw = round(max(-0.45, self.cmd_yaw - 0.08), 2)
                    self.last_key_desc = "Turn Right (E)"
                elif ch in (" ", "x"):
                    self.cmd_vx, self.cmd_vy, self.cmd_yaw = 0.0, 0.0, 0.0
                    self.last_key_desc = "STOP (Space)"
                elif ch == "1":
                    self.cmd_vx, self.cmd_vy, self.cmd_yaw = 0.20, 0.0, 0.0
                    self.last_key_desc = "Preset 1: Forward Trot"
                elif ch == "2":
                    self.cmd_vx, self.cmd_vy, self.cmd_yaw = 0.15, 0.0, +0.30
                    self.last_key_desc = "Preset 2: Arc Left"
                elif ch == "3":
                    self.cmd_vx, self.cmd_vy, self.cmd_yaw = 0.15, 0.0, -0.30
                    self.last_key_desc = "Preset 3: Arc Right"
                elif ch == "4":
                    self.cmd_vx, self.cmd_vy, self.cmd_yaw = 0.00, 0.0, +0.30
                    self.last_key_desc = "Preset 4: Pivot Left"
                elif ch == "5":
                    self.cmd_vx, self.cmd_vy, self.cmd_yaw = 0.00, 0.0, -0.30
                    self.last_key_desc = "Preset 5: Pivot Right"
                elif ch == "6":
                    self.cmd_vx, self.cmd_vy, self.cmd_yaw = 0.15, +0.06, 0.00
                    self.last_key_desc = "Preset 6: Crab Left"
                elif ch == "7":
                    self.cmd_vx, self.cmd_vy, self.cmd_yaw = 0.15, -0.06, 0.00
                    self.last_key_desc = "Preset 7: Crab Right"
                elif ch == "8":
                    self.cmd_vx, self.cmd_vy, self.cmd_yaw = 0.15, 0.0, +0.45
                    self.last_key_desc = "Preset 8: Fast Arc Left"
            except Exception:
                break


class RospugNavigationNode(Node):
    """Stage 2B 4 Hz Neural Navigation + 10 Hz Safety Reflex Controller."""

    def __init__(
        self,
        mode: str = "neural",
        policy_dir: Optional[Path] = None,
        backend: str = "auto",
        rate_hz: float = 10.0,
        neural_hz: float = 4.0,
        lidar_yaw_offset_deg: float = 0.0,
        front_stop_dist: float = 0.46,
        max_avoid_turn_deg: float = 95.0,
        allow_crab: bool = False,
        max_cmd_vy: float = 0.04,
        teleop_safety: bool = False,
        enable_log: bool = False,
        log_dir: Optional[Path] = None,
        quiet: bool = False,
    ):
        super().__init__("rospug_navigation_node")

        self.declare_parameter("mode", str(mode))
        self.declare_parameter("policy_dir", str(policy_dir) if policy_dir is not None else "")
        self.declare_parameter("backend", str(backend))
        self.declare_parameter("rate_hz", float(rate_hz))
        self.declare_parameter("neural_hz", float(neural_hz))
        self.declare_parameter("lidar_yaw_offset_deg", float(lidar_yaw_offset_deg))
        self.declare_parameter("front_stop_dist", float(front_stop_dist))
        self.declare_parameter("max_avoid_turn_deg", float(max_avoid_turn_deg))
        self.declare_parameter("allow_crab", bool(allow_crab))
        self.declare_parameter("max_cmd_vy", float(max_cmd_vy))
        self.declare_parameter("teleop_safety", bool(teleop_safety))
        self.declare_parameter("enable_log", bool(enable_log))
        self.declare_parameter("log_dir", str(log_dir) if log_dir is not None else "")
        self.declare_parameter("quiet", bool(quiet))

        self.mode = str(self.get_parameter("mode").value)
        policy_dir_param = str(self.get_parameter("policy_dir").value).strip()
        resolved_policy_dir = Path(policy_dir_param) if policy_dir_param else DEFAULT_NAV_POLICY_DIR
        if self.mode == "neural" and not resolved_policy_dir.is_dir():
            raise FileNotFoundError(f"Navigation policy directory not found: {resolved_policy_dir}")
        resolved_backend = str(self.get_parameter("backend").value)

        self.rate_hz = float(self.get_parameter("rate_hz").value)
        self.neural_hz = float(self.get_parameter("neural_hz").value)
        self.lidar_yaw_offset_rad = math.radians(float(self.get_parameter("lidar_yaw_offset_deg").value))
        self.front_stop_dist = float(self.get_parameter("front_stop_dist").value)
        self.max_avoid_turn_rad = math.radians(float(self.get_parameter("max_avoid_turn_deg").value))
        self.allow_crab = bool(self.get_parameter("allow_crab").value)
        self.teleop_safety = bool(self.get_parameter("teleop_safety").value)
        self.quiet = bool(self.get_parameter("quiet").value)

        # Load Stage 2B config parity from env.yaml
        nav_cfg = self._load_nav_yaml(resolved_policy_dir / "env.yaml")
        self.min_cruise_vx = float(nav_cfg.get("min_cruise_vx", 0.12))
        self.max_vx = float(nav_cfg.get("max_cmd_vx", 0.22))
        configured_max_vy = max(0.0, float(self.get_parameter("max_cmd_vy").value))
        self.max_vy = configured_max_vy if self.allow_crab else 0.0
        self.max_wz = float(nav_cfg.get("max_cmd_wz", 0.35))
        self.cmd_ema_alpha = float(nav_cfg.get("cmd_ema_alpha", 0.65))
        self.lidar_max_dist = float(nav_cfg.get("lidar_max_dist", 2.5))
        self.lidar_min_dist = float(nav_cfg.get("lidar_min_dist", 0.12))
        self.stop_dist = float(nav_cfg.get("collision_dist_threshold", 0.22))
        self.clearance_dist = float(nav_cfg.get("caution_dist_threshold", 0.60))

        self.predict_fn = None
        backend_desc = "none"
        if self.mode == "neural":
            self.predict_fn, backend_desc = load_policy_runner(
                pt_path=resolved_policy_dir / "highlevel_nav_policy.pt",
                onnx_path=resolved_policy_dir / "highlevel_nav_policy.onnx",
                backend=resolved_backend,
            )

        # Sensor state
        self.imu_received = False
        self.imu_stamp = 0.0
        self.imu_sim_sec = 0.0
        self.imu_quat_xyzw = [0.0, 0.0, 0.0, 1.0]
        self.imu_ang_vel = [0.0, 0.0, 0.0]
        self.imu_lin_acc = [0.0, 0.0, 0.0]
        self.current_roll = 0.0
        self.current_pitch = 0.0
        self.current_yaw = 0.0
        self.target_yaw: Optional[float] = None
        self.current_gyro_z = 0.0

        self.scan_200_msg: Optional[LaserScan] = None
        self.scan_200_stamp = 0.0
        self.scan_raw_msg: Optional[LaserScan] = None
        self.scan_raw_stamp = 0.0

        self.current_cmd = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.prev_cmd = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self._prev_sectors_36 = np.full(36, self.lidar_max_dist, dtype=np.float32)
        self._avoid_start_yaw: Optional[float] = None
        self._avoid_turn_dir: Optional[float] = None
        self._reflex_dir: Optional[float] = None
        self.last_neural_eval = 0.0
        self.step_count = 0
        self.reflex_active = False

        # Per-tick debug metadata for JSONL logging
        self._last_lidar_meta: dict = {}
        self._last_nav_meta: dict = {}

        resolved_log_dir: Optional[Path] = None
        if bool(self.get_parameter("enable_log").value):
            log_dir_param = str(self.get_parameter("log_dir").value).strip()
            if log_dir_param:
                resolved_log_dir = Path(log_dir_param)
            else:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                resolved_log_dir = LOGS_DIR / f"nav_{self.mode}_{ts}"
        self.log_dir = resolved_log_dir
        self._log_fp = None
        self._log_path: Optional[Path] = None
        self._d_front_hist: list[float] = []
        self._min_clr_hist: list[float] = []
        self._reflex_count = 0
        self._blind_zone_events = 0
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self._log_path = self.log_dir / "nav_debug.jsonl"
            self._log_fp = open(self._log_path, "w", encoding="utf-8")

        self.teleop: Optional[TerminalTeleop] = None
        if self.mode == "teleop":
            self.teleop = TerminalTeleop(initial_cmd=(0.0, 0.0, 0.0))
            self.teleop.start()

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", qos)
        self.hud_pub = self.create_publisher(MarkerArray, "/scan_200/nav_hud", qos)

        self.imu_sub = self.create_subscription(Imu, "/imu", self._cb_imu, qos)
        self.scan_200_sub = self.create_subscription(LaserScan, "/scan_200", self._cb_scan_200, qos)
        self.scan_raw_sub = self.create_subscription(LaserScan, "/scan_rplidar", self._cb_scan_raw, qos)

        self.timer = self.create_timer(1.0 / self.rate_hz, self._on_tick)

        self.get_logger().info(
            f"Navigation node started | mode={self.mode.upper()} [{backend_desc}] | "
            f"lidar_max={self.lidar_max_dist:.2f}m | stop_dist={self.stop_dist:.2f}m | "
            f"max_cmd=({self.max_vx:.2f}, {self.max_vy:.2f}, {self.max_wz:.2f})"
        )

    @staticmethod
    def _load_nav_yaml(yaml_path: Path) -> dict:
        if not yaml_path.is_file():
            return {}
        with open(yaml_path, "r", encoding="utf-8") as f:
            return yaml.load(f, Loader=yaml.UnsafeLoader) or {}

    def _cb_imu(self, msg: Imu) -> None:
        q = msg.orientation
        self.imu_sim_sec = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        self.imu_quat_xyzw = [float(q.x), float(q.y), float(q.z), float(q.w)]
        self.imu_ang_vel = [
            float(msg.angular_velocity.x),
            float(msg.angular_velocity.y),
            float(msg.angular_velocity.z),
        ]
        self.imu_lin_acc = [
            float(msg.linear_acceleration.x),
            float(msg.linear_acceleration.y),
            float(msg.linear_acceleration.z),
        ]
        gx, gy, _ = quat_rotate_inverse_xyzw(q.x, q.y, q.z, q.w, 0.0, 0.0, -1.0)
        self.current_roll, self.current_pitch = gravity_to_roll_pitch(gx, gy)
        self.current_gyro_z = float(msg.angular_velocity.z)

        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        yaw = math.atan2(siny_cosp, cosy_cosp)
        self.current_yaw = yaw
        if self.target_yaw is None:
            self.target_yaw = yaw

        self.imu_received = True
        self.imu_stamp = time.monotonic()

    def _cb_scan_200(self, msg: LaserScan) -> None:
        self.scan_200_msg = msg
        self.scan_200_stamp = time.monotonic()

    def _cb_scan_raw(self, msg: LaserScan) -> None:
        self.scan_raw_msg = msg
        self.scan_raw_stamp = time.monotonic()

    def _active_scan(self) -> tuple[Optional[LaserScan], float, str]:
        now = time.monotonic()
        if self.scan_200_msg is not None and (now - self.scan_200_stamp) < 1.0:
            return self.scan_200_msg, self.scan_200_stamp, "/scan_200"
        if self.scan_raw_msg is not None and (now - self.scan_raw_stamp) < 1.0:
            return self.scan_raw_msg, self.scan_raw_stamp, "/scan_rplidar"
        return None, 0.0, "none"

    def _extract_36_sectors(self, scan: Optional[LaserScan], source_topic: str = "none") -> tuple[np.ndarray, float]:
        if scan is None or len(scan.ranges) == 0:
            self._last_lidar_meta = {"source_topic": source_topic, "total_beams": 0}
            return np.full(36, self.lidar_max_dist, dtype=np.float32), self.lidar_max_dist

        angles = np.arange(len(scan.ranges), dtype=np.float32) * scan.angle_increment + scan.angle_min
        if self.lidar_yaw_offset_rad != 0.0:
            angles = angles + self.lidar_yaw_offset_rad
        angles = np.arctan2(np.sin(angles), np.cos(angles))
        ranges = np.asarray(scan.ranges, dtype=np.float32)

        fov_rad = math.radians(100.0)
        in_fov = (angles >= -fov_rad) & (angles <= fov_rad)
        valid = (
            in_fov
            & (ranges >= self.lidar_min_dist)
            & np.isfinite(ranges)
            & (ranges <= scan.range_max)
        )
        fov_ranges = ranges[in_fov]
        neg_beams = int(np.sum(fov_ranges < 0.0))
        valid_beams = int(np.sum(valid))
        scan_sim_sec = float(scan.header.stamp.sec) + float(scan.header.stamp.nanosec) * 1e-9

        if valid_beams == 0:
            self._last_lidar_meta = {
                "source_topic": source_topic,
                "scan_sim_sec": round(scan_sim_sec, 4),
                "total_fov_beams": int(np.sum(in_fov)),
                "valid_beams": 0,
                "neg_beams": neg_beams,
                "blind_zone_sectors": [],
            }
            return np.full(36, self.lidar_max_dist, dtype=np.float32), self.lidar_max_dist

        active_angles = angles[valid]
        active_ranges = np.clip(ranges[valid], self.lidar_min_dist, self.lidar_max_dist)

        bin_edges = np.linspace(-fov_rad, fov_rad, 37, dtype=np.float32)
        sectors_36 = np.full(36, self.lidar_max_dist, dtype=np.float32)
        has_hit = np.zeros(36, dtype=bool)
        for i in range(36):
            if i == 35:
                mask = (active_angles >= bin_edges[i]) & (active_angles <= bin_edges[i + 1])
            else:
                mask = (active_angles >= bin_edges[i]) & (active_angles < bin_edges[i + 1])
            if np.any(mask):
                sectors_36[i] = float(np.min(active_ranges[mask]))
                has_hit[i] = True

        # Guard against Isaac Sim RPLIDAR_S2E 0.40m near-clip blind zone (rays <0.40m emit -1.0):
        # if a sector has zero valid returns while previously close (<0.58m) or adjacent to a
        # near wall (<0.46m), clamp it to 0.36m (just inside the 0.40m blind floor) instead
        # of treating it as 2.50m open space or triggering false 0.18m side-wall emergency stops.
        filled = sectors_36.copy()
        blind_indices: list[int] = []
        for i in range(36):
            if has_hit[i]:
                continue
            lo = max(0, i - 2)
            hi = min(36, i + 3)
            neighbor_near = bool(np.any(has_hit[lo:hi] & (sectors_36[lo:hi] < 0.46)))
            if self._prev_sectors_36[i] < 0.58 or neighbor_near:
                filled[i] = 0.36
                blind_indices.append(i)

        self._prev_sectors_36 = filled.copy()
        min_clearance = float(np.min(filled))
        self._last_lidar_meta = {
            "source_topic": source_topic,
            "scan_sim_sec": round(scan_sim_sec, 4),
            "total_fov_beams": int(np.sum(in_fov)),
            "valid_beams": valid_beams,
            "neg_beams": neg_beams,
            "raw_min_pos": round(float(np.min(active_ranges)), 4),
            "sectors_36_raw": [round(float(x), 4) for x in sectors_36],
            "sectors_36": [round(float(x), 4) for x in filled],
            "blind_zone_sectors": blind_indices,
        }
        return filled, min_clearance

    def _compute_neural_cmd(self, sectors_36: np.ndarray, min_clr: float) -> Twist:
        cmd = Twist()
        d_right = float(np.min(sectors_36[0:14]))
        d_front = float(np.min(sectors_36[14:22]))
        d_left = float(np.min(sectors_36[22:36]))
        trapped_3_sides = (d_front < 0.72) and (d_left < 0.72) and (d_right < 0.72)
        front_blind = any(14 <= idx < 22 for idx in self._last_lidar_meta.get("blind_zone_sectors", []))

        # Hard 10 Hz safety reflex ONLY when front path is critically close (< front_stop_dist
        # or front blind-zone dropout), never freezing forward motion for a parallel side wall.
        if d_front < self.front_stop_dist or front_blind or min_clr < self.stop_dist:
            self.reflex_active = True
            if self._reflex_dir is None:
                if self._avoid_turn_dir is not None and not trapped_3_sides:
                    self._reflex_dir = self._avoid_turn_dir
                else:
                    right_sum = float(np.sum(sectors_36[:18]))
                    left_sum = float(np.sum(sectors_36[18:]))
                    self._reflex_dir = +1.0 if left_sum >= right_sum else -1.0
            self.prev_cmd = self.current_cmd.copy()
            self.current_cmd = np.array([0.0, 0.0, self._reflex_dir * 0.32], dtype=np.float32)
            cmd.angular.z = float(self.current_cmd[2])
            self._last_nav_meta = {
                "neural_updated": False,
                "trapped_3_sides": trapped_3_sides,
                "reflex_active": True,
                "reflex_dir": float(self._reflex_dir),
            }
            return cmd

        if d_front >= 0.65:
            self._reflex_dir = None
        self.reflex_active = False

        now = time.monotonic()
        neural_period = 1.0 / max(self.neural_hz, 1.0)
        if (now - self.last_neural_eval) < (neural_period - 0.005):
            cmd.linear.x = float(np.clip(self.current_cmd[0], 0.0, self.max_vx))
            cmd.linear.y = float(np.clip(self.current_cmd[1], -self.max_vy, self.max_vy))
            cmd.angular.z = float(np.clip(self.current_cmd[2], -self.max_wz, self.max_wz))
            self._last_nav_meta = {
                "neural_updated": False,
                "trapped_3_sides": trapped_3_sides,
                "reflex_active": False,
            }
            return cmd
        self.last_neural_eval = now

        obs_48 = np.zeros((1, 48), dtype=np.float32)
        obs_48[0, 0:36] = sectors_36 / self.lidar_max_dist
        obs_48[0, 36] = d_front / self.lidar_max_dist
        obs_48[0, 37] = d_left / self.lidar_max_dist
        obs_48[0, 38] = d_right / self.lidar_max_dist
        obs_48[0, 39] = self.current_roll
        obs_48[0, 40] = self.current_pitch
        obs_48[0, 41] = self.current_gyro_z
        obs_48[0, 42:45] = self.current_cmd
        obs_48[0, 45:48] = self.prev_cmd

        t0 = time.perf_counter()
        logits = self.predict_fn(obs_48)  # (3,)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        # Action mapping + safety gates
        min_vx = self.min_cruise_vx if d_front >= 0.55 else 0.0
        raw_vx = min_vx + 0.5 * (math.tanh(float(logits[0])) + 1.0) * (self.max_vx - min_vx)
        target_vy = math.tanh(float(logits[1])) * self.max_vy if self.allow_crab else 0.0
        target_wz = math.tanh(float(logits[2])) * self.max_wz

        # Clear-corridor yaw damping only when path ahead & flanks are genuinely open;
        # when an obstacle is ahead (d_front < 0.75m), never clamp target_wz to 0 (prevents deadlocks).
        if d_front >= 0.90:
            self._avoid_start_yaw = None
            self._avoid_turn_dir = None
            if d_left >= 0.55 and d_right >= 0.55:
                target_wz = _apply_deadband(target_wz, 0.12)
            else:
                away_dir = +1.0 if d_left >= d_right else -1.0
                target_wz = away_dir * min(0.14, max(0.05, abs(target_wz) * 0.5))
        elif d_front < 0.75:
            if self._avoid_start_yaw is None:
                self._avoid_start_yaw = self.current_yaw
                left_open = float(np.mean(sectors_36[22:]))
                right_open = float(np.mean(sectors_36[:14]))
                self._avoid_turn_dir = +1.0 if left_open >= right_open else -1.0
            # Keep turning toward open space until front clears, never freezing wz=0 while blocked.
            if d_front < 0.62 and abs(target_wz) < 0.18 and self._avoid_turn_dir is not None:
                target_wz = self._avoid_turn_dir * 0.28
            elif (
                not trapped_3_sides
                and self._avoid_turn_dir is not None
                and abs(wrap_to_pi(self.current_yaw - self._avoid_start_yaw)) < self.max_avoid_turn_rad
                and target_wz * self._avoid_turn_dir < 0.0
            ):
                target_wz = self._avoid_turn_dir * max(0.22, abs(target_wz))

        turn_ratio = abs(target_wz) / max(self.max_wz, 1e-4)
        vx_cap = self.max_vx * (1.0 - 0.45 * turn_ratio)

        # Front-obstacle braking gate matching RospugNavEnv (0.65m -> 0.42m)
        front_scale = max(0.0, min(1.0, (d_front - 0.42) / (0.65 - 0.42)))
        front_vx_cap = self.max_vx * front_scale

        target_vx = min(raw_vx, vx_cap, front_vx_cap)
        target_cmd = np.array([target_vx, target_vy, target_wz], dtype=np.float32)

        alpha = self.cmd_ema_alpha
        new_cmd = alpha * target_cmd + (1.0 - alpha) * self.current_cmd

        self.prev_cmd = self.current_cmd.copy()
        self.current_cmd = new_cmd.astype(np.float32)

        cmd.linear.x = float(np.clip(self.current_cmd[0], 0.0, self.max_vx))
        cmd.linear.y = float(np.clip(self.current_cmd[1], -self.max_vy, self.max_vy))
        cmd.angular.z = float(np.clip(self.current_cmd[2], -self.max_wz, self.max_wz))

        turned_deg = (
            math.degrees(abs(wrap_to_pi(self.current_yaw - self._avoid_start_yaw)))
            if self._avoid_start_yaw is not None
            else 0.0
        )
        self._last_nav_meta = {
            "neural_updated": True,
            "infer_ms": round(infer_ms, 3),
            "raw_policy_logits": [round(float(x), 5) for x in logits],
            "pre_gate_cmd": [round(raw_vx, 4), round(target_vy, 4), round(target_wz, 4)],
            "turn_vx_cap": round(vx_cap, 4),
            "front_vx_cap": round(front_vx_cap, 4),
            "trapped_3_sides": trapped_3_sides,
            "reflex_active": False,
            "avoid_turn_dir": self._avoid_turn_dir,
            "avoid_turned_deg": round(turned_deg, 2),
        }
        return cmd

    def _compute_classical_cmd(self, sectors_36: np.ndarray, min_clr: float) -> Twist:
        d_c = float(np.min(sectors_36[14:22]))
        d_fl = float(np.min(sectors_36[22:29]))
        d_fr = float(np.min(sectors_36[7:14]))
        d_l = float(np.min(sectors_36[29:]))
        d_r = float(np.min(sectors_36[:7]))

        target_yaw = self.target_yaw if self.target_yaw is not None else self.current_yaw
        heading_err = wrap_to_pi(target_yaw - self.current_yaw)
        cmd_yaw = float(np.clip(1.5 * heading_err - 0.15 * self.current_gyro_z, -self.max_wz, self.max_wz))
        cmd_vx = 0.20
        cmd_vy = 0.0
        self.reflex_active = False

        if min_clr < self.stop_dist or d_c < self.stop_dist:
            self.reflex_active = True
            cmd_vx = 0.0
            pivot_dir = +1.0 if (d_fl + d_l) >= (d_fr + d_r) else -1.0
            cmd_yaw = pivot_dir * 0.35
            self.target_yaw = self.current_yaw + pivot_dir * math.radians(25.0)
        elif d_c < self.clearance_dist:
            left_open = (d_fl > self.clearance_dist) and (d_l > 0.40)
            right_open = (d_fr > self.clearance_dist) and (d_r > 0.40)
            slow = float(np.clip((d_c - self.stop_dist) / (self.clearance_dist - self.stop_dist), 0.2, 1.0))
            cmd_vx = 0.20 * slow
            if left_open and not right_open:
                cmd_vy = +self.max_vy
            elif right_open and not left_open:
                cmd_vy = -self.max_vy
            else:
                turn_dir = +1.0 if (d_fl + d_l) >= (d_fr + d_r) else -1.0
                cmd_yaw = turn_dir * 0.30
                self.target_yaw = self.current_yaw + turn_dir * math.radians(15.0)

        self.prev_cmd = self.current_cmd.copy()
        self.current_cmd = np.array([cmd_vx, cmd_vy, cmd_yaw], dtype=np.float32)

        cmd = Twist()
        cmd.linear.x = float(np.clip(cmd_vx, 0.0, self.max_vx))
        cmd.linear.y = float(np.clip(cmd_vy, -self.max_vy, self.max_vy))
        cmd.angular.z = float(np.clip(cmd_yaw, -self.max_wz, self.max_wz))
        return cmd

    def _compute_teleop_cmd(self, sectors_36: np.ndarray, min_clr: float) -> Twist:
        cmd = Twist()
        if self.teleop is not None:
            vx, vy, wz = self.teleop.cmd_vx, self.teleop.cmd_vy, self.teleop.cmd_yaw
        else:
            vx, vy, wz = 0.0, 0.0, 0.0

        self.reflex_active = False
        if self.teleop_safety and min_clr < self.stop_dist:
            self.reflex_active = True
            right_sum = float(np.sum(sectors_36[:18]))
            left_sum = float(np.sum(sectors_36[18:]))
            pivot_dir = +1.0 if left_sum >= right_sum else -1.0
            vx, vy, wz = 0.0, 0.0, pivot_dir * 0.30

        self.prev_cmd = self.current_cmd.copy()
        self.current_cmd = np.array([vx, vy, wz], dtype=np.float32)
        cmd.linear.x = float(vx)
        cmd.linear.y = float(vy)
        cmd.angular.z = float(wz)
        return cmd

    def _publish_nav_hud(self, sectors_36: np.ndarray, min_clr: float, cmd: Twist) -> None:
        arr = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        lifetime = Duration(sec=0, nanosec=350_000_000)

        d_right = float(np.min(sectors_36[0:14]))
        d_front = float(np.min(sectors_36[14:22]))
        d_left = float(np.min(sectors_36[22:36]))

        # Arrow marker representing commanded velocity vector
        arrow = Marker()
        arrow.header.frame_id = "sim_lidar"
        arrow.header.stamp = stamp
        arrow.ns = "rospug_nav_hud"
        arrow.id = 0
        arrow.type = Marker.ARROW
        arrow.action = Marker.ADD
        arrow.lifetime = lifetime
        arrow.scale.x = 0.03
        arrow.scale.y = 0.06
        arrow.scale.z = 0.08
        arrow.pose.orientation.w = 1.0

        end_x = max(0.05, cmd.linear.x * 3.0) if abs(cmd.linear.x) > 0.01 else 0.05
        end_y = cmd.linear.y * 3.0 + cmd.angular.z * 0.8
        arrow.points = [
            Point(x=0.0, y=0.0, z=0.0),
            Point(x=float(end_x), y=float(end_y), z=0.0),
        ]
        if self.reflex_active:
            arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = 1.0, 0.15, 0.15, 1.0
        elif d_front < 0.65:
            arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = 1.0, 0.75, 0.10, 1.0
        else:
            arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = 0.15, 0.90, 1.0, 1.0
        arr.markers.append(arrow)

        # Text HUD marker
        text = Marker()
        text.header.frame_id = "sim_lidar"
        text.header.stamp = stamp
        text.ns = "rospug_nav_hud"
        text.id = 1
        text.type = Marker.TEXT_VIEW_FACING
        text.action = Marker.ADD
        text.lifetime = lifetime
        text.pose.position = Point(x=0.0, y=0.0, z=0.35)
        text.pose.orientation.w = 1.0
        text.scale.z = 0.09
        text.color.r, text.color.g, text.color.b, text.color.a = 1.0, 1.0, 1.0, 0.95
        reflex_tag = " [REFLEX]" if self.reflex_active else ""
        text.text = (
            f"{self.mode.upper()}{reflex_tag}\n"
            f"cmd=({cmd.linear.x:+.2f}, {cmd.linear.y:+.2f}, {cmd.angular.z:+.2f})\n"
            f"F:{d_front:.2f} L:{d_left:.2f} R:{d_right:.2f} min:{min_clr:.2f}m"
        )
        arr.markers.append(text)
        self.hud_pub.publish(arr)

    def _on_tick(self) -> None:
        scan_msg, _, scan_topic = self._active_scan()
        sectors_36, min_clr = self._extract_36_sectors(scan_msg, source_topic=scan_topic)
        self._last_nav_meta = {}

        if self.mode == "teleop":
            cmd = self._compute_teleop_cmd(sectors_36, min_clr)
        elif not self.imu_received or (self.mode in ("neural", "classical") and scan_msg is None):
            if self.step_count % 10 == 0:
                missing = []
                if not self.imu_received:
                    missing.append("/imu")
                if scan_msg is None:
                    missing.append("/scan_200 or /scan_rplidar")
                self.get_logger().info(f"Waiting for {', '.join(missing)} from Isaac Sim...")
            self.step_count += 1
            self.cmd_pub.publish(Twist())
            return
        elif self.mode == "neural":
            cmd = self._compute_neural_cmd(sectors_36, min_clr)
        else:
            cmd = self._compute_classical_cmd(sectors_36, min_clr)

        self.cmd_pub.publish(cmd)
        self._publish_nav_hud(sectors_36, min_clr, cmd)

        self.step_count += 1
        d_front = float(np.min(sectors_36[14:22]))
        d_left = float(np.min(sectors_36[22:36]))
        d_right = float(np.min(sectors_36[0:14]))
        self._d_front_hist.append(d_front)
        self._min_clr_hist.append(min_clr)
        if self.reflex_active:
            self._reflex_count += 1
        if self._last_lidar_meta.get("blind_zone_sectors"):
            self._blind_zone_events += 1

        if self._log_fp is not None:
            record = {
                "t_wall": round(time.time(), 4),
                "t_sim_sec": round(self.imu_sim_sec, 4),
                "step": self.step_count,
                "mode": self.mode,
                "imu": {
                    "orientation_xyzw": [round(x, 5) for x in self.imu_quat_xyzw],
                    "roll_deg": round(math.degrees(self.current_roll), 3),
                    "pitch_deg": round(math.degrees(self.current_pitch), 3),
                    "yaw_deg": round(math.degrees(self.current_yaw), 3),
                    "ang_vel_xyz": [round(x, 4) for x in self.imu_ang_vel],
                    "lin_acc_xyz": [round(x, 4) for x in self.imu_lin_acc],
                },
                "lidar": self._last_lidar_meta,
                "clearances": {
                    "d_front": round(d_front, 4),
                    "d_left": round(d_left, 4),
                    "d_right": round(d_right, 4),
                    "min_clr": round(min_clr, 4),
                },
                "nav_decision": {
                    **self._last_nav_meta,
                    "cmd_vel": [round(cmd.linear.x, 4), round(cmd.linear.y, 4), round(cmd.angular.z, 4)],
                    "prev_cmd": [round(float(x), 4) for x in self.prev_cmd],
                },
            }
            self._log_fp.write(json.dumps(record) + "\n")
            if self.step_count % 10 == 0:
                self._log_fp.flush()

        if not self.quiet and self.step_count % 5 == 0:
            tag = f" [{self.teleop.last_key_desc}]" if self.teleop else (" [REFLEX]" if self.reflex_active else "")
            self.get_logger().info(
                f"[HL:{self.mode}{tag}] cmd=({cmd.linear.x:+.2f},{cmd.linear.y:+.2f},{cmd.angular.z:+.2f}) | "
                f"clr(F={d_front:.2f}, L={d_left:.2f}, R={d_right:.2f}, min={min_clr:.2f}m)"
            )

    def close_logs(self) -> None:
        if self._log_fp is not None:
            try:
                self._log_fp.flush()
                self._log_fp.close()
            except Exception:
                pass
            self._log_fp = None
        if self.log_dir is not None and self._min_clr_hist:
            df = np.asarray(self._d_front_hist, dtype=np.float64)
            mc = np.asarray(self._min_clr_hist, dtype=np.float64)
            summary = {
                "mode": self.mode,
                "total_ticks": int(self.step_count),
                "reflex_ticks": int(self._reflex_count),
                "blind_zone_latch_ticks": int(self._blind_zone_events),
                "d_front_m": {
                    "min": round(float(df.min()), 4),
                    "mean": round(float(df.mean()), 4),
                    "max": round(float(df.max()), 4),
                },
                "min_clearance_m": {
                    "min": round(float(mc.min()), 4),
                    "mean": round(float(mc.mean()), 4),
                    "max": round(float(mc.max()), 4),
                },
                "jsonl_file": str(self._log_path) if self._log_path else None,
            }
            try:
                (self.log_dir / "nav_summary.json").write_text(
                    json.dumps(summary, indent=2), encoding="utf-8"
                )
            except Exception:
                pass

    def stop_robot(self) -> None:
        if self.teleop is not None:
            self.teleop.stop()
        if not rclpy.ok():
            return
        try:
            self.cmd_pub.publish(Twist())
        except Exception:
            pass


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ROSpug Stage 2B Navigation & Avoidance Node")
    parser.add_argument(
        "--mode",
        choices=["neural", "classical", "teleop"],
        default="neural",
        help="Control mode (default: neural)",
    )
    parser.add_argument(
        "--policy-dir",
        type=Path,
        default=None,
        help="Directory containing highlevel_nav_policy.pt/.onnx and env.yaml",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "torch", "onnx"],
        default="auto",
        help="Inference backend (default: auto)",
    )
    parser.add_argument("--rate-hz", type=float, default=10.0, help="Publish/reflex rate in Hz (default: 10.0)")
    parser.add_argument("--neural-hz", type=float, default=4.0, help="Neural inference rate in Hz (default: 4.0)")
    parser.add_argument(
        "--lidar-yaw-offset-deg",
        type=float,
        default=0.0,
        help="Optional static yaw offset in degrees to align LiDAR 0-deg with robot +X",
    )
    parser.add_argument(
        "--front-stop-dist",
        type=float,
        default=0.46,
        help="Front clearance threshold (m) for hard safety stop/pivot reflex (default: 0.46)",
    )
    parser.add_argument(
        "--max-avoid-turn-deg",
        type=float,
        default=95.0,
        help="Max cumulative avoidance turn (deg) when not trapped on 3 sides (default: 95.0)",
    )
    parser.add_argument(
        "--allow-crab",
        action="store_true",
        help="Allow lateral vy crabbing during navigation (disabled by default to reduce roll)",
    )
    parser.add_argument(
        "--max-cmd-vy",
        type=float,
        default=0.04,
        help="Lateral vy speed cap (m/s) when --allow-crab is enabled (default: 0.04)",
    )
    parser.add_argument(
        "--teleop-safety",
        action="store_true",
        help="Enable <0.22m collision reflex override even in teleop mode",
    )
    parser.add_argument("--log-dir", type=Path, default=None, help="Directory for nav_debug.jsonl/summary.json")
    parser.add_argument("--log", action="store_true", help="Enable JSONL/JSON debug telemetry logging")
    parser.add_argument("--no-log", action="store_true", help="Disable JSON debug logging (default)")
    parser.add_argument("--quiet", action="store_true", help="Suppress periodic telemetry info logs")
    return parser.parse_args(argv)


def main() -> int:
    cli_args = remove_ros_args(args=sys.argv)[1:]
    args = parse_args(cli_args)

    rclpy.init(args=sys.argv)
    node: Optional[RospugNavigationNode] = None
    try:
        node = RospugNavigationNode(
            mode=args.mode,
            policy_dir=args.policy_dir,
            backend=args.backend,
            rate_hz=args.rate_hz,
            neural_hz=args.neural_hz,
            lidar_yaw_offset_deg=args.lidar_yaw_offset_deg,
            front_stop_dist=args.front_stop_dist,
            max_avoid_turn_deg=args.max_avoid_turn_deg,
            allow_crab=args.allow_crab,
            max_cmd_vy=args.max_cmd_vy,
            teleop_safety=args.teleop_safety,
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
            node.stop_robot()
            node.close_logs()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
