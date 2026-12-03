#!/usr/bin/env python3
"""Unified ROS 2 Jazzy launcher for ROSpug Isaac Sim deployment.

Launches:
  1. rospug_sim.visualize_lidar_rays (/scan_rplidar -> /scan_200 + /scan_200/rays + RViz2)
  2. rospug_sim.locomotion_node      (20 Hz Stage 1 omnidirectional CPG-RL locomotion)
  3. rospug_sim.navigation_node      (4 Hz Stage 2B obstacle avoidance, classical, or teleop)

Usage (after sourcing /opt/ros/jazzy/setup.bash and pressing Play in Isaac Sim):
  python3 deploy_rospug_sim.py --mode neural
  python3 deploy_rospug_sim.py --mode teleop
  python3 deploy_rospug_sim.py --mode neural --profile rear_swing --no-rviz
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time


SCRIPT_DIR = Path(__file__).resolve().parent
REQUIRED_SIM_TOPICS = ["/imu", "/joint_states", "/scan_rplidar"]


def topic_has_publisher(topic_name: str) -> bool:
    try:
        res = subprocess.run(
            ["ros2", "topic", "info", topic_name],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    for line in res.stdout.splitlines():
        if line.strip().startswith("Publisher count:"):
            try:
                return int(line.split(":", 1)[1].strip()) > 0
            except ValueError:
                return False
    return False


def check_isaac_sim_topics() -> None:
    missing = [t for t in REQUIRED_SIM_TOPICS if not topic_has_publisher(t)]
    if missing:
        print(
            f"[WARN] Isaac Sim publishers not yet active on: {', '.join(missing)}.\n"
            "       Make sure scenes/warehouse_ros_pug.usd is open and PLAY is pressed in Isaac Sim."
        )
    else:
        print("[INFO] Isaac Sim ROS 2 publishers detected (/imu, /joint_states, /scan_rplidar).")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deploy ROSpug Stage 1 + Stage 2B policies in Isaac Sim")
    parser.add_argument(
        "--mode",
        choices=["neural", "classical", "teleop"],
        default="neural",
        help="High-level mode (default: neural Stage 2B obstacle avoidance)",
    )
    parser.add_argument(
        "--profile",
        choices=["auto", "rear_swing", "scratch_omni"],
        default="auto",
        help="Stage 1 policy profile (default: auto -> scratch_omni)",
    )
    parser.add_argument(
        "--actuation-mode",
        choices=["position", "actuator_net"],
        default="position",
        help="Joint command type sent to Isaac Sim (default: position)",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "tensorrt", "trt", "torch", "onnx"],
        default="auto",
        help="Model inference backend (default: auto)",
    )
    parser.add_argument("--no-rviz", action="store_true", help="Run LiDAR filter & ray markers without RViz2 GUI")
    parser.add_argument("--no-vis", action="store_true", help="Skip launching rospug_sim.visualize_lidar_rays entirely")
    parser.add_argument("--lidar-yaw-offset-deg", type=float, default=0.0, help="LiDAR static yaw offset in degrees")
    parser.add_argument("--front-stop-dist", type=float, default=0.46, help="Front hard-stop reflex distance in meters")
    parser.add_argument("--max-avoid-turn-deg", type=float, default=95.0, help="Max avoidance turn without dead-end trap")
    parser.add_argument("--allow-crab", action="store_true", help="Enable lateral vy crabbing during neural navigation")
    parser.add_argument("--hip-res-scale", type=float, default=1.0, help="Scale on Stage 1 policy hip residual (default: 1.0)")
    parser.add_argument("--calf-scale", type=float, default=1.0, help="Scale on Stage 1 calf swing amplitude (default: 1.0)")
    parser.add_argument("--roll-damping-gain", type=float, default=0.0, help="Roll-rate damping on hip abduction (default: 0.0)")
    parser.add_argument("--roll-comp-gain", type=float, default=None, help="Override pmtg_roll_comp_gain (default: env.yaml 0.35)")
    parser.add_argument("--log-dir", type=Path, default=None, help="Session log directory (enables logging into this dir)")
    parser.add_argument("--log", action="store_true", help="Enable JSONL/JSON debug telemetry logging under logs/")
    parser.add_argument("--no-log", action="store_true", help="Disable JSON debug logging (default)")
    parser.add_argument("--teleop-safety", action="store_true", help="Enable <0.22m reflex override in teleop mode")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if shutil.which("ros2") is None:
        print("[ERROR] 'ros2' not found in PATH. Run: source /opt/ros/jazzy/setup.bash", file=sys.stderr)
        return 2

    profile = args.profile
    if profile == "auto":
        profile = "scratch_omni"

    session_log_dir = None
    log_enabled = (args.log or args.log_dir is not None) and not args.no_log
    if log_enabled:
        if args.log_dir is not None:
            session_log_dir = args.log_dir
        else:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            session_log_dir = SCRIPT_DIR / "logs" / f"session_{ts}_{args.mode}"
        session_log_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "started_at": datetime.now().isoformat(),
            "mode": args.mode,
            "profile": profile,
            "actuation_mode": args.actuation_mode,
            "backend": args.backend,
            "front_stop_dist": args.front_stop_dist,
            "max_avoid_turn_deg": args.max_avoid_turn_deg,
            "allow_crab": args.allow_crab,
            "hip_res_scale": args.hip_res_scale,
            "calf_scale": args.calf_scale,
            "roll_damping_gain": args.roll_damping_gain,
            "roll_comp_gain": args.roll_comp_gain,
            "lidar_yaw_offset_deg": args.lidar_yaw_offset_deg,
        }
        (session_log_dir / "session_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("=" * 72)
    print("  ROSpug Isaac Sim Hierarchical Policy Deployment")
    print("=" * 72)
    print(f"  High-Level Mode  : {args.mode}")
    print(f"  Low-Level Profile: {profile} (20 Hz)")
    print(f"  Actuation Mode   : {args.actuation_mode}")
    print(f"  Inference Backend: {args.backend}")
    print(f"  RViz2 Enabled    : {not (args.no_rviz or args.no_vis)}")
    print(f"  Debug Logs Dir   : {session_log_dir if session_log_dir else 'disabled'}")
    print("=" * 72)

    check_isaac_sim_topics()

    py = sys.executable
    child_env = os.environ.copy()
    existing_py_path = child_env.get("PYTHONPATH", "")
    child_env["PYTHONPATH"] = (
        f"{SCRIPT_DIR}{os.pathsep}{existing_py_path}" if existing_py_path else str(SCRIPT_DIR)
    )
    children: list[tuple[str, subprocess.Popen]] = []

    def shutdown_children() -> None:
        prev_handler = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            for _, proc in reversed(children):
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
            deadline = time.monotonic() + 3.0
            for _, proc in reversed(children):
                if proc.poll() is None:
                    rem = max(0.1, deadline - time.monotonic())
                    try:
                        proc.wait(timeout=rem)
                    except subprocess.TimeoutExpired:
                        proc.terminate()
            for _, proc in reversed(children):
                if proc.poll() is None:
                    try:
                        proc.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
        finally:
            signal.signal(signal.SIGINT, prev_handler)

    try:
        # 1. LiDAR filter + ray markers + RViz2
        if not args.no_vis:
            vis_cmd = [py, "-m", "rospug_sim.visualize_lidar_rays"]
            if args.no_rviz:
                vis_cmd.append("--no-rviz")
            vis_proc = subprocess.Popen(
                vis_cmd,
                env=child_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL if args.mode == "teleop" else None,
                stderr=subprocess.DEVNULL if args.mode == "teleop" else None,
            )
            children.append(("visualize_lidar_rays", vis_proc))
            time.sleep(1.5)

        # 2. Stage 1 Low-Level CPG-RL Locomotion Node (20 Hz)
        ll_cmd = [
            py,
            "-m",
            "rospug_sim.locomotion_node",
            "--profile",
            profile,
            "--backend",
            args.backend,
            "--actuation-mode",
            args.actuation_mode,
            "--hip-res-scale",
            str(args.hip_res_scale),
            "--calf-scale",
            str(args.calf_scale),
            "--roll-damping-gain",
            str(args.roll_damping_gain),
        ]
        if args.roll_comp_gain is not None:
            ll_cmd.extend(["--roll-comp-gain", str(args.roll_comp_gain)])
        if session_log_dir is not None:
            ll_cmd.extend(["--log-dir", str(session_log_dir)])
        else:
            ll_cmd.append("--no-log")
        if args.mode == "teleop":
            ll_cmd.append("--quiet")
        ll_proc = subprocess.Popen(
            ll_cmd,
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL if args.mode == "teleop" else None,
            stderr=subprocess.DEVNULL if args.mode == "teleop" else None,
        )
        children.append(("locomotion_node", ll_proc))
        time.sleep(0.5)

        # 3. Stage 2B High-Level Navigation / Teleop Node (4 Hz / 10 Hz)
        hl_cmd = [
            py,
            "-m",
            "rospug_sim.navigation_node",
            "--mode",
            args.mode,
            "--backend",
            args.backend,
            "--lidar-yaw-offset-deg",
            str(args.lidar_yaw_offset_deg),
            "--front-stop-dist",
            str(args.front_stop_dist),
            "--max-avoid-turn-deg",
            str(args.max_avoid_turn_deg),
        ]
        if session_log_dir is not None:
            hl_cmd.extend(["--log-dir", str(session_log_dir)])
        else:
            hl_cmd.append("--no-log")
        if args.allow_crab:
            hl_cmd.append("--allow-crab")
        if args.teleop_safety:
            hl_cmd.append("--teleop-safety")
        hl_proc = subprocess.Popen(hl_cmd, env=child_env)
        children.append(("navigation_node", hl_proc))

        print("[READY] All deployment nodes running. Press Ctrl+C to stop cleanly.\n")
        while True:
            for name, proc in children:
                rc = proc.poll()
                if rc is not None:
                    print(f"\n[WARN] Process '{name}' exited with code {rc}.")
                    return rc
            time.sleep(0.5)

    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        print("\n[INFO] Stopping ROSpug deployment nodes...")
        return 0
    finally:
        shutdown_children()
        if session_log_dir is not None:
            print(f"[INFO] Debug logs saved under: {session_log_dir}")


if __name__ == "__main__":
    raise SystemExit(main())
