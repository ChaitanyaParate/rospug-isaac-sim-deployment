# ROSpug Isaac Sim Deployment (`ROS 2 Jazzy`)

Closed-loop deployment of the trained **ROSpug** hierarchical CPG-RL locomotion and LiDAR navigation policies inside **NVIDIA Isaac Sim 6.0** ([warehouse_ros_pug.usd](file:///home/chaitanya/rospug_sim_deployment/warehouse_ros_pug.usd)) over **ROS 2 Jazzy**.

## Architecture

```text
Isaac Sim (120 Hz PhysX, warehouse_ros_pug.usd)
  ├── /scan_rplidar ──► visualize_lidar_rays.py ──► /scan_200, /scan_200/rays
  │                                                      │
  ├── /imu ─────────────┬────────────────────────────────▼
  │                     │                       rospug_navigation_node.py
  │                     │                       (4 Hz Stage 2B PPO / 10 Hz safety)
  │                     │                                │ /cmd_vel [vx, vy, wz]
  │                     ▼                                ▼
  └── /joint_states ──► rospug_locomotion_node.py ◄──────┘
                        (20 Hz Stage 1 PPO, 120 Hz CPG substeps)
                                 │ /joint_command (12D position targets)
                                 ▼
                        Isaac Sim ROS_Control (120 Hz)
```

- **Stage 2B High-Level Navigation** ([rospug_navigation_node.py](file:///home/chaitanya/rospug_sim_deployment/rospug_navigation_node.py)): Evaluates the 48D PPO navigation policy (`highlevel_nav_policy.pt`) at **4 Hz** on 36-sector `2.5 m` LiDAR clearances (`[-100°, +100°]`), IMU roll/pitch/yaw rate, and previous commands, with **10 Hz** safety reflex checks, `0.40 m` RPLIDAR blind-zone latching, and RViz2 HUD markers (`/scan_200/nav_hud`). Also supports `classical` and `teleop` modes.
- **Stage 1 Low-Level Locomotion** ([rospug_locomotion_node.py](file:///home/chaitanya/rospug_sim_deployment/rospug_locomotion_node.py), [rospug_cpg_core.py](file:///home/chaitanya/rospug_sim_deployment/rospug_cpg_core.py)): Evaluates the 60D Stage 1 CPG-RL policy (`scratch_omni` by default, or `rear_swing`) every **6 simulation substeps (20 Hz sim time)**, steps the Hopf trot oscillator + `SoftwareActuatorObserver` on every **120 Hz** `/imu` substep (matching Isaac Lab `DirectRLEnv.step()` decimation parity and GPO `tanh`), and publishes 12D joint position targets on `/joint_command`.
- **200° LiDAR Visualization** ([visualize_lidar_rays.py](file:///home/chaitanya/rospug_sim_deployment/visualize_lidar_rays.py)): Runs `laser_filters` (`/scan_rplidar -> /scan_200`), publishes green hit-ray `LINE_LIST` markers (`/scan_200/rays`), fallback static TF (`world -> base_link -> sim_lidar` if needed), and launches RViz2.

---

## Repository Contents

| Path | Description |
| :--- | :--- |
| [deploy_rospug_sim.py](file:///home/chaitanya/rospug_sim_deployment/deploy_rospug_sim.py) | Unified launcher starting LiDAR visualization, locomotion, navigation, and session logging |
| [rospug_locomotion_node.py](file:///home/chaitanya/rospug_sim_deployment/rospug_locomotion_node.py) | Stage 1 CPG-RL locomotion ROS 2 node (`20 Hz` policy / `120 Hz` CPG substeps) |
| [rospug_navigation_node.py](file:///home/chaitanya/rospug_sim_deployment/rospug_navigation_node.py) | Stage 2B neural avoidance (`4 Hz`/`10 Hz`), classical reactive fallback, and keyboard teleop |
| [rospug_cpg_core.py](file:///home/chaitanya/rospug_sim_deployment/rospug_cpg_core.py) | Shared `HopfCPGTrot`, `SoftwareActuatorObserver`, PMTG decoder, quaternion/IMU math, and policy loader |
| [visualize_lidar_rays.py](file:///home/chaitanya/rospug_sim_deployment/visualize_lidar_rays.py) | 200° `LaserScan` filter, `/scan_200/rays` marker publisher, and RViz2 launcher |
| [warehouse_ros_pug.usd](file:///home/chaitanya/rospug_sim_deployment/warehouse_ros_pug.usd) | Isaac Sim 6.0 warehouse scene with ROSpug, RTX RPLIDAR S2E, IMU, and ROS 2 OmniGraphs |
| [policies/](file:///home/chaitanya/rospug_sim_deployment/policies) | Local checkpoints: `stage1_scratch_omni/`, `stage1_rear_swing/`, `stage2b_nav/`, and `actuator_net.pt` |
| `logs/` | Per-run debug JSONL telemetry and JSON summaries (`session_<timestamp>_<mode>/`) |

### Bundled Policies

- `policies/stage1_scratch_omni/` (`policy.pt`, `policy.onnx`, `env.yaml`): Stage 1 `scratch_omni` checkpoint — default low-level controller (matches the frozen Stage 1 policy used to train Stage 2B navigation).
- `policies/stage1_rear_swing/` (`policy.pt`, `policy.onnx`, `env.yaml`): Stage 1 `rear_swing` checkpoint with higher rear calf swing envelope (`pmtg_calf_amp_max_rear = 0.75`).
- `policies/stage2b_nav/` (`highlevel_nav_policy.pt`, `highlevel_nav_policy.onnx`, `env.yaml`): Stage 2B neural obstacle avoidance policy (`48D -> 3D`).
- `policies/actuator_net.pt`: Trained ActuatorNet MLP (`--actuation-mode actuator_net` requires `stiffness=0, damping=0` in USD; default deployment uses `position` mode with USD PD gains below).

---

## Isaac Sim USD Physics Setup

[warehouse_ros_pug.usd](file:///home/chaitanya/rospug_sim_deployment/warehouse_ros_pug.usd) is configured to match the Isaac Lab training plant in PhysX (`120 Hz`):

- **Physics Scene (`/PhysicsScene`):** `physxScene:timeStepsPerSecond = 120`
- **Ground Material (`/Lab/PhysicsMaterial`):** `staticFriction = 1.0`, `dynamicFriction = 1.0`, `restitution = 0.0` (bound to `/Lab/WarehouseRoot/Structure/floor`)
- **All 12 Leg Joints (`/Lab/ROSpug/Physics/{lf,lb,rf,rb}_{joint,thigh,calf}`):**
  - `drive:angular:physics:stiffness = 0.1571` *(USD units are `N·m/deg`; `0.1571 × 180/π = 9.0 N·m/rad`)*
  - `drive:angular:physics:damping = 0.0140` *(USD units are `N·m·s/deg`; `0.0140 × 180/π = 0.8 N·m·s/rad`)*
  - `drive:angular:physics:maxForce = 2.94` (`N·m`)
  - `physxJoint:armature = 0.01`
  - `physxJoint:jointFriction = 0.05`

---

## Quick Start

1. Open [warehouse_ros_pug.usd](file:///home/chaitanya/rospug_sim_deployment/warehouse_ros_pug.usd) in **Isaac Sim** and press **Play** (wait until `/imu`, `/joint_states`, and `/scan_rplidar` are publishing).
2. In a terminal, source ROS 2 Jazzy and launch the full stack:

```bash
source /opt/ros/jazzy/setup.bash
python3 /home/chaitanya/rospug_sim_deployment/deploy_rospug_sim.py --mode neural
```

### Common Launch Options

```bash
# Autonomous Stage 2B neural navigation without RViz2 (higher Isaac Sim FPS/RTF)
python3 deploy_rospug_sim.py --mode neural --no-rviz

# Test Stage 1 rear_swing low-level checkpoint instead of scratch_omni
python3 deploy_rospug_sim.py --mode neural --profile rear_swing

# Classical 5-zone reactive obstacle avoidance
python3 deploy_rospug_sim.py --mode classical

# Interactive keyboard teleoperation (with optional <0.22m collision reflex)
python3 deploy_rospug_sim.py --mode teleop
python3 deploy_rospug_sim.py --mode teleop --teleop-safety

# Allow lateral vy crabbing during neural navigation (off by default)
python3 deploy_rospug_sim.py --mode neural --allow-crab
```

### Keyboard Teleop Controls (`--mode teleop`)

| Key | Action | Key | Action |
| :--- | :--- | :--- | :--- |
| `W` / `S` | Increase / decrease `vx` | `1` | Forward trot preset |
| `A` / `D` | Crab left (`+vy`) / right (`-vy`) | `2` / `3` | Arc left / right |
| `Q` / `E` | Turn left (`+wz`) / right (`-wz`) | `4` / `5` | Pivot left / right |
| `Space` | Zero all velocities (`0, 0, 0`) | `6` / `7` / `8` | Crab left / right / fast arc left |

---

## Running Nodes Individually

```bash
source /opt/ros/jazzy/setup.bash

# 1. LiDAR filter + RViz2
python3 visualize_lidar_rays.py

# 2. Stage 1 Locomotion only (walk forward at 0.20 m/s without high-level nav)
python3 rospug_locomotion_node.py --profile scratch_omni --init-cmd 0.20 0.0 0.0

# 3. Stage 2B Navigation only
python3 rospug_navigation_node.py --mode neural
```

---

## ROS 2 Topics & Frames

| Topic | Type | Direction | Description |
| :--- | :--- | :--- | :--- |
| `/imu` | `sensor_msgs/Imu` | Isaac Sim → Nodes | Body IMU (`120 Hz` sim time; also drives CPG substep sync) |
| `/joint_states` | `sensor_msgs/JointState` | Isaac Sim → Locomotion | Measured 12-DOF joint positions, velocities, and efforts |
| `/joint_command` | `sensor_msgs/JointState` | Locomotion → Isaac Sim | 12-DOF joint position targets (`position` mode) |
| `/scan_rplidar` | `sensor_msgs/LaserScan` | Isaac Sim → Filter | Raw 360° RTX RPLIDAR S2E scan (`0.40 m` near-clip emits `-1.0`) |
| `/scan_200` | `sensor_msgs/LaserScan` | Filter → Nav / RViz2 | Angular-filtered `[-100°, +100°]` scan (`1777` beams) |
| `/scan_200/rays` | `visualization_msgs/Marker` | Vis → RViz2 | Downsampled green hit-ray visualization |
| `/scan_200/nav_hud` | `visualization_msgs/MarkerArray` | Nav → RViz2 | Desired velocity arrow + `d_front` / `d_left` / `d_right` / reflex status |
| `/cmd_vel` | `geometry_msgs/Twist` | Nav → Locomotion | High-level `[vx, vy, wz]` velocity setpoints |

All ROS 2 topics use `RELIABLE` + `VOLATILE` QoS; `sim_lidar` is the fixed frame for LiDAR/RViz2.

---

## Debug Telemetry Logs

Unless `--no-log` is passed, `deploy_rospug_sim.py` writes each run to `logs/session_<YYYYMMDD_HHMMSS>_<mode>/`:

- `session_meta.json`: Launch mode, profile, PMTG scales, and navigation thresholds.
- `locomotion_debug.jsonl`: 20 Hz records containing wall/sim timestamps, `cmd_vel`, IMU orientation/gravity/roll/pitch/gyro, CPG `sin`/`cos`, raw 16D policy actions, inference latency, and per-joint `target_pos`, `actual_pos`, `actual_vel`, `actual_eff`, `pos_err`, and observer state.
- `locomotion_summary.json`: Roll/pitch statistics and RMS joint tracking error across the session.
- `nav_debug.jsonl` & `nav_summary.json`: LiDAR sector clearances, blind-zone latched sectors, 4 Hz Stage 2B logits/gates, reflex triggers, and final `cmd_vel`.

---

## Notes & Troubleshooting

- **Inference Backend:** Uses `torch.jit.load` (`TorchScript`, ~`0.3 ms`/step on CPU) when `onnxruntime` is not installed (`--backend auto`).
- **RPLIDAR S2E Blind Zone (`< 0.40 m`):** Isaac Sim's `RPLIDAR_S2E` returns `-1.0` for hits closer than `0.40 m`. `rospug_navigation_node.py` latches empty sectors adjacent to near returns (`< 0.46 m`) or previously `< 0.58 m` to `0.36 m` so side walls do not falsely look like open `2.50 m` space.
- **Automatic Sim Reset Handling:** If you stop and restart Play in Isaac Sim (`imu_stamp_sec` rewinds), `rospug_locomotion_node.py` automatically resets its Hopf CPG oscillator, software actuator observer, and `previous_actions`.

