# ROSpug Isaac Sim Deployment

![Isaac Sim 6.0](https://img.shields.io/badge/Isaac%20Sim-6.0-76B900?style=flat-square&logo=nvidia)
![ROS 2 Jazzy](https://img.shields.io/badge/ROS%202-Jazzy-22314E?style=flat-square&logo=ros)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python)

Closed-loop deployment of the trained **ROSpug** hierarchical CPG-RL locomotion and LiDAR navigation policies inside **NVIDIA Isaac Sim 6.0** ([scenes/warehouse_ros_pug.usd](scenes/warehouse_ros_pug.usd)) over **ROS 2 Jazzy**.

## Demo

<video src="media/rospug_sim_locomotion.mp4" controls muted playsinline width="100%"></video>

[▶ Watch full 720p autonomous locomotion & navigation video (`1:55`, MP4)](media/rospug_sim_locomotion.mp4)

*Real-time closed-loop Stage 1 CPG-RL locomotion (`20 Hz` policy / `120 Hz` CPG substeps) + Stage 2B LiDAR obstacle avoidance (`4 Hz` policy / `10 Hz` safety) in NVIDIA Isaac Sim 6.0.*

---

## Architecture

```text
Isaac Sim (120 Hz PhysX, scenes/warehouse_ros_pug.usd)
  ├── /scan_rplidar ──► rospug_sim.visualize_lidar_rays ──► /scan_200, /scan_200/rays
  │                                                               │
  ├── /imu ─────────────┬─────────────────────────────────────────▼
  │                     │                       rospug_sim.navigation_node
  │                     │                       (4 Hz Stage 2B PPO / 10 Hz safety)
  │                     │                                │ /cmd_vel [vx, vy, wz]
  │                     ▼                                ▼
  └── /joint_states ──► rospug_sim.locomotion_node ◄─────┘
                        (20 Hz Stage 1 PPO, 120 Hz CPG substeps)
                                 │ /joint_command (12D position targets)
                                 ▼
                        Isaac Sim ROS_Control (120 Hz)
```

- **Stage 2B High-Level Navigation** ([rospug_sim/navigation_node.py](rospug_sim/navigation_node.py)): Evaluates the 48D PPO navigation policy (`highlevel_nav_policy.pt`) at **4 Hz** on 36-sector `2.5 m` LiDAR clearances (`[-100°, +100°]`), IMU roll/pitch/yaw rate, and previous commands, with **10 Hz** safety reflex checks, `0.40 m` RPLIDAR blind-zone latching, and RViz2 HUD markers (`/scan_200/nav_hud`). Also supports `classical` and `teleop` modes.
- **Stage 1 Low-Level Locomotion** ([rospug_sim/locomotion_node.py](rospug_sim/locomotion_node.py), [rospug_sim/cpg_core.py](rospug_sim/cpg_core.py)): Evaluates the 60D Stage 1 CPG-RL policy (`scratch_omni` by default, or `rear_swing`) every **6 simulation substeps (20 Hz sim time)**, steps the Hopf trot oscillator + `SoftwareActuatorObserver` on every **120 Hz** `/imu` substep (matching Isaac Lab `DirectRLEnv.step()` decimation parity and GPO `tanh`), and publishes 12D joint position targets on `/joint_command`.
- **200° LiDAR Visualization** ([rospug_sim/visualize_lidar_rays.py](rospug_sim/visualize_lidar_rays.py)): Runs `laser_filters` (`/scan_rplidar -> /scan_200`) using [config/scan_200.yaml](config/scan_200.yaml), publishes green hit-ray `LINE_LIST` markers (`/scan_200/rays`), fallback static TF (`world -> base_link -> sim_lidar` if needed), and launches RViz2 with [config/scan_200.rviz](config/scan_200.rviz).

---

## Repository Structure

```text
rospug_sim_deployment/
├── README.md
├── LICENSE
├── .gitignore
├── package.xml                       # ROS 2 ament_python package manifest (rospug_sim)
├── setup.py                          # ROS 2 entry points & data_files installation
├── setup.cfg
├── requirements.txt
├── deploy_rospug_sim.py              # Standalone unified launcher & session telemetry coordinator
├── resource/
│   └── rospug_sim
├── launch/
│   ├── rospug_sim.launch.py          # Standard ROS 2 launch file with YAML parameter overrides
│   ├── slam.launch.py                # Standalone slam_toolbox online_async mapping + RViz2
│   └── localization.launch.py        # Standalone saved-map localization (map_server + AMCL) + RViz2
├── rospug_sim/                       # ROS 2 Python deployment package
│   ├── __init__.py
│   ├── cpg_core.py                   # Hopf CPG, observer, PMTG decoder, math, policy loader
│   ├── locomotion_node.py            # Stage 1 CPG-RL node (20 Hz policy / 120 Hz substeps)
│   ├── navigation_node.py            # Stage 2B neural avoidance, classical fallback, & teleop
│   └── visualize_lidar_rays.py       # 200° LaserScan filter, hit-ray markers, & RViz2 launcher
├── config/                           # ROS 2 parameters, LiDAR filter, SLAM, AMCL, & RViz2 configs
│   ├── rospug_params.yaml
│   ├── scan_200.yaml
│   ├── scan_200.rviz
│   ├── slam_toolbox_online_async.yaml
│   ├── slam_2d.rviz
│   ├── amcl_params.yaml
│   └── localization_2d.rviz
├── maps/                             # Saved 2D occupancy grid maps (.yaml + .pgm)
│   ├── warehouse_map.yaml
│   └── warehouse_map.pgm
├── scenes/                           # Isaac Sim USD environment & local assets
│   ├── warehouse_ros_pug.usd
│   └── assets/
│       └── pug_v5_ros.usd            # Portable relative robot USD reference (./assets/pug_v5_ros.usd)
├── scripts/
│   └── usd_asset_audit.py            # USD portability auditor & optional offline S3 localizer
├── policies/                         # Trained TorchScript / ONNX checkpoints & env.yaml
│   ├── actuator_net.pt
│   ├── stage1_scratch_omni/
│   ├── stage1_rear_swing/
│   └── stage2b_nav/
├── media/                            # Recorded locomotion & navigation demo media
│   └── rospug_sim_locomotion.mp4
└── logs/                             # Runtime telemetry sessions (gitignored)
```

| Path | Description |
| :--- | :--- |
| [package.xml](package.xml), [setup.py](setup.py), [launch/rospug_sim.launch.py](launch/rospug_sim.launch.py) | Standard ROS 2 `ament_python` (`rospug_sim`) workspace package and main launch orchestration |
| [launch/slam.launch.py](launch/slam.launch.py) | Standalone `slam_toolbox` (`online_async`) + `base_link -> sim_lidar` TF + 2D SLAM RViz2 launch |
| [launch/localization.launch.py](launch/localization.launch.py) | Standalone saved-map localization (`map_server` + `AMCL` + `lifecycle_manager`) + RViz2 launch |
| [deploy_rospug_sim.py](deploy_rospug_sim.py) | Standalone unified launcher starting LiDAR visualization, locomotion, navigation, and session logging |
| [rospug_sim/locomotion_node.py](rospug_sim/locomotion_node.py) | Stage 1 CPG-RL locomotion ROS 2 node (`20 Hz` policy / `120 Hz` CPG substeps) |
| [rospug_sim/navigation_node.py](rospug_sim/navigation_node.py) | Stage 2B neural avoidance (`4 Hz`/`10 Hz`), classical reactive fallback, and keyboard teleop |
| [rospug_sim/cpg_core.py](rospug_sim/cpg_core.py) | Shared `HopfCPGTrot`, `SoftwareActuatorObserver`, PMTG decoder, quaternion/IMU math, and policy loader |
| [rospug_sim/visualize_lidar_rays.py](rospug_sim/visualize_lidar_rays.py) | 200° `LaserScan` filter, `/scan_200/rays` marker publisher, and RViz2 launcher |
| [config/](config) | ROS 2 params ([rospug_params.yaml](config/rospug_params.yaml)), `laser_filters` ([scan_200.yaml](config/scan_200.yaml)), SLAM ([slam_toolbox_online_async.yaml](config/slam_toolbox_online_async.yaml)), AMCL ([amcl_params.yaml](config/amcl_params.yaml)), & RViz2 configs ([scan_200.rviz](config/scan_200.rviz), [slam_2d.rviz](config/slam_2d.rviz), [localization_2d.rviz](config/localization_2d.rviz)) |
| [maps/](maps) | Saved 2D warehouse occupancy grid ([warehouse_map.yaml](maps/warehouse_map.yaml), [warehouse_map.pgm](maps/warehouse_map.pgm)) |
| [scenes/warehouse_ros_pug.usd](scenes/warehouse_ros_pug.usd) | Isaac Sim 6.0 warehouse scene referencing [scenes/assets/pug_v5_ros.usd](scenes/assets/pug_v5_ros.usd) via `./assets/pug_v5_ros.usd` |
| [scripts/usd_asset_audit.py](scripts/usd_asset_audit.py) | Verifies zero broken/personal USD references and optionally localizes cloud S3 assets offline |
| [policies/](policies) | Local checkpoints: `stage1_scratch_omni/`, `stage1_rear_swing/`, `stage2b_nav/`, and `actuator_net.pt` |
| [media/](media) | Full real-time 720p simulation recording (`rospug_sim_locomotion.mp4`, `1:55`) |

### Bundled Policies

- [policies/stage1_scratch_omni/](policies/stage1_scratch_omni) (`policy.pt`, `policy.onnx`, `env.yaml`): Stage 1 `scratch_omni` checkpoint — default low-level controller (matches the frozen Stage 1 policy used to train Stage 2B navigation).
- [policies/stage1_rear_swing/](policies/stage1_rear_swing) (`policy.pt`, `policy.onnx`, `env.yaml`): Stage 1 `rear_swing` checkpoint with higher rear calf swing envelope (`pmtg_calf_amp_max_rear = 0.75`).
- [policies/stage2b_nav/](policies/stage2b_nav) (`highlevel_nav_policy.pt`, `highlevel_nav_policy.onnx`, `env.yaml`): Stage 2B neural obstacle avoidance policy (`48D -> 3D`).
- [policies/actuator_net.pt](policies/actuator_net.pt): Trained ActuatorNet MLP (`--actuation-mode actuator_net` requires `stiffness=0, damping=0` in USD; default deployment uses `position` mode with USD PD gains below).

---

## Prerequisites & Installation

- **NVIDIA Isaac Sim 6.0** with ROS 2 Jazzy bridge enabled
- **ROS 2 Jazzy** with `laser_filters`, `rviz2`, `slam_toolbox`, and Nav2 localization (`map_server`, `amcl`, `lifecycle_manager`, RViz plugins):
  ```bash
  sudo apt install ros-jazzy-laser-filters ros-jazzy-rviz2 ros-jazzy-slam-toolbox ros-jazzy-nav2-map-server ros-jazzy-nav2-amcl ros-jazzy-nav2-lifecycle-manager ros-jazzy-nav2-rviz-plugins
  ```
- **Python 3.12+** dependencies (see [requirements.txt](requirements.txt)):
  ```bash
  pip install -r requirements.txt
  ```

---

## Isaac Sim USD Physics Setup

[scenes/warehouse_ros_pug.usd](scenes/warehouse_ros_pug.usd) is configured to match the Isaac Lab training plant in PhysX (`120 Hz`):

- **Physics Scene (`/PhysicsScene`):** `physxScene:timeStepsPerSecond = 120`
- **Ground Material (`/Lab/PhysicsMaterial`):** `staticFriction = 1.0`, `dynamicFriction = 1.0`, `restitution = 0.0` (bound to `/Lab/WarehouseRoot/Structure/floor`)
- **All 12 Leg Joints (`/Lab/ROSpug/Physics/{lf,lb,rf,rb}_{joint,thigh,calf}`):**
  - `drive:angular:physics:stiffness = 0.1571` *(USD units are `N·m/deg`; `0.1571 × 180/π = 9.0 N·m/rad`)*
  - `drive:angular:physics:damping = 0.0140` *(USD units are `N·m·s/deg`; `0.0140 × 180/π = 0.8 N·m·s/rad`)*
  - `drive:angular:physics:maxForce = 2.94` (`N·m`)
  - `physxJoint:armature = 0.01`
  - `physxJoint:jointFriction = 0.05`

---

## USD Asset Portability & Audit

[scenes/warehouse_ros_pug.usd](scenes/warehouse_ros_pug.usd) references the robot asset via a portable relative path (`./assets/pug_v5_ros.usd` -> [scenes/assets/pug_v5_ros.usd](scenes/assets/pug_v5_ros.usd)), while warehouse textures, MDL shaders, and the Slamtec `RPLIDAR_S2E` model stream from NVIDIA's public Isaac Sim 6.0 cloud bucket (`~528 MB`).

To audit USD references (and verify zero local or missing paths) using Isaac Sim's OpenUSD Python:

```bash
~/isaacsim/env_isaaclab/bin/python scripts/usd_asset_audit.py --audit --check-urls
```

For air-gapped or offline machines, download all cloud S3 dependencies under `scenes/assets/nvidia_6_0/` (gitignored) and rewrite links to local relative paths:

```bash
~/isaacsim/env_isaaclab/bin/python scripts/usd_asset_audit.py --localize-cloud --audit
```

---

## Quick Start

1. Open [scenes/warehouse_ros_pug.usd](scenes/warehouse_ros_pug.usd) in **Isaac Sim** and press **Play** (wait until `/imu`, `/joint_states`, and `/scan_rplidar` are publishing).

### Option A: Standard ROS 2 Package (`colcon build` + `ros2 launch`)

```bash
source /opt/ros/jazzy/setup.bash
colcon build --packages-select rospug_sim
source install/setup.bash

# Launch full stack using config/rospug_params.yaml defaults
ros2 launch rospug_sim rospug_sim.launch.py

# Override with custom YAML parameter file or launch arguments
ros2 launch rospug_sim rospug_sim.launch.py params_file:=/path/to/custom_params.yaml
ros2 launch rospug_sim rospug_sim.launch.py mode:=classical rviz:=false
ros2 launch rospug_sim rospug_sim.launch.py profile:=rear_swing allow_crab:=true

# Interactive teleop (run locomotion + LiDAR via launch, then teleop in a foreground TTY)
ros2 launch rospug_sim rospug_sim.launch.py enable_nav:=false
ros2 run rospug_sim navigation_node --ros-args -p mode:=teleop
```

### 2D SLAM Mapping (`slam_toolbox`)

Once Isaac Sim publishes `/clock`, `/scan_rplidar`, and `odom -> base_link` on `/tf`:

```bash
# Test standalone slam_toolbox + base_link -> sim_lidar TF + 2D SLAM RViz2
ros2 launch rospug_sim slam.launch.py

# Or run full autonomous locomotion + navigation + live SLAM mapping
ros2 launch rospug_sim rospug_sim.launch.py enable_slam:=true

# Save the generated 2D occupancy map (.pgm + .yaml)
mkdir -p maps
ros2 run nav2_map_server map_saver_cli -f maps/warehouse_map
```

### Goal Navigation (`2D Goal Pose`) & Waypoint Patrol

In **RViz2** (while `rospug_sim` + SLAM is running):
- **`2D Goal Pose` (`/goal_pose`):** Click any location on the map to drive there autonomously (Stage 2B + safety reflexes still avoid obstacles along the way) and stop cleanly within `0.35 m`.
- **`Publish Point` (`/clicked_point`):** Click multiple waypoints in sequence to build a custom path or return-to-start loop on the fly.
- **Clear goal & resume free exploration:** `ros2 service call /rospug/clear_goal std_srvs/srv/Trigger "{}"`

To run an autonomous closed-loop patrol from [config/warehouse_patrol.yaml](config/warehouse_patrol.yaml) (or wait idle at launch until you click a goal):

```bash
# Closed-loop warehouse patrol (guarantees closing both aisles & outer SLAM loop)
ros2 launch rospug_sim rospug_sim.launch.py enable_slam:=true publish_lidar_tf:=false \
  waypoints_file:=$(ros2 pkg prefix rospug_sim)/share/rospug_sim/config/warehouse_patrol.yaml \
  patrol_loop:=true

# Stand idle until you click a 2D Goal Pose in RViz2
ros2 launch rospug_sim rospug_sim.launch.py enable_slam:=true publish_lidar_tf:=false wait_for_goal:=true
```

### Saved-Map Localization & Navigation (`map_server` + `AMCL`)

Load the bundled [maps/warehouse_map.yaml](maps/warehouse_map.yaml) map (or any custom saved map) with `nav2_map_server` and `nav2_amcl` instead of mapping from scratch:

```bash
# 1. Standalone saved-map localization test (loads maps/warehouse_map.yaml + RViz2)
ros2 launch rospug_sim localization.launch.py

# 2. Full autonomous navigation on the saved warehouse map (idle until RViz2 2D Goal Pose click)
ros2 launch rospug_sim rospug_sim.launch.py enable_localization:=true wait_for_goal:=true

# 3. Free exploration on the saved map + on-the-fly 2D Goal Pose / Publish Point clicks
ros2 launch rospug_sim rospug_sim.launch.py enable_localization:=true

# 4. Load any other saved .yaml map
ros2 launch rospug_sim rospug_sim.launch.py enable_localization:=true map:=/path/to/custom_map.yaml
```

If ROSpug starts away from `(0, 0, 0)` on the loaded map, use **`2D Pose Estimate`** (`/initialpose`) in RViz2 to align the AMCL particle cloud before sending a **`2D Goal Pose`**.

### Option B: Standalone Launcher (`deploy_rospug_sim.py`)

```bash
source /opt/ros/jazzy/setup.bash
python3 deploy_rospug_sim.py --mode neural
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
python3 -m rospug_sim.visualize_lidar_rays

# 2. Stage 1 Locomotion only (walk forward at 0.20 m/s without high-level nav)
python3 -m rospug_sim.locomotion_node --profile scratch_omni --init-cmd 0.20 0.0 0.0

# 3. Stage 2B Navigation only
python3 -m rospug_sim.navigation_node --mode neural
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

JSONL/JSON debug logging is **disabled by default**. To enable telemetry recording under `logs/session_<YYYYMMDD_HHMMSS>_<mode>/`, pass `enable_log:=true` (`ros2 launch`) or `--log` (`deploy_rospug_sim.py`):

- `session_meta.json`: Launch mode, profile, PMTG scales, and navigation thresholds.
- `locomotion_debug.jsonl`: 20 Hz records containing wall/sim timestamps, `cmd_vel`, IMU orientation/gravity/roll/pitch/gyro, CPG `sin`/`cos`, raw 16D policy actions, inference latency, and per-joint `target_pos`, `actual_pos`, `actual_vel`, `actual_eff`, `pos_err`, and observer state.
- `locomotion_summary.json`: Roll/pitch statistics and RMS joint tracking error across the session.
- `nav_debug.jsonl` & `nav_summary.json`: LiDAR sector clearances, blind-zone latched sectors, 4 Hz Stage 2B logits/gates, reflex triggers, and final `cmd_vel`.

---

## Notes & Troubleshooting

- **Inference Backend:** Uses `torch.jit.load` (`TorchScript`, ~`0.3 ms`/step on CPU) when `onnxruntime` is not installed (`--backend auto`).
- **RPLIDAR S2E Blind Zone (`< 0.40 m`):** Isaac Sim's `RPLIDAR_S2E` returns `-1.0` for hits closer than `0.40 m`. [rospug_sim/navigation_node.py](rospug_sim/navigation_node.py) latches empty sectors adjacent to near returns (`< 0.46 m`) or previously `< 0.58 m` to `0.36 m` so side walls do not falsely look like open `2.50 m` space.
- **Automatic Sim Reset Handling:** If you stop and restart Play in Isaac Sim (`imu_stamp_sec` rewinds), [rospug_sim/locomotion_node.py](rospug_sim/locomotion_node.py) automatically resets its Hopf CPG oscillator, software actuator observer, and `previous_actions`.
