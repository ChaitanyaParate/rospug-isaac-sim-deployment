# ROSpug Isaac Sim Deployment

![Isaac Sim 6.0](https://img.shields.io/badge/Isaac%20Sim-6.0-76B900?style=flat-square&logo=nvidia)
![ROS 2 Jazzy](https://img.shields.io/badge/ROS%202-Jazzy-22314E?style=flat-square&logo=ros)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square)](LICENSE)

Closed-loop **ROS 2 Jazzy** deployment stack for the **ROSpug** quadruped in **NVIDIA Isaac Sim 6.0**, combining hierarchical Stage 1 CPG-RL locomotion, Stage 2B neural LiDAR obstacle avoidance, live-obstacle 2D A\* global replanning, and 2D SLAM / AMCL navigation.

> **Companion Repositories:** **Sim-to-Real** Jetson Nano hardware deployment, paper benchmarks, & Wi-Fi SLAM offload → [`ChaitanyaParate/rospug-cpg-rl`](https://github.com/ChaitanyaParate/rospug-cpg-rl) | Isaac Lab RL Training → [`ChaitanyaParate/rospug_isaac_lab`](https://github.com/ChaitanyaParate/rospug_isaac_lab)

## Demo

https://github.com/user-attachments/assets/60943295-e9f7-459d-870f-7815a6faa458

[▶ Watch 1080p Autonomous Locomotion & Navigation Demo (`2:27`, MP4)](media/rospug_sim_locomotion_navigation.mp4)

## Key Highlights

- **Hierarchical CPG-RL Locomotion:** 20 Hz Stage 1 PPO policy + 120 Hz Hopf trot oscillator and `SoftwareActuatorObserver`, with smooth neutral `0.0 rad` idle stand hold (`[LL:STAND]`) when commanded velocity is zero.
- **Neural LiDAR Navigation & Safety Reflex:** 4 Hz Stage 2B PPO navigation policy (`[-100°, +100°]` LiDAR sectors) + 10 Hz collision reflex and `< 0.40 m` RPLIDAR S2E blind-zone handling.
- **Live-Obstacle 2D A\* Global Replanning:** ~6 ms 2D A\* planner over `/map` with real-time `/scan_rplidar` dynamic obstacle stamping, free-ray clearing, blind-zone virtual obstacles, and automatic alternate-aisle rerouting.
- **Mapping & Saved-Map Localization:** Out-of-the-box `slam_toolbox` (`online_async`) mapping + `nav2_map_server` / `nav2_amcl` localization on bundled [warehouse_map.yaml](maps/warehouse_map.yaml).
- **Portable ROS 2, Docker & USD Packaging:** Standard `ament_python` (`rospug_sim`) workspace, ready-to-run Docker Compose stack ([Dockerfile](Dockerfile), [docker-compose.yml](docker-compose.yml)), and audited relative Isaac Sim USD scene ([scenes/warehouse_ros_pug.usd](scenes/warehouse_ros_pug.usd)).

## System Architecture

![ROSpug Isaac Sim Deployment Architecture](media/system_architecture.png)

| Layer | Modules | Rate | Role |
| :--- | :--- | :--- | :--- |
| **Mapping / Localization** | `slam_toolbox` / `map_server` + `nav2_amcl` | Event / Scan | Live SLAM or AMCL localization + `/map` |
| **Global Planner** | [rospug_sim/global_planner.py](rospug_sim/global_planner.py) | 5 Hz dyn / 1 Hz+ | 2D A\* on `/map` + live dynamic obstacle rerouting |
| **High-Level Nav** | [rospug_sim/navigation_node.py](rospug_sim/navigation_node.py) | 4 Hz PPO / 10 Hz safety | Obstacle avoidance, path tracking, goal turnaround |
| **Low-Level Locomotion** | [rospug_sim/locomotion_node.py](rospug_sim/locomotion_node.py) | 20 Hz PPO / 120 Hz CPG | Hopf CPG + PMTG joint targets + idle stand hold |

## Quick Start

### 1. Prerequisites & Build

```bash
sudo apt install ros-jazzy-laser-filters ros-jazzy-rviz2 ros-jazzy-slam-toolbox \
  ros-jazzy-nav2-map-server ros-jazzy-nav2-amcl ros-jazzy-nav2-lifecycle-manager \
  ros-jazzy-nav2-rviz-plugins python3-scipy
pip install -r requirements.txt

# Always use system Python (deactivate Isaac Sim / conda envs) before building or launching
deactivate 2>/dev/null || true
source /opt/ros/jazzy/setup.bash

# Optional: build & verify native TensorRT .engine files (uses TensorRT 10.x + cuda-python on host GPU)
/usr/bin/python3 scripts/build_trt_engines.py
/usr/bin/python3 scripts/benchmark_trt.py

colcon build --packages-select rospug_sim
source install/setup.bash
```

### 2. Saved-Map Navigation & Dynamic Rerouting

1. Open [scenes/warehouse_ros_pug.usd](scenes/warehouse_ros_pug.usd) in **Isaac Sim 6.0** and press **Play**.
2. Launch localization (`map_server` + `AMCL`) and navigation (idles in `[LL:STAND]` until clicked):
   ```bash
   ros2 launch rospug_sim rospug_sim.launch.py enable_localization:=true wait_for_goal:=true
   ```
3. In **RViz2**:
   - If the robot starts away from `(0, 0, 0)`, use **`2D Pose Estimate`** to align the green AMCL particles.
   - Click **`2D Goal Pose`** (single goal) or **`Publish Point`** (multi-waypoint queue) to navigate along the cyan A\* route. Unmapped obstacles appear as orange cubes and trigger immediate alternate-aisle rerouting; sealed goals stop safely (`GOAL UNREACHABLE`).
   - Clear active goals anytime: `ros2 service call /rospug/clear_goal std_srvs/srv/Trigger "{}"`
   - To load a custom map: pass `map:=/path/to/custom_map.yaml`.

### 3. Live 2D SLAM Mapping

```bash
# Start interactive SLAM mapping (or add waypoints_file:=.../warehouse_patrol.yaml patrol_loop:=true)
ros2 launch rospug_sim rospug_sim.launch.py enable_slam:=true

# After closing the loop in RViz2, save the map and reinstall into share/rospug_sim/maps/
mkdir -p maps
ros2 run nav2_map_server map_saver_cli -f maps/warehouse_map
colcon build --packages-select rospug_sim && source install/setup.bash
```

### Other Modes

```bash
# Free-roaming Stage 2B exploration (no map required)
ros2 launch rospug_sim rospug_sim.launch.py

# Classical reactive fallback | Interactive keyboard teleop
ros2 launch rospug_sim rospug_sim.launch.py mode:=classical rviz:=false
ros2 launch rospug_sim rospug_sim.launch.py enable_nav:=false
ros2 run rospug_sim navigation_node --ros-args -p mode:=teleop

# Standalone launcher (runs locomotion + Stage 2B nav without colcon launch)
python3 deploy_rospug_sim.py --mode neural
```

### Docker Quick Start (No Local ROS 2 Jazzy Required)

Run the entire ROS 2 Jazzy stack in Docker alongside Isaac Sim 6.0 on the host:

1. Open [scenes/warehouse_ros_pug.usd](scenes/warehouse_ros_pug.usd) in **Isaac Sim 6.0** on the host and press **Play** (matching `ROS_DOMAIN_ID`, default `0`).
2. Allow local X11 access for RViz2 (once per X11 session), build once, and start a service:

```bash
xhost +local:docker
docker compose build

# Saved-map AMCL localization + 2D A* navigation (idles in [LL:STAND] until clicked)
docker compose up nav

# Free-roaming Stage 2B exploration (no map required)
docker compose up explore

# Live 2D SLAM mapping -> save resulting map to ./maps/warehouse_map.{yaml,pgm}
docker compose up slam
docker compose --profile tools run --rm map-saver

# Interactive keyboard teleop
docker compose --profile teleop run --rm teleop
```

**Environment overrides & networking:**
- Override launch behavior via env vars, e.g. `RVIZ=false MAP_FILE=my_map.yaml WAIT_FOR_GOAL=false ENABLE_LOG=true docker compose up nav` (also supports `ROS_DOMAIN_ID` and `RMW_IMPLEMENTATION`).
- `./maps` and `./logs` are bind-mounted to `/ws/maps` and `/ws/logs` for persistent saved maps and session logs (`ENABLE_LOG=true`).
- Uses `network_mode: host` with `FASTDDS_BUILTIN_TRANSPORTS=UDPv4` (and omits `ipc: host`) so host Isaac Sim (`UID 1000`) and the container (`root`) communicate cleanly without cross-UID `/dev/shm` FastDDS shared-memory failures.

## Repository Structure & Documentation

```text
rospug_sim_deployment/
├── README.md                                  # Project overview, architecture, and quick-start workflows
├── LICENSE                                    # Apache-2.0 license
├── Dockerfile                                 # ROS 2 Jazzy + Nav2 + SLAM + CPU PyTorch / ONNX Runtime image
├── docker-compose.yml                         # Services: nav, slam, explore, teleop, map-saver (host UDPv4 DDS + X11)
├── .dockerignore                              # Excludes host build artifacts, scenes, & media from build context
├── package.xml                                # ROS 2 ament_python package manifest (rospug_sim)
├── setup.py                                   # Entry points & share/rospug_sim data_files installation
├── setup.cfg                                  # Console script installation paths
├── requirements.txt                           # Python runtime dependencies (numpy, torch, PyYAML)
├── deploy_rospug_sim.py                       # Standalone unified launcher (no colcon launch required)
│
├── docker/
│   └── ros_entrypoint.sh                      # Sources ROS 2 Jazzy + /ws/install/setup.bash on container start
│
├── rospug_sim/                                # ROS 2 Jazzy Python deployment package
│   ├── README.md                              # Node specs, ROS 2 topics/QoS, teleop, & telemetry logs
│   ├── __init__.py                            # Package exports
│   ├── cpg_core.py                            # Hopf trot CPG, actuator observer, PMTG decoder, policy loader
│   ├── locomotion_node.py                     # Stage 1 CPG-RL node (20 Hz policy / 120 Hz CPG / [LL:STAND])
│   ├── global_planner.py                      # Live-obstacle 2D A* planner & dynamic LiDAR clearing
│   ├── navigation_node.py                     # Stage 2B PPO nav (4 Hz / 10 Hz), A* goal tracking, classical/teleop
│   └── visualize_lidar_rays.py                # 200° LaserScan filter viewer & /scan_200/rays publisher
│
├── launch/                                    # ROS 2 Jazzy launch orchestrators
│   ├── rospug_sim.launch.py                   # Main stack (locomotion + nav + SLAM / AMCL + RViz2 + TF auto)
│   ├── slam.launch.py                         # Standalone slam_toolbox online_async mapping + RViz2
│   └── localization.launch.py                 # Standalone saved-map localization (map_server + AMCL) + RViz2
│
├── config/                                    # ROS 2 parameter files, patrol routes, & RViz2 presets
│   ├── README.md                              # Parameter guide, launch arguments, & planner tuning
│   ├── rospug_params.yaml                     # Unified locomotion, navigation, planner, & LiDAR params
│   ├── slam_toolbox_online_async.yaml         # 2D SLAM config (HuberLoss, 0.42 m min laser range)
│   ├── amcl_params.yaml                       # Saved-map localization config (OmniMotionModel, /scan_rplidar)
│   ├── scan_200.yaml                          # laser_filters [-100°, +100°] scan filter config
│   ├── warehouse_patrol.yaml                  # Closed-loop warehouse waypoint patrol route (map frame)
│   ├── localization_2d.rviz                   # RViz2 preset for saved-map AMCL + A* path + dynamic obstacles
│   ├── slam_2d.rviz                           # RViz2 preset for live SLAM mapping & loop closure
│   └── scan_200.rviz                          # Lightweight RViz2 preset for free-roam / LiDAR testing
│
├── maps/                                      # Saved 2D occupancy grid maps installed with package
│   ├── warehouse_map.yaml                     # Occupancy grid metadata (0.05 m/cell, warehouse origin)
│   └── warehouse_map.pgm                      # Full closed-loop warehouse map image (229 x 104)
│
├── scenes/                                    # NVIDIA Isaac Sim 6.0 USD environment & robot model
│   ├── README.md                              # PhysX 120 Hz plant gains, OmniGraphs, & USD audit guide
│   ├── warehouse_ros_pug.usd                  # Warehouse scene with ROS_Clock, ROS_Odom, & ROS_Control bridges
│   └── assets/
│       └── pug_v5_ros.usd                     # Portable relative ROSpug USD asset (./assets/pug_v5_ros.usd)
│
├── policies/                                  # Exported RL & actuator checkpoints from Isaac Lab
│   ├── README.md                              # Checkpoint specs, observation/action dims, & backends
│   ├── actuator_net.pt                        # Learned 120 Hz servo dynamics MLP (±2.94 N·m)
│   ├── stage1_scratch_omni/                   # Default Stage 1 policy (policy.pt, policy.onnx, env.yaml)
│   ├── stage1_rear_swing/                     # Alternate high rear-swing policy (policy.pt, policy.onnx, env.yaml)
│   └── stage2b_nav/                           # Stage 2B LiDAR nav policy (highlevel_nav_policy.*, env.yaml)
│
├── scripts/
│   ├── build_trt_engines.py                 # Compiles ONNX policies (+ .onnx.data) into local TensorRT .engine files
│   ├── benchmark_trt.py                     # Verifies TensorRT vs TorchScript/ONNX numerical parity & latency
│   └── usd_asset_audit.py                   # Verifies portable USD links & caches S3 assets offline
│
├── media/
│   ├── system_architecture.png                # 4-tier hierarchical deployment architecture diagram
│   └── rospug_sim_locomotion_navigation.mp4   # Full 1080p locomotion, SLAM & A* navigation demo (2:27)
│
└── resource/
    └── rospug_sim                             # ament resource index marker
```

### Detailed Module Documentation

| Document | Audience | Contents |
| :--- | :--- | :--- |
| [**ROS 2 Nodes & Topics (`rospug_sim/README.md`)**](rospug_sim/README.md) | Developers & Reviewers | Node breakdown, live 2D A\* planner details, full ROS 2 Topics/QoS table, teleop keys, & debug logs |
| [**Configs & Launch Guide (`config/README.md`)**](config/README.md) | Users & Developers | YAML/RViz presets, all `rospug_sim.launch.py` arguments, and A\* / idle-stand tuning parameters |
| [**Isaac Sim Scene (`scenes/README.md`)**](scenes/README.md) | Simulation & Robotics | 120 Hz PhysX joint drive parameters, required OmniGraph bridges, & `usd_asset_audit.py` workflow |
| [**Trained Policies (`policies/README.md`)**](policies/README.md) | Paper Reviewers & ML | Checkpoints table (`60D->16D`, `48D->3D`), `position` vs `actuator_net`, & TensorRT/ONNX/TorchScript backends |

## Companion Repositories

| Repository | Platform | Role in ROSpug Stack |
| :--- | :--- | :--- |
| [**`ChaitanyaParate/rospug_isaac_lab`**](https://github.com/ChaitanyaParate/rospug_isaac_lab) | Isaac Lab (PhysX 5, GPU) | Massively-parallel Stage 1 CPG-RL & Stage 2B LiDAR RL training, `ActuatorNetMLP`, & ONNX export |
| [**`ChaitanyaParate/rospug-isaac-sim-deployment`**](https://github.com/ChaitanyaParate/rospug-isaac-sim-deployment) *(this repo)* | Isaac Sim 6.0 + ROS 2 Jazzy | Closed-loop simulation deployment, `slam_toolbox` mapping, `AMCL`, & live dynamic 2D A\* navigation |
| [**`ChaitanyaParate/rospug-cpg-rl`**](https://github.com/ChaitanyaParate/rospug-cpg-rl) | Jetson Nano + ROS Melodic / Jazzy | Physical robot deployment, empirical actuator/observer latency benchmarks, paper datasets, & `laptop_nav/` Wi-Fi SLAM offload |

Hardware platform built upon **[Hiwonder/ROSpug](https://github.com/Hiwonder/ROSpug)**.

## License

Licensed under the [Apache License 2.0](LICENSE).
