# `rospug_sim` ROS 2 Package

[← Back to Main README](../README.md)

Python ROS 2 Jazzy deployment nodes implementing hierarchical Stage 1 CPG-RL locomotion, Stage 2B LiDAR obstacle avoidance, live-obstacle 2D A\* global replanning, and RViz2 diagnostics.

## Modules

- **[cpg_core.py](cpg_core.py):** Shared `HopfCPGTrot` oscillator (`1.25 s` trot period), `SoftwareActuatorObserver` (1st-order LPF / 2nd-order Tustin), PMTG decoder with `tanh` clamping, hardware-calibrated calf bounds, quaternion/IMU math, and TorchScript/ONNX policy loader.
- **[locomotion_node.py](locomotion_node.py):** Runs the 60D Stage 1 PPO policy every 6 physics substeps (`20 Hz` policy / `120 Hz` CPG substeps) and outputs 12D joint commands on `/joint_command`.
  - **Neutral Idle Stand Hold (`stand_when_idle: true`):** Smoothly blends toward `0.0 rad` (`tau = 0.10 s`) when `cmd_vel` is zero (`[LL:STAND]`) instead of trotting in place; resets CPG and action history cleanly for immediate resume. Disable with `--no-stand-when-idle`.
  - **Sim Reset Handling:** Automatically detects `/imu` timestamp rewinds when stopping/restarting Play in Isaac Sim and resets oscillator, observer, and action buffers.
- **[global_planner.py](global_planner.py):** `GridAStarPlanner` combining static `/map` occupancy with a dynamic LiDAR obstacle layer (`scipy.ndimage.distance_transform_edt` + pure-NumPy BFS fallback).
  - Hard lethal inflation (`robot_radius_m: 0.24 m`), soft aisle-centering clearance cost (`cost_radius_m: 0.60 m`), start-inflation escape, and goal snapping.
  - Stamps unmapped `/scan_rplidar` obstacles with `20.0 s` TTL, clears free rays when obstacles move, stamps virtual obstacles for objects inside the `< 0.40 m` RPLIDAR S2E blind zone, and computes pure-pursuit lookahead (`0.75 m`).
- **[navigation_node.py](navigation_node.py):** Evaluates the 48D Stage 2B PPO policy at `4 Hz` with `10 Hz` safety reflexes, RPLIDAR S2E blind-zone sector latching (`< 0.40 m` `-1.0` returns latched to `0.36 m`), clean turnaround (`vx = 0`) when a replanned alternate route lies behind the robot, `/rospug/planned_path` + RViz2 marker publishing, `classical` reactive fallback, and interactive keyboard `teleop`.
- **[visualize_lidar_rays.py](visualize_lidar_rays.py):** Filters `/scan_rplidar` to `[-100°, +100°]` (`/scan_200`) using `laser_filters`, publishes green hit-ray markers (`/scan_200/rays`), and supports standalone visualization without the full navigation stack.

## ROS 2 Topics, Services & Frames

| Topic / Service | Type | Direction | Description |
| :--- | :--- | :--- | :--- |
| `/clock` | `rosgraph_msgs/Clock` | Isaac Sim → Nodes | Simulation time synchronized across SLAM, AMCL, and RViz2 |
| `/odom` | `nav_msgs/Odometry` | Isaac Sim → Nav / RViz2 | Simulated base odometry (`odom` frame) |
| `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | Isaac Sim / SLAM / AMCL ↔ All | Transform tree (`map -> odom -> base_link -> sim_lidar`) |
| `/imu` | `sensor_msgs/Imu` | Isaac Sim → Nodes | Body IMU (`120 Hz` sim time; drives CPG substep sync) |
| `/joint_states` | `sensor_msgs/JointState` | Isaac Sim → Locomotion | Measured 12-DOF joint positions, velocities, and efforts |
| `/joint_command` | `sensor_msgs/JointState` | Locomotion → Isaac Sim | 12-DOF joint position targets (or torques in `actuator_net` mode) |
| `/scan_rplidar` | `sensor_msgs/LaserScan` | Isaac Sim → Filter / Planner | Raw 360° RTX RPLIDAR S2E scan (`< 0.40 m` emits `-1.0`) |
| `/scan_200` | `sensor_msgs/LaserScan` | Filter → Nav / RViz2 | Angular-filtered `[-100°, +100°]` scan (`1777` beams) |
| `/scan_200/rays` | `visualization_msgs/Marker` | Vis → RViz2 | Downsampled green hit-ray visualization |
| `/scan_200/nav_hud` | `visualization_msgs/MarkerArray` | Nav → RViz2 | Velocity arrow, front/left/right clearances, reflex & goal HUD |
| `/scan_200/goal_markers` | `visualization_msgs/MarkerArray` | Nav → RViz2 | Goal cylinder, waypoints, cyan A\* route, orange dynamic obstacles |
| `/map` | `nav_msgs/OccupancyGrid` | `slam_toolbox` / `map_server` → Nav / AMCL | 2D occupancy grid (`RELIABLE` + `TRANSIENT_LOCAL`) |
| `/particle_cloud` | `nav2_msgs/ParticleCloud` | AMCL → RViz2 | Localization particle filter cloud (`BEST_EFFORT`) |
| `/initialpose` | `geometry_msgs/PoseWithCovarianceStamped` | RViz2 → AMCL | Manual initial pose relocalization (`2D Pose Estimate`) |
| `/goal_pose` | `geometry_msgs/PoseStamped` | RViz2 → Nav | Single autonomous navigation target (`2D Goal Pose`) |
| `/clicked_point` | `geometry_msgs/PointStamped` | RViz2 → Nav | Append sequential waypoints (`Publish Point`) |
| `/rospug/planned_path` | `nav_msgs/Path` | Nav → RViz2 / Monitor | Live 2D A\* route computed on `/map` + dynamic obstacles |
| `/cmd_vel` | `geometry_msgs/Twist` | Nav → Locomotion | High-level `[vx, vy, wz]` velocity setpoints |
| `/rospug/clear_goal` | `std_srvs/Trigger` | CLI → Nav | Clear active goal/waypoint queue and planned path |

Unless noted above, topics use `RELIABLE` + `VOLATILE` QoS (`/map` uses `TRANSIENT_LOCAL`; `/particle_cloud` uses `BEST_EFFORT`). The RViz2 fixed frame is `map` when `enable_slam:=true` or `enable_localization:=true` (`sim_lidar` in standalone LiDAR mode).

## Standalone Execution & `deploy_rospug_sim.py`

### Unified Python Launcher (`deploy_rospug_sim.py`)

```bash
source /opt/ros/jazzy/setup.bash
python3 deploy_rospug_sim.py --mode neural
python3 deploy_rospug_sim.py --mode neural --no-rviz
python3 deploy_rospug_sim.py --mode neural --profile rear_swing --allow-crab
python3 deploy_rospug_sim.py --mode classical
python3 deploy_rospug_sim.py --mode teleop --teleop-safety
```

### Running Individual Nodes

```bash
source /opt/ros/jazzy/setup.bash
python3 -m rospug_sim.visualize_lidar_rays
python3 -m rospug_sim.locomotion_node --profile scratch_omni --init-cmd 0.20 0.0 0.0
python3 -m rospug_sim.navigation_node --mode neural
```

### Keyboard Teleop Controls (`--mode teleop`)

| Key | Action | Key | Action |
| :--- | :--- | :--- | :--- |
| `W` / `S` | Increase / decrease `vx` | `1` | Forward trot preset |
| `A` / `D` | Crab left (`+vy`) / right (`-vy`) | `2` / `3` | Arc left / right |
| `Q` / `E` | Turn left (`+wz`) / right (`-wz`) | `4` / `5` | Pivot left / right |
| `Space` | Zero all velocities (`0, 0, 0`) | `6` / `7` / `8` | Crab left / right / fast arc left |

## Debug Telemetry Logs

JSONL/JSON debug logging is **disabled by default**. Enable recording under `logs/session_<YYYYMMDD_HHMMSS>_<mode>/` with `enable_log:=true` (`ros2 launch`) or `--log` (`deploy_rospug_sim.py`):

- `session_meta.json`: Launch mode, profile, PMTG scales, and navigation thresholds.
- `locomotion_debug.jsonl` & `locomotion_summary.json`: 20 Hz IMU/CPG/action/joint tracking telemetry (`stand_mode` flag included) and session summary.
- `nav_debug.jsonl` & `nav_summary.json`: Sector clearances, blind-zone latches, 4 Hz Stage 2B logits/gates, reflex triggers, and `/cmd_vel`.

