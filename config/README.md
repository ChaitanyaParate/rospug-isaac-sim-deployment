# Configuration & Launch Reference

[← Back to Main README](../README.md)

ROS 2 parameters, SLAM / AMCL settings, RViz2 presets, and launch file arguments for `rospug_sim`.

## Config Files

| File | Purpose |
| :--- | :--- |
| [rospug_params.yaml](rospug_params.yaml) | Unified ROS 2 node parameters (`rospug_locomotion_node`, `rospug_navigation_node`, `lidar_200_ray_viewer`) |
| [slam_toolbox_online_async.yaml](slam_toolbox_online_async.yaml) | 2D SLAM config (`HuberLoss`, `min_laser_range: 0.42`, `minimum_travel_distance: 0.30`, balanced loop closure thresholds) |
| [amcl_params.yaml](amcl_params.yaml) | Saved-map localization (`nav2_amcl::OmniMotionModel`, `scan_topic: /scan_rplidar`, `laser_min_range: 0.42`, `base_link`/`odom`/`map`) |
| [scan_200.yaml](scan_200.yaml) | `laser_filters` angular bounds crop (`[-100°, +100°]`) producing `/scan_200` |
| [warehouse_patrol.yaml](warehouse_patrol.yaml) | Closed-loop warehouse waypoint patrol in `map` frame (`enable_slam:=true` / `enable_localization:=true`) |
| [localization_2d.rviz](localization_2d.rviz) | RViz2 view with `/map`, `/particle_cloud`, `/scan_rplidar`, HUD, cyan A\* path, orange dynamic obstacles, `2D Pose Estimate`, `2D Goal Pose`, `Publish Point` |
| [slam_2d.rviz](slam_2d.rviz) | RViz2 view with live SLAM `/map`, `SlamToolboxPlugin`, pose graph, HUD, and goal tools |
| [scan_200.rviz](scan_200.rviz) | Lightweight RViz2 view for free-roam / standalone LiDAR testing |

## Launch Files

### 1. Main Deployment Launch (`launch/rospug_sim.launch.py`)

```bash
ros2 launch rospug_sim rospug_sim.launch.py [arg:=value ...]
```

| Argument | Default | Description |
| :--- | :--- | :--- |
| `params_file` | `config/rospug_params.yaml` | ROS 2 parameter YAML file |
| `enable_localization` | `false` | Load saved map via `nav2_map_server` + `nav2_amcl` and open `localization_2d.rviz` |
| `enable_slam` | `false` | Run `slam_toolbox` (`online_async`) and open `slam_2d.rviz` (cannot combine with `enable_localization`) |
| `map` | `maps/warehouse_map.yaml` | Saved occupancy map YAML for localization |
| `amcl_params_file` | `config/amcl_params.yaml` | Parameter YAML for `amcl` and `map_server` |
| `slam_params_file` | `config/slam_toolbox_online_async.yaml` | Parameter YAML for `slam_toolbox` |
| `wait_for_goal` | YAML (`false`) | Hold neutral stand until `/goal_pose` or `/clicked_point` arrives |
| `waypoints_file` | YAML (`""`) | Optional YAML waypoint route (`config/warehouse_patrol.yaml`) |
| `patrol_loop` | YAML (`false`) | Continuously loop over loaded or queued waypoints |
| `mode` | YAML (`neural`) | High-level controller mode (`neural` \| `classical` \| `teleop`) |
| `profile` | YAML (`scratch_omni`) | Stage 1 policy profile (`scratch_omni` \| `rear_swing`) |
| `actuation_mode` | YAML (`position`) | USD position targets (`position`) or ActuatorNet torques (`actuator_net`) |
| `backend` | YAML (`auto`) | Inference backend (`auto` \| `torch` \| `onnx`) |
| `allow_crab` | YAML (`false`) | Allow lateral `vy` crabbing (capped at `max_cmd_vy: 0.04 m/s`) |
| `publish_lidar_tf` | `auto` | Static `base_link -> sim_lidar` TF (`auto` skips when Isaac Sim broadcasts `/tf_static`) |
| `publish_fallback_tf` | `auto` | Fallback `world -> base_link` TF when SLAM/localization are off and no `/tf` exists |
| `use_sim_time` | `true` | Use Isaac Sim `/clock` timestamps |
| `enable_vis`, `rviz`, `enable_nav` | `true` | Enable/disable LiDAR filter, RViz2 GUI, or navigation node |
| `enable_log`, `log_dir` | `false`, auto | Opt-in session JSONL/JSON telemetry logging |

### 2. Standalone Mapping & Localization Launches

```bash
# Standalone slam_toolbox + RViz2
ros2 launch rospug_sim slam.launch.py publish_lidar_tf:=false

# Standalone map_server + AMCL + RViz2
ros2 launch rospug_sim localization.launch.py map:=/path/to/map.yaml
```

## Global Planner & Idle Stand Tuning (`rospug_params.yaml`)

Key parameters under `rospug_navigation_node` and `rospug_locomotion_node`:

- `stand_when_idle` (`true`): Blends to `0.0 rad` neutral stand when `cmd_vel == (0, 0, 0)`.
- `use_global_planner` (`true`): Enables 2D A\* over `/map` + live dynamic LiDAR replanning.
- `planner_robot_radius_m` (`0.24`): Hard lethal obstacle inflation radius (`m`).
- `planner_cost_radius_m` (`0.60`): Soft clearance cost radius (`m`) keeping routes centered in warehouse aisles.
- `planner_lookahead_m` (`0.75`): Pure-pursuit lookahead distance (`m`) along the planned path.
- `dynamic_obstacle_ttl_s` (`20.0`): Persistence (`s`) of unmapped obstacles before expiring (cleared sooner along unobstructed rays).
- `replan_period_s` (`1.0`): Periodic A\* refresh interval (`s`); blocked routes replan immediately.

