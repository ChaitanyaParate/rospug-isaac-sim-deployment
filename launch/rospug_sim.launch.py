"""ROS 2 Launch file for ROSpug hierarchical CPG-RL Isaac Sim deployment.

Examples:
  ros2 launch rospug_sim rospug_sim.launch.py
  ros2 launch rospug_sim rospug_sim.launch.py mode:=classical rviz:=false
  ros2 launch rospug_sim rospug_sim.launch.py params_file:=/path/to/my_params.yaml
  ros2 launch rospug_sim rospug_sim.launch.py profile:=rear_swing allow_crab:=true
  ros2 launch rospug_sim rospug_sim.launch.py enable_slam:=true
  ros2 launch rospug_sim rospug_sim.launch.py enable_localization:=true
"""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import subprocess
import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _as_bool(val: str) -> bool:
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def _topic_has_publisher(topic: str) -> bool:
    try:
        res = subprocess.run(
            ["ros2", "topic", "info", topic],
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
        )
        for line in res.stdout.splitlines():
            if line.strip().startswith("Publisher count:"):
                if int(line.split(":", 1)[1].strip()) > 0:
                    return True
    except Exception:
        pass
    return False


def _tf_topic_has_publisher() -> bool:
    return any(_topic_has_publisher(topic) for topic in ("/tf", "/tf_static"))


def _default_session_log_dir(mode_label: str) -> str:
    # Prefer repo-local logs/ when running from source checkout, else CWD/logs
    pkg_share = Path(get_package_share_directory("rospug_sim"))
    source_root = Path(__file__).resolve().parent.parent
    base = source_root / "logs" if (source_root / "deploy_rospug_sim.py").is_file() else Path.cwd() / "logs"
    if not os.access(base.parent if base.parent.exists() else Path.home(), os.W_OK):
        base = Path.home() / ".ros" / "rospug_sim" / "logs"
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = mode_label if mode_label else "launch"
    session_dir = base / f"session_{ts}_{tag}"
    return str(session_dir)


def _launch_setup(context, *args, **kwargs):
    pkg_share = Path(get_package_share_directory("rospug_sim"))
    params_file = LaunchConfiguration("params_file").perform(context)
    mode_arg = LaunchConfiguration("mode").perform(context).strip()
    profile_arg = LaunchConfiguration("profile").perform(context).strip()
    actuation_arg = LaunchConfiguration("actuation_mode").perform(context).strip()
    backend_arg = LaunchConfiguration("backend").perform(context).strip()
    allow_crab_arg = LaunchConfiguration("allow_crab").perform(context).strip()
    enable_vis = _as_bool(LaunchConfiguration("enable_vis").perform(context))
    enable_rviz = _as_bool(LaunchConfiguration("rviz").perform(context))
    enable_nav = _as_bool(LaunchConfiguration("enable_nav").perform(context))
    enable_slam = _as_bool(LaunchConfiguration("enable_slam").perform(context))
    slam_params_file = LaunchConfiguration("slam_params_file").perform(context).strip()
    enable_localization = _as_bool(LaunchConfiguration("enable_localization").perform(context))
    map_file = LaunchConfiguration("map").perform(context).strip()
    amcl_params_file = LaunchConfiguration("amcl_params_file").perform(context).strip()
    if enable_slam and enable_localization:
        raise ValueError(
            "enable_slam and enable_localization cannot both be true "
            "(both publish /map and map -> odom TF)."
        )
    use_map_frame = enable_slam or enable_localization
    use_sim_time_str = LaunchConfiguration("use_sim_time").perform(context).strip() or "true"
    use_sim_time_bool = _as_bool(use_sim_time_str)
    publish_lidar_tf_mode = LaunchConfiguration("publish_lidar_tf").perform(context).strip().lower()
    if publish_lidar_tf_mode == "auto":
        publish_lidar_tf = not _topic_has_publisher("/tf_static")
    else:
        publish_lidar_tf = _as_bool(publish_lidar_tf_mode)
    fallback_tf_mode = LaunchConfiguration("publish_fallback_tf").perform(context).strip().lower()
    enable_log_arg = LaunchConfiguration("enable_log").perform(context).strip()
    log_dir_arg = LaunchConfiguration("log_dir").perform(context).strip()
    wait_for_goal_arg = LaunchConfiguration("wait_for_goal").perform(context).strip()
    waypoints_file_arg = LaunchConfiguration("waypoints_file").perform(context).strip()
    patrol_loop_arg = LaunchConfiguration("patrol_loop").perform(context).strip()

    ll_overrides: dict = {}
    hl_overrides: dict = {}
    if profile_arg:
        ll_overrides["profile"] = profile_arg
    if actuation_arg:
        ll_overrides["actuation_mode"] = actuation_arg
    if backend_arg:
        ll_overrides["backend"] = backend_arg
        hl_overrides["backend"] = backend_arg
    if mode_arg:
        hl_overrides["mode"] = mode_arg
    if allow_crab_arg:
        hl_overrides["allow_crab"] = _as_bool(allow_crab_arg)
    if wait_for_goal_arg:
        hl_overrides["wait_for_goal"] = _as_bool(wait_for_goal_arg)
    if waypoints_file_arg:
        hl_overrides["waypoints_file"] = waypoints_file_arg
    if patrol_loop_arg:
        hl_overrides["patrol_loop"] = _as_bool(patrol_loop_arg)
    yaml_ll_log = False
    yaml_hl_log = False
    try:
        with open(params_file, "r", encoding="utf-8") as yf:
            ydata = yaml.safe_load(yf) or {}
        yaml_ll_log = bool(ydata.get("rospug_locomotion_node", {}).get("ros__parameters", {}).get("enable_log", False))
        yaml_hl_log = bool(ydata.get("rospug_navigation_node", {}).get("ros__parameters", {}).get("enable_log", False))
    except Exception:
        pass

    if enable_log_arg:
        ll_log_enabled = _as_bool(enable_log_arg)
        hl_log_enabled = ll_log_enabled
        ll_overrides["enable_log"] = ll_log_enabled
        hl_overrides["enable_log"] = hl_log_enabled
    elif log_dir_arg:
        ll_log_enabled = True
        hl_log_enabled = True
        ll_overrides["enable_log"] = True
        hl_overrides["enable_log"] = True
    else:
        ll_log_enabled = yaml_ll_log
        hl_log_enabled = yaml_hl_log

    if ll_log_enabled or hl_log_enabled:
        resolved_log_dir = log_dir_arg or _default_session_log_dir(mode_arg or "neural")
        if ll_log_enabled:
            ll_overrides["log_dir"] = resolved_log_dir
        if hl_log_enabled:
            hl_overrides["log_dir"] = resolved_log_dir

    actions = []

    # 1. LiDAR filter + ray marker viewer + TFs + optional SLAM/localization + RViz2
    if enable_vis:
        scan_yaml = str(pkg_share / "config" / "scan_200.yaml")

        actions.append(
            Node(
                package="laser_filters",
                executable="scan_to_scan_filter_chain",
                name="scan_to_scan_filter_chain",
                parameters=[scan_yaml],
                remappings=[("scan", "/scan_rplidar"), ("scan_filtered", "/scan_200")],
                output="screen",
            )
        )
        actions.append(
            Node(
                package="rospug_sim",
                executable="visualize_lidar_rays",
                name="lidar_200_ray_viewer",
                parameters=[params_file, {"standalone": False}],
                output="screen",
            )
        )

        # Fallback world -> base_link only when SLAM/localization are disabled and no external /tf exists
        add_world_base_tf = False
        if not use_map_frame:
            if fallback_tf_mode == "true":
                add_world_base_tf = True
            elif fallback_tf_mode == "auto":
                add_world_base_tf = not _tf_topic_has_publisher()

        if add_world_base_tf:
            actions.append(
                Node(
                    package="tf2_ros",
                    executable="static_transform_publisher",
                    name="rospug_world_to_base_tf",
                    arguments=[
                        "--x", "0", "--y", "0", "--z", "0",
                        "--roll", "0", "--pitch", "0", "--yaw", "0",
                        "--frame-id", "world", "--child-frame-id", "base_link",
                    ],
                )
            )

    if publish_lidar_tf and (enable_vis or use_map_frame):
        lidar_tf_params = [{"use_sim_time": use_sim_time_bool}] if use_map_frame else []
        actions.append(
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="rospug_base_to_lidar_tf",
                arguments=[
                    "--x", "0.0985", "--y", "0.0", "--z", "0.0954",
                    "--roll", "0", "--pitch", "0", "--yaw", "0",
                    "--frame-id", "base_link", "--child-frame-id", "sim_lidar",
                ],
                parameters=lidar_tf_params,
            )
        )

    if enable_slam:
        slam_toolbox_share = Path(get_package_share_directory("slam_toolbox"))
        actions.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    str(slam_toolbox_share / "launch" / "online_async_launch.py")
                ),
                launch_arguments={
                    "use_sim_time": use_sim_time_str,
                    "slam_params_file": slam_params_file,
                }.items(),
            )
        )

    if enable_localization:
        actions.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    str(pkg_share / "launch" / "localization.launch.py")
                ),
                launch_arguments={
                    "map": map_file,
                    "amcl_params_file": amcl_params_file,
                    "use_sim_time": use_sim_time_str,
                    "rviz": "false",
                    "publish_lidar_tf": "false",
                }.items(),
            )
        )

    if enable_rviz and (enable_vis or use_map_frame):
        if enable_slam:
            rviz_cfg = str(pkg_share / "config" / "slam_2d.rviz")
        elif enable_localization:
            rviz_cfg = str(pkg_share / "config" / "localization_2d.rviz")
        else:
            rviz_cfg = str(pkg_share / "config" / "scan_200.rviz")
        rviz_params = [{"use_sim_time": use_sim_time_bool}] if use_map_frame else []
        actions.append(
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                arguments=["-d", rviz_cfg],
                parameters=rviz_params,
                output="screen",
            )
        )

    # 2. Stage 1 Low-Level CPG-RL Locomotion Node
    ll_params = [params_file] + ([ll_overrides] if ll_overrides else [])
    actions.append(
        Node(
            package="rospug_sim",
            executable="locomotion_node",
            name="rospug_locomotion_node",
            parameters=ll_params,
            output="screen",
        )
    )

    # 3. Stage 2B High-Level Navigation Node (interactive teleop runs in a foreground TTY)
    if enable_nav:
        if mode_arg == "teleop":
            actions.append(
                LogInfo(
                    msg=(
                        "[rospug_sim] mode:=teleop requires interactive terminal stdin; skipping background "
                        "navigation_node. Run in another terminal: "
                        "ros2 run rospug_sim navigation_node --ros-args -p mode:=teleop"
                    )
                )
            )
        else:
            hl_params = [params_file] + ([hl_overrides] if hl_overrides else [])
            actions.append(
                Node(
                    package="rospug_sim",
                    executable="navigation_node",
                    name="rospug_navigation_node",
                    parameters=hl_params,
                    output="screen",
                )
            )

    return actions


def generate_launch_description() -> LaunchDescription:
    pkg_share = Path(get_package_share_directory("rospug_sim"))
    default_params = str(pkg_share / "config" / "rospug_params.yaml")
    default_slam_params = str(pkg_share / "config" / "slam_toolbox_online_async.yaml")
    default_map = str(pkg_share / "maps" / "warehouse_map.yaml")
    default_amcl_params = str(pkg_share / "config" / "amcl_params.yaml")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=default_params,
                description="Path to ROS 2 parameter YAML file",
            ),
            DeclareLaunchArgument(
                "mode",
                default_value="",
                description="Optional override for navigation mode (neural | classical | teleop); empty uses YAML",
            ),
            DeclareLaunchArgument(
                "profile",
                default_value="",
                description="Optional override for Stage 1 profile (scratch_omni | rear_swing); empty uses YAML",
            ),
            DeclareLaunchArgument(
                "actuation_mode",
                default_value="",
                description="Optional override for actuation_mode (position | actuator_net); empty uses YAML",
            ),
            DeclareLaunchArgument(
                "backend",
                default_value="",
                description="Optional override for inference backend (auto | tensorrt | trt | onnx | torch); empty uses YAML",
            ),
            DeclareLaunchArgument(
                "allow_crab",
                default_value="",
                description="Optional bool override for lateral vy crabbing during neural nav; empty uses YAML",
            ),
            DeclareLaunchArgument("enable_vis", default_value="true", description="Launch LiDAR filter and ray markers"),
            DeclareLaunchArgument("rviz", default_value="true", description="Launch RViz2 GUI"),
            DeclareLaunchArgument(
                "enable_slam",
                default_value="false",
                description="Launch slam_toolbox (online_async) and open 2D SLAM RViz2 config (requires odom -> base_link TF)",
            ),
            DeclareLaunchArgument(
                "slam_params_file",
                default_value=default_slam_params,
                description="Path to slam_toolbox YAML parameter file",
            ),
            DeclareLaunchArgument(
                "enable_localization",
                default_value="false",
                description="Load a saved map YAML with nav2_map_server + AMCL localization and open 2D localization RViz2 config",
            ),
            DeclareLaunchArgument(
                "map",
                default_value=default_map,
                description="Path to saved map YAML file for nav2_map_server",
            ),
            DeclareLaunchArgument(
                "amcl_params_file",
                default_value=default_amcl_params,
                description="Path to AMCL and map_server YAML parameter file",
            ),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="true",
                description="Use Isaac Sim /clock timestamps for SLAM/localization, RViz2, and TFs",
            ),
            DeclareLaunchArgument(
                "publish_lidar_tf",
                default_value="auto",
                description="Publish static base_link -> sim_lidar extrinsic TF (auto | true | false)",
            ),
            DeclareLaunchArgument(
                "publish_fallback_tf",
                default_value="auto",
                description="Publish static world -> base_link fallback TF when SLAM is disabled and no /tf exists (auto | true | false)",
            ),
            DeclareLaunchArgument("enable_nav", default_value="true", description="Launch Stage 2B navigation node"),
            DeclareLaunchArgument(
                "wait_for_goal",
                default_value="",
                description="Optional bool override: stand idle until /goal_pose or waypoint arrives",
            ),
            DeclareLaunchArgument(
                "waypoints_file",
                default_value="",
                description="Optional YAML waypoint patrol file path",
            ),
            DeclareLaunchArgument(
                "patrol_loop",
                default_value="",
                description="Optional bool override to loop continuously over loaded/queued waypoints",
            ),
            DeclareLaunchArgument("enable_log", default_value="", description="Optional bool override for JSONL logging"),
            DeclareLaunchArgument("log_dir", default_value="", description="Optional shared session log directory"),
            OpaqueFunction(function=_launch_setup),
        ]
    )

