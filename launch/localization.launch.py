"""Standalone ROS 2 Launch file for saved-map localization (map_server + AMCL).

Requires Isaac Sim to publish:
  - /scan_rplidar (sensor_msgs/LaserScan, frame_id='sim_lidar')
  - /tf with odom -> base_link (and /tf_static with base_link -> sim_lidar)
  - /clock when use_sim_time:=true (recommended for Isaac Sim)

Examples:
  ros2 launch rospug_sim localization.launch.py
  ros2 launch rospug_sim localization.launch.py map:=/path/to/my_map.yaml
  ros2 launch rospug_sim localization.launch.py use_sim_time:=false rviz:=false
"""

from __future__ import annotations

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    rospug_share = Path(get_package_share_directory("rospug_sim"))

    default_map = str(rospug_share / "maps" / "warehouse_map.yaml")
    default_amcl_params = str(rospug_share / "config" / "amcl_params.yaml")
    default_rviz = str(rospug_share / "config" / "localization_2d.rviz")

    map_yaml = LaunchConfiguration("map")
    amcl_params_file = LaunchConfiguration("amcl_params_file")
    use_sim_time = LaunchConfiguration("use_sim_time")
    autostart = LaunchConfiguration("autostart")
    publish_lidar_tf = LaunchConfiguration("publish_lidar_tf")
    rviz = LaunchConfiguration("rviz")
    rviz_config = LaunchConfiguration("rviz_config")

    use_sim_time_param = ParameterValue(use_sim_time, value_type=bool)
    autostart_param = ParameterValue(autostart, value_type=bool)

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "map",
                default_value=default_map,
                description="Full path to saved map YAML file to load",
            ),
            DeclareLaunchArgument(
                "amcl_params_file",
                default_value=default_amcl_params,
                description="Path to AMCL and map_server YAML parameter file",
            ),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="true",
                description="Use Isaac Sim /clock timestamps (recommended: true)",
            ),
            DeclareLaunchArgument(
                "autostart",
                default_value="true",
                description="Automatically transition map_server and amcl to active",
            ),
            DeclareLaunchArgument(
                "publish_lidar_tf",
                default_value="false",
                description="Publish static base_link -> sim_lidar extrinsic TF (false when Isaac Sim publishes /tf_static)",
            ),
            DeclareLaunchArgument(
                "rviz",
                default_value="true",
                description="Launch RViz2 with 2D localization display config",
            ),
            DeclareLaunchArgument(
                "rviz_config",
                default_value=default_rviz,
                description="Path to RViz2 configuration file",
            ),
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="rospug_base_to_lidar_tf",
                arguments=[
                    "--x", "0.0985", "--y", "0.0", "--z", "0.0954",
                    "--roll", "0", "--pitch", "0", "--yaw", "0",
                    "--frame-id", "base_link", "--child-frame-id", "sim_lidar",
                ],
                parameters=[{"use_sim_time": use_sim_time_param}],
                condition=IfCondition(publish_lidar_tf),
            ),
            Node(
                package="nav2_map_server",
                executable="map_server",
                name="map_server",
                output="screen",
                parameters=[
                    amcl_params_file,
                    {
                        "yaml_filename": map_yaml,
                        "use_sim_time": use_sim_time_param,
                    },
                ],
            ),
            Node(
                package="nav2_amcl",
                executable="amcl",
                name="amcl",
                output="screen",
                parameters=[
                    amcl_params_file,
                    {"use_sim_time": use_sim_time_param},
                ],
            ),
            Node(
                package="nav2_lifecycle_manager",
                executable="lifecycle_manager",
                name="lifecycle_manager_localization",
                output="screen",
                parameters=[
                    {
                        "use_sim_time": use_sim_time_param,
                        "autostart": autostart_param,
                        "node_names": ["map_server", "amcl"],
                    }
                ],
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                arguments=["-d", rviz_config],
                parameters=[{"use_sim_time": use_sim_time_param}],
                output="screen",
                condition=IfCondition(rviz),
            ),
        ]
    )

