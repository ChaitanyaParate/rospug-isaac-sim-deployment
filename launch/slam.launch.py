"""Standalone ROS 2 Launch file for 2D SLAM mapping with slam_toolbox.

Requires Isaac Sim to publish:
  - /scan_rplidar (sensor_msgs/LaserScan, frame_id='sim_lidar')
  - /tf with odom -> base_link (and optionally /odom)
  - /clock when use_sim_time:=true (recommended for Isaac Sim)

Examples:
  ros2 launch rospug_sim slam.launch.py
  ros2 launch rospug_sim slam.launch.py use_sim_time:=false rviz:=true
  ros2 launch rospug_sim slam.launch.py slam_params_file:=/path/to/custom_slam.yaml
"""

from __future__ import annotations

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    rospug_share = Path(get_package_share_directory("rospug_sim"))
    slam_toolbox_share = Path(get_package_share_directory("slam_toolbox"))

    default_slam_params = str(rospug_share / "config" / "slam_toolbox_online_async.yaml")
    default_rviz = str(rospug_share / "config" / "slam_2d.rviz")

    use_sim_time = LaunchConfiguration("use_sim_time")
    slam_params_file = LaunchConfiguration("slam_params_file")
    publish_lidar_tf = LaunchConfiguration("publish_lidar_tf")
    rviz = LaunchConfiguration("rviz")
    rviz_config = LaunchConfiguration("rviz_config")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="true",
                description="Use Isaac Sim /clock timestamps (recommended: true)",
            ),
            DeclareLaunchArgument(
                "slam_params_file",
                default_value=default_slam_params,
                description="Path to slam_toolbox YAML parameter file",
            ),
            DeclareLaunchArgument(
                "publish_lidar_tf",
                default_value="true",
                description="Publish static base_link -> sim_lidar extrinsic TF",
            ),
            DeclareLaunchArgument(
                "rviz",
                default_value="true",
                description="Launch RViz2 with 2D SLAM display config",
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
                parameters=[{"use_sim_time": use_sim_time}],
                condition=IfCondition(publish_lidar_tf),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    str(slam_toolbox_share / "launch" / "online_async_launch.py")
                ),
                launch_arguments={
                    "use_sim_time": use_sim_time,
                    "slam_params_file": slam_params_file,
                }.items(),
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                arguments=["-d", rviz_config],
                parameters=[{"use_sim_time": use_sim_time}],
                output="screen",
                condition=IfCondition(rviz),
            ),
        ]
    )
