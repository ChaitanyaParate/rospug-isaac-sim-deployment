#!/usr/bin/env python3
"""One-command 200-degree RPLIDAR visualization for Isaac Sim + ROS 2 Jazzy (RViz Marker topic fixed).

What it does:
  1. Ensures the laser_filters 200-degree angular filter is running:
       /scan_rplidar -> /scan_200
  2. Subscribes to /scan_200 and publishes green LINE_LIST hit rays on:
       /scan_200/rays
  3. Writes an RViz2 config with both the LaserScan and Marker displays.
  4. Opens RViz2 automatically with Fixed Frame = sim_lidar.

Run after sourcing ROS 2 Jazzy:
    source /opt/ros/jazzy/setup.bash
    python3 -m rospug_sim.visualize_lidar_rays

The raw Isaac Sim topic /scan_rplidar is never modified.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from typing import Optional

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import LaserScan
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point
from builtin_interfaces.msg import Duration

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rospug_sim.cpg_core import CONFIG_DIR


# ---------------------------------------------------------------------------
# User configuration
# ---------------------------------------------------------------------------
RAW_SCAN_TOPIC = "/scan_rplidar"
FILTERED_SCAN_TOPIC = "/scan_200"
RAY_MARKER_TOPIC = "/scan_200/rays"
LIDAR_FRAME = "sim_lidar"

# Draw one out of every N valid returns. Lower this to 1 for every hit ray.
RAY_STRIDE = 10
RAY_LINE_WIDTH_METRES = 0.002
RAY_LIFETIME_SECONDS = 0.25

FILTER_NODE_NAME = "/scan_to_scan_filter_chain"
FILTER_CONFIG_DIR = CONFIG_DIR
FILTER_YAML_PATH = FILTER_CONFIG_DIR / "scan_200.yaml"
RVIZ_CONFIG_PATH = FILTER_CONFIG_DIR / "scan_200.rviz"


FILTER_YAML = """scan_to_scan_filter_chain:
  ros__parameters:
    filter1:
      name: forward_200
      type: laser_filters/LaserScanAngularBoundsFilter
      params:
        lower_angle: -1.745329252
        upper_angle: 1.745329252
"""


RVIZ_CONFIG = """Panels:
  - Class: rviz_common/Displays
    Help Height: 78
    Name: Displays
    Property Tree Widget:
      Expanded:
        - /Global Options1
        - /Status1
        - /200 Degree LaserScan1
        - /200 Degree Hit Rays1
      Splitter Ratio: 0.5
    Tree Height: 650
  - Class: rviz_common/Selection
    Name: Selection
  - Class: rviz_common/Views
    Expanded:
      - /Current View1
    Name: Views
Visualization Manager:
  Class: ""
  Displays:
    - Alpha: 0.5
      Cell Size: 1
      Class: rviz_default_plugins/Grid
      Color: 160; 160; 164
      Enabled: true
      Line Style:
        Line Width: 0.03
        Value: Lines
      Name: Grid
      Normal Cell Count: 0
      Offset: 0; 0; 0
      Plane: XY
      Plane Cell Count: 10
      Reference Frame: <Fixed Frame>
      Value: true
    - Alpha: 1
      Autocompute Intensity Bounds: true
      Channel Name: intensity
      Class: rviz_default_plugins/LaserScan
      Color Transformer: Intensity
      Decay Time: 0
      Enabled: true
      Invert Rainbow: false
      Max Color: 255; 255; 255
      Min Color: 0; 0; 0
      Name: 200 Degree LaserScan
      Position Transformer: XYZ
      Queue Size: 10
      Selectable: true
      Size (Pixels): 3
      Size (m): 0.025
      Style: Points
      Topic:
        Depth: 5
        Durability Policy: Volatile
        History Policy: Keep Last
        Reliability Policy: Reliable
        Value: /scan_200
      Use Fixed Frame: true
      Use rainbow: true
    - Class: rviz_default_plugins/Marker
      Enabled: true
      Name: 200 Degree Hit Rays
      Namespaces:
        rplidar_200_hit_rays: true
      Topic:
        Depth: 10
        Durability Policy: Volatile
        History Policy: Keep Last
        Reliability Policy: Reliable
        Value: /scan_200/rays
      Queue Size: 10
    - Class: rviz_default_plugins/MarkerArray
      Enabled: true
      Name: Navigation HUD
      Namespaces:
        rospug_nav_hud: true
      Topic:
        Depth: 10
        Durability Policy: Volatile
        History Policy: Keep Last
        Reliability Policy: Reliable
        Value: /scan_200/nav_hud
      Queue Size: 10
  Enabled: true
  Global Options:
    Background Color: 48; 48; 48
    Fixed Frame: sim_lidar
    Frame Rate: 30
  Name: root
  Tools:
    - Class: rviz_default_plugins/Interact
    - Class: rviz_default_plugins/MoveCamera
    - Class: rviz_default_plugins/Select
    - Class: rviz_default_plugins/FocusCamera
    - Class: rviz_default_plugins/Measure
    - Class: rviz_default_plugins/SetInitialPose
      Topic:
        Depth: 5
        Durability Policy: Volatile
        History Policy: Keep Last
        Reliability Policy: Reliable
        Value: /initialpose
    - Class: rviz_default_plugins/SetGoal
      Topic:
        Depth: 5
        Durability Policy: Volatile
        History Policy: Keep Last
        Reliability Policy: Reliable
        Value: /goal_pose
    - Class: rviz_default_plugins/PublishPoint
      Single click: true
      Topic:
        Depth: 5
        Durability Policy: Volatile
        History Policy: Keep Last
        Reliability Policy: Reliable
        Value: /clicked_point
  Views:
    Current:
      Class: rviz_default_plugins/Orbit
      Distance: 5
      Focal Point:
        X: 0
        Y: 0
        Z: 0
      Name: Current View
      Near Clip Distance: 0.01
      Pitch: 1.25
      Target Frame: <Fixed Frame>
      Yaw: 0.785398
      Value: Orbit (rviz_default_plugins)
"""


_CHILD_PROCESSES: list[subprocess.Popen] = []


def write_runtime_configs() -> None:
    """Ensure the filter params and RViz display configuration exist locally."""
    FILTER_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    if not FILTER_YAML_PATH.exists():
        FILTER_YAML_PATH.write_text(FILTER_YAML, encoding="utf-8")
    if not RVIZ_CONFIG_PATH.exists():
        RVIZ_CONFIG_PATH.write_text(RVIZ_CONFIG, encoding="utf-8")


def command_exists(command: str) -> bool:
    return shutil.which(command) is not None


def ros2_node_is_running(node_name: str) -> bool:
    """Check the ROS graph so we do not start a duplicate filter node."""
    try:
        result = subprocess.run(
            ["ros2", "node", "list"],
            check=False,
            capture_output=True,
            text=True,
            timeout=8,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False

    names = {line.strip() for line in result.stdout.splitlines() if line.strip()}
    return node_name in names or node_name.lstrip("/") in names


def topic_has_any_publisher(topic_name: str) -> bool:
    """Return True if a ROS topic currently reports at least one publisher."""
    try:
        result = subprocess.run(
            ["ros2", "topic", "info", topic_name],
            check=False,
            capture_output=True,
            text=True,
            timeout=8,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False

    for line in result.stdout.splitlines():
        if line.strip().startswith("Publisher count:"):
            try:
                return int(line.split(":", 1)[1].strip()) > 0
            except ValueError:
                return False
    return False


def start_child_process(command: list[str], label: str) -> subprocess.Popen:
    """Launch a child process and keep its handle for clean shutdown."""
    try:
        process = subprocess.Popen(command)
    except OSError as exc:
        raise RuntimeError(f"Could not start {label}: {exc}") from exc

    _CHILD_PROCESSES.append(process)
    return process


def ensure_filter_running(force: bool = False) -> Optional[subprocess.Popen]:
    """Start the laser_filters chain if it is not already in the ROS graph."""
    if not force and ros2_node_is_running(FILTER_NODE_NAME):
        print(f"[INFO] Existing {FILTER_NODE_NAME} detected; reusing it.")
        return None

    if not command_exists("ros2"):
        raise RuntimeError("The 'ros2' command was not found. Source /opt/ros/jazzy/setup.bash first.")

    print("[INFO] Starting laser_filters for /scan_rplidar -> /scan_200 ...")
    command = [
        "ros2", "run", "laser_filters", "scan_to_scan_filter_chain",
        "--ros-args",
        "--params-file", str(FILTER_YAML_PATH),
        "-r", f"scan:={RAW_SCAN_TOPIC}",
        "-r", f"scan_filtered:={FILTERED_SCAN_TOPIC}",
    ]
    return start_child_process(command, "laser_filters node")


def ensure_rviz_frame_available() -> Optional[subprocess.Popen]:
    """If there is no TF publisher at all, publish visualization fallback TFs.

    Publishes world -> base_link (identity) and base_link -> sim_lidar using the
    USD/URDF extrinsic (+0.0985, 0.0, +0.0954) m so RViz can display both base_link
    and sim_lidar frames. If the robot's real TF tree is being published, this
    fallback is skipped.
    """
    if topic_has_any_publisher("/tf") or topic_has_any_publisher("/tf_static"):
        print("[INFO] TF publisher detected; not adding fallback TFs.")
        return None

    print("[INFO] No TF publishers detected. Starting visualization fallback TFs:")
    print("       world -> base_link (0, 0, 0) and base_link -> sim_lidar (0.0985, 0.0, 0.0954)")

    start_child_process(
        [
            "ros2", "run", "tf2_ros", "static_transform_publisher",
            "--x", "0", "--y", "0", "--z", "0",
            "--roll", "0", "--pitch", "0", "--yaw", "0",
            "--frame-id", "world",
            "--child-frame-id", "base_link",
        ],
        "RViz fallback world->base_link TF publisher",
    )
    return start_child_process(
        [
            "ros2", "run", "tf2_ros", "static_transform_publisher",
            "--x", "0.0985", "--y", "0.0", "--z", "0.0954",
            "--roll", "0", "--pitch", "0", "--yaw", "0",
            "--frame-id", "base_link",
            "--child-frame-id", LIDAR_FRAME,
        ],
        "RViz fallback base_link->sim_lidar TF publisher",
    )


class LidarRayViewer(Node):
    """Draw sparse green line segments for valid hits in the filtered 200° scan."""

    def __init__(
        self,
        ray_stride: int = RAY_STRIDE,
        line_width: float = RAY_LINE_WIDTH_METRES,
        standalone: bool = True,
    ):
        super().__init__("lidar_200_ray_viewer")
        self.declare_parameter("raw_scan_topic", RAW_SCAN_TOPIC)
        self.declare_parameter("filtered_scan_topic", FILTERED_SCAN_TOPIC)
        self.declare_parameter("ray_marker_topic", RAY_MARKER_TOPIC)
        self.declare_parameter("lidar_frame", LIDAR_FRAME)
        self.declare_parameter("ray_stride", int(ray_stride))
        self.declare_parameter("line_width", float(line_width))
        self.declare_parameter("ray_lifetime", float(RAY_LIFETIME_SECONDS))
        self.declare_parameter("standalone", bool(standalone))

        self.filtered_scan_topic = str(self.get_parameter("filtered_scan_topic").value)
        self.ray_marker_topic = str(self.get_parameter("ray_marker_topic").value)
        self.ray_stride = max(1, int(self.get_parameter("ray_stride").value))
        self.line_width = max(0.0005, float(self.get_parameter("line_width").value))
        self.ray_lifetime = max(0.05, float(self.get_parameter("ray_lifetime").value))
        self.standalone = bool(self.get_parameter("standalone").value)
        self.scan_count = 0

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )

        self.marker_pub = self.create_publisher(
            Marker,
            self.ray_marker_topic,
            qos,
        )
        self.scan_sub = self.create_subscription(
            LaserScan,
            self.filtered_scan_topic,
            self.scan_callback,
            qos,
        )

        self.get_logger().info(
            f"Ray viewer subscribed to {self.filtered_scan_topic}; "
            f"publishing green hit rays on {self.ray_marker_topic}."
        )

    def scan_callback(self, scan: LaserScan) -> None:
        marker = Marker()
        marker.header = scan.header
        marker.ns = "rplidar_200_hit_rays"
        marker.id = 0
        marker.type = Marker.LINE_LIST
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = self.line_width
        marker.color.r = 0.10
        marker.color.g = 1.0
        marker.color.b = 0.20
        marker.color.a = 1.0
        marker.lifetime = Duration(sec=0, nanosec=int(self.ray_lifetime * 1e9))

        origin = Point(x=0.0, y=0.0, z=0.0)
        valid_hits = 0

        for index, distance in enumerate(scan.ranges):
            if index % self.ray_stride != 0:
                continue
            if not math.isfinite(distance):
                continue
            if distance < scan.range_min or distance > scan.range_max:
                continue

            angle = scan.angle_min + index * scan.angle_increment
            endpoint = Point(
                x=float(distance * math.cos(angle)),
                y=float(distance * math.sin(angle)),
                z=0.0,
            )
            marker.points.append(origin)
            marker.points.append(endpoint)
            valid_hits += 1

        self.marker_pub.publish(marker)
        self.scan_count += 1

        if self.scan_count == 1:
            self.get_logger().info(
                f"First /scan_200 received: {len(scan.ranges)} beams, "
                f"angle [{math.degrees(scan.angle_min):.2f}°, "
                f"{math.degrees(scan.angle_max):.2f}°], "
                f"{valid_hits} displayed hit rays, frame='{scan.header.frame_id}'."
            )


def cleanup() -> None:
    """Stop only child processes launched by this script."""
    for process in reversed(_CHILD_PROCESSES):
        if process.poll() is None:
            process.terminate()
    for process in reversed(_CHILD_PROCESSES):
        if process.poll() is None:
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch the 200-degree ROS 2 LiDAR filter, ray markers, and RViz2."
    )
    parser.add_argument(
        "--force-filter",
        action="store_true",
        help="Start a new laser_filters node even if one is already running (usually not needed).",
    )
    parser.add_argument(
        "--no-rviz",
        action="store_true",
        help="Run the filter/ray publisher without opening RViz2.",
    )
    parser.add_argument(
        "--no-standalone",
        action="store_true",
        help="Run only the LidarRayViewer node without spawning laser_filters/TF/RViz2 child processes.",
    )
    parser.add_argument(
        "--ray-stride",
        type=int,
        default=RAY_STRIDE,
        help="Draw one out of every N valid returns (default: 10; use 1 for every hit).",
    )
    return parser.parse_args(argv)


def main() -> int:
    cli_args = remove_ros_args(args=sys.argv)[1:]
    args = parse_args(cli_args)

    node = None
    try:
        rclpy.init(args=sys.argv)
        node = LidarRayViewer(
            ray_stride=args.ray_stride,
            standalone=not args.no_standalone,
        )

        if node.standalone:
            if not command_exists("ros2"):
                print("[ERROR] ROS 2 is not available in PATH. Run: source /opt/ros/jazzy/setup.bash", file=sys.stderr)
                return 2
            if not args.no_rviz and not command_exists("rviz2"):
                print("[ERROR] rviz2 was not found. Install/source the ROS 2 RViz packages first.", file=sys.stderr)
                return 2

            write_runtime_configs()

            ensure_filter_running(force=args.force_filter)
            # Give a newly started filter and DDS discovery a moment to initialize.
            time.sleep(1.5)

            tf_process = ensure_rviz_frame_available()
            if tf_process is not None:
                time.sleep(0.5)

            if not args.no_rviz:
                print(f"[INFO] Opening RViz2 with {RVIZ_CONFIG_PATH} ...")
                start_child_process(
                    ["rviz2", "-d", str(RVIZ_CONFIG_PATH)],
                    "RViz2",
                )

            print("\n[READY] 200-degree LiDAR visualization is running.")
            print(f"  Raw scan:      {RAW_SCAN_TOPIC}")
            print(f"  Filtered scan: {FILTERED_SCAN_TOPIC}")
            print(f"  Hit-ray marker:{RAY_MARKER_TOPIC}")
            print(f"  Fixed frame:   {LIDAR_FRAME}")
            print("Press Ctrl+C in this terminal to stop the processes started by this script.\n")

        rclpy.spin(node)
        return 0

    except KeyboardInterrupt:
        print("\n[INFO] Shutdown requested.")
        return 0
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
