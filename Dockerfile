FROM osrf/ros:jazzy-desktop

ENV DEBIAN_FRONTEND=noninteractive \
    ROS_DISTRO=jazzy \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-jazzy-laser-filters \
        ros-jazzy-slam-toolbox \
        ros-jazzy-nav2-map-server \
        ros-jazzy-nav2-amcl \
        ros-jazzy-nav2-lifecycle-manager \
        ros-jazzy-nav2-rviz-plugins \
        python3-scipy \
        python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Install onnxruntime and CPU-only PyTorch while keeping Ubuntu 24.04's numpy 1.x ABI intact
RUN pip install --break-system-packages --no-cache-dir "numpy<2" onnxruntime && \
    pip install --break-system-packages --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
        "numpy<2" torch

WORKDIR /ws
COPY . /ws/src/rospug_sim/

RUN /bin/bash -c "source /opt/ros/jazzy/setup.bash && colcon build --packages-select rospug_sim" && \
    cp -a /ws/src/rospug_sim/maps /ws/maps && \
    mkdir -p /ws/logs && \
    cp /ws/src/rospug_sim/docker/ros_entrypoint.sh /ros_entrypoint.sh && \
    chmod +x /ros_entrypoint.sh

ENTRYPOINT ["/ros_entrypoint.sh"]
CMD ["ros2", "launch", "rospug_sim", "rospug_sim.launch.py", "enable_localization:=true", "wait_for_goal:=true", "map:=/ws/maps/warehouse_map.yaml"]
