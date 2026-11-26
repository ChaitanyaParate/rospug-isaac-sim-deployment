# Isaac Sim Warehouse Scene & USD Assets

[← Back to Main README](../README.md)

Portable **NVIDIA Isaac Sim 6.0** warehouse environment ([warehouse_ros_pug.usd](warehouse_ros_pug.usd)) referencing the local ROSpug articulation ([assets/pug_v5_ros.usd](assets/pug_v5_ros.usd)).

## USD Physics Configuration

[warehouse_ros_pug.usd](warehouse_ros_pug.usd) matches the Isaac Lab training plant at `120 Hz` PhysX:

- **Physics Scene (`/PhysicsScene`):** `physxScene:timeStepsPerSecond = 120`
- **Ground Material (`/Lab/PhysicsMaterial`):** `staticFriction = 1.0`, `dynamicFriction = 1.0`, `restitution = 0.0` (bound to `/Lab/WarehouseRoot/Structure/floor`)
- **All 12 Leg Drives (`/Lab/ROSpug/Physics/{lf,lb,rf,rb}_{joint,thigh,calf}`):**
  - `drive:angular:physics:stiffness = 0.1571` *(USD units are `N·m/deg`; `0.1571 × 180/π = 9.0 N·m/rad`)*
  - `drive:angular:physics:damping = 0.0140` *(USD units are `N·m·s/deg`; `0.0140 × 180/π = 0.8 N·m·s/rad`)*
  - `drive:angular:physics:maxForce = 2.94` (`N·m`)
  - `physxJoint:armature = 0.01`, `physxJoint:jointFriction = 0.05`

## Required Isaac Sim ROS 2 Bridges (OmniGraphs)

When pressing **Play** in Isaac Sim 6.0, the scene publishes/subscribes to:

- `/clock` (`ROS_Clock` OmniGraph via `IsaacReadSimulationTime`)
- `/odom`, `/tf` (`odom -> base_link`), `/tf_static` (`base_link -> sim_lidar`) via `ROS_Odom`
- `/imu` (`120 Hz` sim-time IMU), `/joint_states` (12-DOF measured joints)
- `/scan_rplidar` (360° RTX RPLIDAR S2E laser scan in `sim_lidar` frame)
- `/joint_command` subscriber (`ROS_Control` driving 12-DOF joint targets at `120 Hz`)

## USD Asset Audit

The robot USD is referenced via a portable relative path (`./assets/pug_v5_ros.usd`), while warehouse props, shaders, and the Slamtec `RPLIDAR_S2E` model stream from NVIDIA's public Isaac Sim 6.0 S3 asset bucket (`~528 MB`).

Run [../scripts/usd_asset_audit.py](../scripts/usd_asset_audit.py) with Isaac Sim's OpenUSD Python to verify zero broken or machine-local asset references, or download cloud assets locally for offline runs:

```bash
# Audit relative & cloud USD references
~/isaacsim/env_isaaclab/bin/python scripts/usd_asset_audit.py --audit --check-urls

# Download S3 dependencies under scenes/assets/nvidia_6_0/ (gitignored) & relink locally
~/isaacsim/env_isaaclab/bin/python scripts/usd_asset_audit.py --localize-cloud --audit
```

