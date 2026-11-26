# Trained RL Policies & Actuation Models

[← Back to Main README](../README.md)

Bundled TorchScript (`.pt`), ONNX (`.onnx`), and training `env.yaml` checkpoints exported from Isaac Lab for closed-loop ROS 2 deployment.

## Bundled Checkpoints

| Directory / File | Stage | Obs → Action | Control Rate | Notes |
| :--- | :--- | :--- | :--- | :--- |
| [stage1_scratch_omni/](stage1_scratch_omni) | Stage 1 Locomotion | `60D` → `16D` PMTG logits | `20 Hz` PPO / `120 Hz` CPG | **Default** Stage 1 controller; matches the frozen policy used to train Stage 2B |
| [stage1_rear_swing/](stage1_rear_swing) | Stage 1 Locomotion | `60D` → `16D` PMTG logits | `20 Hz` PPO / `120 Hz` CPG | Higher rear calf swing envelope (`pmtg_calf_amp_max_rear = 0.75`) |
| [stage2b_nav/](stage2b_nav) | Stage 2B Navigation | `48D` → `3D` `[vx, vy, wz]` | `4 Hz` PPO / `10 Hz` safety | Evaluates 36-sector LiDAR clearances (`2.5 m`), IMU rp/gyro, and previous commands |
| [actuator_net.pt](actuator_net.pt) | Actuator MLP | `2D` `[q_err, dq]` → `τ` | `120 Hz` per-joint | Used only when `actuation_mode:=actuator_net` |

Each policy directory contains `policy.pt` / `highlevel_nav_policy.pt`, exported `.onnx` + `.onnx.data`, and `env.yaml` (loaded at startup by [../rospug_sim/cpg_core.py](../rospug_sim/cpg_core.py) to match training PMTG/CPG/navigation scales).

## Actuation & Inference Backends

- **Actuation Mode (`actuation_mode`):**
  - `position` *(default)*: Publishes 12D joint position targets on `/joint_command` for the USD PD drives (`stiffness=9.0 N·m/rad`, `damping=0.8 N·m·s/rad`).
  - `actuator_net`: Evaluates [actuator_net.pt](actuator_net.pt) and publishes effort torques clipped to `±2.94 N·m` (requires setting joint `stiffness=0, damping=0` in Isaac Sim USD).
- **Inference Backend (`backend`):**
  - `auto` *(default)*: Uses `onnxruntime` (`CPUExecutionProvider`) when installed, otherwise falls back to `torch.jit.load` (`~0.3 ms/step` on CPU).
  - Override explicitly with `backend:=torch` or `backend:=onnx` (`pip install onnxruntime`).

