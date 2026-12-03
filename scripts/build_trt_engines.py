#!/usr/bin/env python3
"""Build static batch-1 TensorRT (.engine) files for all bundled ROSpug ONNX policies.

Must be run in a Python environment that has `tensorrt` and `cuda-python`
installed (on Ubuntu 24.04 + ROS 2 Jazzy, use `/usr/bin/python3`):

  /usr/bin/python3 scripts/build_trt_engines.py
  /usr/bin/python3 scripts/build_trt_engines.py --fp16 --force
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

POLICY_SPECS = {
    "stage1_scratch_omni": ("policies/stage1_scratch_omni/policy.onnx", (1, 60)),
    "stage1_rear_swing": ("policies/stage1_rear_swing/policy.onnx", (1, 60)),
    "stage2b_nav": ("policies/stage2b_nav/highlevel_nav_policy.onnx", (1, 48)),
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _query_gpu_info(cudart) -> tuple[str, str]:
    err, count = cudart.cudaGetDeviceCount()
    if int(err) != 0 or count <= 0:
        raise RuntimeError(f"No CUDA GPU available (err={err}, count={count}).")
    err, props = cudart.cudaGetDeviceProperties(0)
    if int(err) != 0:
        raise RuntimeError(f"cudaGetDeviceProperties(0) failed (err={err}).")
    raw_name = props.name
    if isinstance(raw_name, bytes):
        gpu_name = raw_name.decode("utf-8", errors="ignore").split("\x00", 1)[0].strip()
    else:
        gpu_name = str(raw_name).split("\x00", 1)[0].strip()
    cc = f"{int(props.major)}.{int(props.minor)}"
    return gpu_name, cc


def _meta_path_for(engine_path: Path) -> Path:
    return Path(f"{engine_path}.meta.json")


def _build_one(
    policy_key: str,
    onnx_rel: str,
    expected_in_shape: tuple[int, int],
    precision: str,
    workspace_mb: int,
    force: bool,
    verbose: bool,
    trt,
    gpu_name: str,
    compute_cap: str,
) -> None:
    onnx_path = REPO_ROOT / onnx_rel
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX file not found for '{policy_key}': {onnx_path}")

    data_path = Path(f"{onnx_path}.data")
    onnx_sha = _sha256(onnx_path)
    data_sha = _sha256(data_path) if data_path.is_file() else ""
    engine_path = onnx_path.with_suffix(".engine")
    meta_path = _meta_path_for(engine_path)

    if not force and engine_path.is_file() and meta_path.is_file():
        try:
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                existing.get("gpu_name") == gpu_name
                and existing.get("compute_cap") == compute_cap
                and existing.get("trt_version") == str(trt.__version__)
                and existing.get("precision") == precision
                and existing.get("onnx_sha256") == onnx_sha
                and existing.get("onnx_data_sha256", "") == data_sha
            ):
                print(
                    f"[SKIP] {policy_key}: {engine_path.relative_to(REPO_ROOT)} "
                    f"matches {gpu_name} (sm_{compute_cap.replace('.', '')}, TRT {trt.__version__}, {precision})"
                )
                return
        except Exception:
            pass

    severity = trt.Logger.VERBOSE if verbose else trt.Logger.WARNING
    logger = trt.Logger(severity)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)

    # parse_from_file() resolves sibling .onnx.data external weights relative to onnx_path
    t0 = time.perf_counter()
    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"Failed to parse ONNX '{onnx_path}':\n" + "\n".join(errors))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_mb) * 1024 * 1024)

    if hasattr(trt.BuilderFlag, "TF32"):
        if precision == "tf32":
            config.set_flag(trt.BuilderFlag.TF32)
        else:
            config.clear_flag(trt.BuilderFlag.TF32)
    if precision == "fp16":
        if not builder.platform_has_fast_fp16:
            print(f"[WARN] Platform reports no fast FP16 for {policy_key}; enabling FP16 flag anyway.")
        config.set_flag(trt.BuilderFlag.FP16)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT failed to build serialized network for '{onnx_path}'.")

    tmp_engine = Path(f"{engine_path}.tmp.{os.getpid()}")
    tmp_engine.write_bytes(bytes(serialized))
    os.replace(tmp_engine, engine_path)

    io_summary = {
        "inputs": [
            {
                "name": network.get_input(i).name,
                "shape": [int(d) for d in network.get_input(i).shape],
                "dtype": str(network.get_input(i).dtype),
            }
            for i in range(network.num_inputs)
        ],
        "outputs": [
            {
                "name": network.get_output(i).name,
                "shape": [int(d) for d in network.get_output(i).shape],
                "dtype": str(network.get_output(i).dtype),
            }
            for i in range(network.num_outputs)
        ],
    }
    if io_summary["inputs"] and tuple(io_summary["inputs"][0]["shape"]) != expected_in_shape:
        raise RuntimeError(
            f"Unexpected input shape for {policy_key}: {io_summary['inputs'][0]['shape']} != {list(expected_in_shape)}"
        )

    elapsed_s = time.perf_counter() - t0
    meta = {
        "policy": policy_key,
        "onnx": str(onnx_path.relative_to(REPO_ROOT)),
        "engine": str(engine_path.relative_to(REPO_ROOT)),
        "gpu_name": gpu_name,
        "compute_cap": compute_cap,
        "trt_version": str(trt.__version__),
        "precision": precision,
        "workspace_mb": int(workspace_mb),
        "onnx_sha256": onnx_sha,
        "onnx_data_sha256": data_sha,
        "io": io_summary,
        "engine_bytes": engine_path.stat().st_size,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(
        f"[OK] {policy_key}: built {engine_path.relative_to(REPO_ROOT)} "
        f"({engine_path.stat().st_size / 1024.0:.1f} KiB, {precision}, {elapsed_s:.2f}s)"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build TensorRT .engine files for bundled ROSpug ONNX policies")
    parser.add_argument(
        "--policy",
        choices=["all", *POLICY_SPECS.keys()],
        default="all",
        help="Target policy to build (default: all)",
    )
    prec = parser.add_mutually_exclusive_group()
    prec.add_argument("--fp16", action="store_true", help="Enable FP16 precision (default: strict FP32)")
    prec.add_argument("--tf32", action="store_true", help="Enable TF32 precision instead of strict FP32")
    parser.add_argument("--workspace-mb", type=int, default=512, help="TensorRT builder workspace limit in MiB")
    parser.add_argument("--force", action="store_true", help="Rebuild engines even if existing metadata matches")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose TensorRT builder logging")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        import tensorrt as trt  # type: ignore
    except ImportError as exc:
        print(
            f"[ERROR] Could not import 'tensorrt' in {sys.executable}: {exc}\n"
            "        If your shell has isaacsim-env active, run with system Python:\n"
            "        /usr/bin/python3 scripts/build_trt_engines.py",
            file=sys.stderr,
        )
        return 2

    try:
        from rospug_sim.cpg_core import _load_cudart

        cudart = _load_cudart()
        gpu_name, compute_cap = _query_gpu_info(cudart)
    except Exception as exc:
        print(f"[ERROR] Failed to initialize CUDA runtime / query GPU: {exc}", file=sys.stderr)
        return 2

    precision = "fp16" if args.fp16 else ("tf32" if args.tf32 else "fp32")
    targets = list(POLICY_SPECS.keys()) if args.policy == "all" else [args.policy]

    print(
        f"Building TensorRT engines | GPU: {gpu_name} (sm_{compute_cap.replace('.', '')}) | "
        f"TRT: {trt.__version__} | Precision: {precision} | Python: {sys.executable}"
    )

    for key in targets:
        onnx_rel, expected_shape = POLICY_SPECS[key]
        _build_one(
            policy_key=key,
            onnx_rel=onnx_rel,
            expected_in_shape=expected_shape,
            precision=precision,
            workspace_mb=args.workspace_mb,
            force=args.force,
            verbose=args.verbose,
            trt=trt,
            gpu_name=gpu_name,
            compute_cap=compute_cap,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

