#!/usr/bin/env python3
"""Verify TensorRT vs TorchScript (and optional ONNX Runtime) parity & latency.

Run with the Python interpreter that has TensorRT installed (typically `/usr/bin/python3`):
  /usr/bin/python3 scripts/benchmark_trt.py
  /usr/bin/python3 scripts/benchmark_trt.py --iters 2000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rospug_sim.cpg_core import load_policy_runner


BENCH_SPECS = {
    "stage1_scratch_omni": {
        "pt": REPO_ROOT / "policies/stage1_scratch_omni/policy.pt",
        "onnx": REPO_ROOT / "policies/stage1_scratch_omni/policy.onnx",
        "engine": REPO_ROOT / "policies/stage1_scratch_omni/policy.engine",
        "obs_dim": 60,
    },
    "stage1_rear_swing": {
        "pt": REPO_ROOT / "policies/stage1_rear_swing/policy.pt",
        "onnx": REPO_ROOT / "policies/stage1_rear_swing/policy.onnx",
        "engine": REPO_ROOT / "policies/stage1_rear_swing/policy.engine",
        "obs_dim": 60,
    },
    "stage2b_nav": {
        "pt": REPO_ROOT / "policies/stage2b_nav/highlevel_nav_policy.pt",
        "onnx": REPO_ROOT / "policies/stage2b_nav/highlevel_nav_policy.onnx",
        "engine": REPO_ROOT / "policies/stage2b_nav/highlevel_nav_policy.engine",
        "obs_dim": 48,
    },
}

PARITY_THRESHOLDS = {
    "fp32": 1e-4,
    "tf32": 1e-3,
    "fp16": 5e-3,
}


def _time_runner(fn, samples: np.ndarray, warmup: int, iters: int) -> dict[str, float]:
    n = samples.shape[0]
    for i in range(warmup):
        fn(samples[i % n : (i % n) + 1])

    lat_ms = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        obs = samples[i % n : (i % n) + 1]
        t0 = time.perf_counter()
        fn(obs)
        lat_ms[i] = (time.perf_counter() - t0) * 1000.0

    return {
        "mean": float(np.mean(lat_ms)),
        "p50": float(np.percentile(lat_ms, 50)),
        "p95": float(np.percentile(lat_ms, 95)),
        "p99": float(np.percentile(lat_ms, 99)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark TensorRT engines vs TorchScript/ONNX")
    parser.add_argument(
        "--policy",
        choices=["all", *BENCH_SPECS.keys()],
        default="all",
        help="Target policy to benchmark (default: all)",
    )
    parser.add_argument("--samples", type=int, default=100, help="Number of observations for parity test")
    parser.add_argument("--warmup", type=int, default=50, help="Warmup iterations per backend")
    parser.add_argument("--iters", type=int, default=1000, help="Timed iterations per backend")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rng = np.random.default_rng(42)
    targets = list(BENCH_SPECS.keys()) if args.policy == "all" else [args.policy]

    try:
        import onnxruntime  # noqa: F401

        has_ort = True
    except ImportError:
        has_ort = False

    overall_ok = True
    print(f"Benchmarking TensorRT parity & latency | Python: {sys.executable} | iters={args.iters}")
    print("-" * 88)

    for key in targets:
        spec = BENCH_SPECS[key]
        samples = rng.normal(loc=0.0, scale=0.8, size=(args.samples, spec["obs_dim"])).astype(np.float32)
        # Also include an all-zeros idle observation row
        samples[0].fill(0.0)

        torch_fn, torch_desc = load_policy_runner(pt_path=spec["pt"], backend="torch")
        torch_outs = np.vstack([torch_fn(samples[i : i + 1]) for i in range(args.samples)])

        precision = "fp32"
        meta_path = Path(f"{spec['engine']}.meta.json")
        if meta_path.is_file():
            try:
                precision = json.loads(meta_path.read_text(encoding="utf-8")).get("precision", "fp32")
            except Exception:
                pass
        tol = PARITY_THRESHOLDS.get(precision, 1e-4)

        try:
            trt_fn, trt_desc = load_policy_runner(engine_path=spec["engine"], backend="tensorrt")
        except Exception as exc:
            print(f"[FAIL] {key}: could not load TensorRT engine ({exc})")
            overall_ok = False
            continue

        try:
            trt_outs = np.vstack([trt_fn(samples[i : i + 1]) for i in range(args.samples)])
            abs_diff = np.abs(trt_outs - torch_outs)
            max_err = float(np.max(abs_diff))
            mean_err = float(np.mean(abs_diff))
            parity_ok = max_err < tol
            if not parity_ok:
                overall_ok = False

            trt_stats = _time_runner(trt_fn, samples, args.warmup, args.iters)
            torch_stats = _time_runner(torch_fn, samples, args.warmup, args.iters)

            status = "PASS" if parity_ok else "FAIL"
            print(
                f"[{status}] {key} ({precision}, tol<{tol:.0e}): "
                f"max_abs_err={max_err:.3e} mean_abs_err={mean_err:.3e}"
            )
            print(
                f"       {trt_desc:34s} | mean={trt_stats['mean']:.4f} ms  "
                f"p50={trt_stats['p50']:.4f}  p95={trt_stats['p95']:.4f}  p99={trt_stats['p99']:.4f}"
            )
            print(
                f"       {torch_desc:34s} | mean={torch_stats['mean']:.4f} ms  "
                f"p50={torch_stats['p50']:.4f}  p95={torch_stats['p95']:.4f}  p99={torch_stats['p99']:.4f}"
            )

            if has_ort and spec["onnx"].is_file():
                onnx_fn, onnx_desc = load_policy_runner(onnx_path=spec["onnx"], backend="onnx")
                onnx_stats = _time_runner(onnx_fn, samples, args.warmup, args.iters)
                print(
                    f"       {onnx_desc:34s} | mean={onnx_stats['mean']:.4f} ms  "
                    f"p50={onnx_stats['p50']:.4f}  p95={onnx_stats['p95']:.4f}  p99={onnx_stats['p99']:.4f}"
                )
        finally:
            if hasattr(trt_fn, "close"):
                trt_fn.close()

        print("-" * 88)

    if not overall_ok:
        print("[ERROR] One or more TensorRT parity checks failed.", file=sys.stderr)
        return 1
    print("[OK] All TensorRT engines passed numerical parity checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

