#!/bin/sh
set -eu

: "${EXPECTED_TORCH:?missing EXPECTED_TORCH}"
: "${EXPECTED_HIP:?missing EXPECTED_HIP}"
: "${EXPECTED_NUMPY:?missing EXPECTED_NUMPY}"
: "${EXPECTED_VLLM:?missing EXPECTED_VLLM}"
: "${EXPECTED_GPU_COUNT:?missing EXPECTED_GPU_COUNT}"
: "${EXPECTED_GPU_ARCH:?missing EXPECTED_GPU_ARCH}"

python - <<'PY'
import importlib.metadata
import os
import numpy
import torch

expected_torch = os.environ["EXPECTED_TORCH"]
expected_hip = os.environ["EXPECTED_HIP"]
expected_numpy = os.environ["EXPECTED_NUMPY"]
expected_vllm = os.environ["EXPECTED_VLLM"]
expected_gpu_count = int(os.environ["EXPECTED_GPU_COUNT"])
expected_gpu_arch = os.environ["EXPECTED_GPU_ARCH"]
if torch.__version__ != expected_torch:
    raise SystemExit(f"torch mismatch: expected {expected_torch}, got {torch.__version__}")
if torch.version.hip != expected_hip:
    raise SystemExit(f"HIP mismatch: expected {expected_hip}, got {torch.version.hip}")
if numpy.__version__ != expected_numpy:
    raise SystemExit(f"NumPy mismatch: expected {expected_numpy}, got {numpy.__version__}")
actual_vllm = importlib.metadata.version("vllm")
if actual_vllm != expected_vllm:
    raise SystemExit(f"vLLM mismatch: expected {expected_vllm}, got {actual_vllm}")
if torch.cuda.device_count() != expected_gpu_count:
    raise SystemExit(
        f"exactly {expected_gpu_count} visible GPU required, "
        f"got {torch.cuda.device_count()}"
    )
arch = torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0]
if arch != expected_gpu_arch:
    raise SystemExit(f"{expected_gpu_arch} required, got {arch}")
PY

[ "$#" -gt 0 ] || { echo 'no launch command supplied' >&2; exit 2; }
exec "$@"
