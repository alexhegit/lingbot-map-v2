# MI210 ROCm deployment (optional qualified candidate)

## Status and boundary

This route is **optional and experimental**. The stable full-stream **10 FPS gate was
rejected**: replicated median-equivalent throughput approached 10 FPS, but pooled
mean throughput did not, and retained latency spikes prevent a stable-10-FPS
claim. Do not describe this as the default ROCm path or as a production 10 FPS
result.

The accepted wording is **typical frames are near 10 FPS, but sustained stable
10 FPS did not pass**. In the replicated P5 qualification, H had
median/mean/p95/max latency `98.352/109.596/132.064/643.832 ms` and H2 had
`98.002/113.163/137.154/1005.028 ms`; the corresponding complete-stream mean
throughputs were `9.12` and `8.84 FPS`. The required warmup cost was `109.611 s`.
Both runs were finite, fully committed, and correctness-clean, so rejection is
specifically due to mean and tail latency rather than numerical failure.

`--attention-backend auto` remains the supported default: it resolves to **AITER
on ROCm** and **FlashInfer on CUDA**. This guide is only for the explicitly
selected `--attention-backend vllm` qualified candidate. Its project-owned
partitioned specialization is gated to physical `gfx90a`; all other architectures
use the upstream vLLM fallback rather than launching the MI210 kernel.

## Immutable binding

[`deploy/mi210/runtime-manifest.json`](../../deploy/mi210/runtime-manifest.json)
binds the candidate to all of the following:

- image `vllm/vllm-openai-rocm@sha256:3cb773d23f063afa86291ef75773cdd486154ddea94c213300f4ed7cc42b7af1`;
- PyTorch `2.13.0+rocm10.0.0` and HIP `7.15.26333`;
- exactly one visible `gfx90a` GPU;
- the complete approved executable source set applied to upstream base commit
  `603cbfb6ef8d18d35d900eea87df63a7adbfe1bc`;
- cache schema 2: 26,851 files, 865,823,410 bytes, aggregate SHA-256
  `9f3d45e0bea95bedb00199855cff7cec4dec0ce163b3603cf950b135ece4b3b4`;
- requested and resolved attention backend `vllm`.

The cache aggregate covers two trees, with `inductor/` and `triton/` prefixes,
using sorted `path\0decimal-size\0file-sha256\n` records. The cache embeds the
qualified container paths `/eval/cache-maxauto`, `/eval/triton-maxauto`, and
`/workspace`; the launcher preserves them.

No host cache location is asserted by this repository. You **must** supply both
immutable lower-tree paths. The launcher copies only the approved executable
source files and both cache trees into private snapshots, verifies the snapshots
actually mounted into the container, and mounts both verified cache snapshots
read-only. A cache miss therefore fails instead of creating unqualified code.

## Install choices

Install the backend that matches the runtime; do not install FlashInfer as an
unconditional ROCm dependency.

```bash
# CUDA default (after installing a compatible CUDA PyTorch):
pip install -e '.[cuda]'

# ROCm default (after installing a compatible ROCm PyTorch):
pip install -e '.[rocm-aiter]'

# Explicit ROCm vLLM when a qualified vLLM wheel index is configured:
pip install -e '.[rocm-vllm]'
```

The pinned-image route below already supplies its qualified ROCm vLLM runtime.
It requires Docker access to `/dev/kfd` and the selected AMD render node, and the
exact pinned image must be present locally.

## Verify without launching a GPU workload

```bash
deploy/mi210/launch.sh \
  --source-root /data/Repo/lingbot-map-v2 \
  --inductor-cache /path/to/immutable/cache-maxauto \
  --triton-cache /path/to/immutable/triton-maxauto \
  --verify-only
```

Verification is fail-closed for the image digest, source contents, cache file
set/content aggregate, byte count, and file count. Neither cache path has a
default.

## Launch the known local model layout

The local model artifact layout is
`/data/Models/lingbot-map-v2/base-streaming/{model_weights.pt,config.json}`.
Supply a physical ROCm GPU index. The wrapper resolves its PCI bus to exactly one
AMD render node and passes only `/dev/kfd` plus that node; it does not expose the
whole `/dev/dri` directory. The entrypoint must still observe exactly one
`gfx90a` GPU. The output path must not already exist. The container root
filesystem is read-only; writable locations are limited to a private output
staging directory and a private `/tmp` tmpfs. The launcher rejects a root caller,
binds its own path to the verified source root, derives runtime expectations from
the schema-validated manifest, and validates a complete receipt plus every NPZ
before publication. The verified immutable cache sources and output siblings are
never visible in-container. Publication uses Linux `renameat2(RENAME_NOREPLACE)`
relative to an opened parent-directory descriptor, so a concurrently created
target is rejected rather than replaced or used as a nesting directory.

```bash
deploy/mi210/launch.sh \
  --source-root /data/Repo/lingbot-map-v2 \
  --inductor-cache /path/to/immutable/cache-maxauto \
  --triton-cache /path/to/immutable/triton-maxauto \
  --model-dir /data/Models/lingbot-map-v2/base-streaming \
  --images /path/to/ordered/rgb \
  --output /path/to/new/output/run-001 \
  --gpu 2
```

The wrapper always launches `infer.py --attention-backend vllm`. The in-container
entrypoint independently rejects a Torch/HIP mismatch, more or fewer than one
visible GPU, or a non-`gfx90a` device before inference starts. Run manifests and
benchmark receipts record both requested/resolved backends and only the runtime
package versions applicable to that resolved backend; resume rejects any such
identity mismatch.

## Quality qualification boundary

The current official quality evidence is **KITTI odometry scene 04 only**:
271/271 input and GT frames, continuous raw IDs, and finite pose/intrinsics
arrays. The explicit-vLLM run measured ATE `0.4377976523 m`, translation RPE
`0.1587993106 m`, rotation RPE `0.0662885691°`, and AUC@3/5/15/30 of
`68.10077/80.82711/93.60722/96.80361%`. Its report deliberately records
`complete: false`, `evaluated_scenes: 1`, and `expected_scenes: 11`.

This is a partial regression baseline, not a KITTI dataset aggregate and not the
full seven-dataset protocol. The other KITTI scenes and the remaining official
datasets/references were unavailable during this qualification.
