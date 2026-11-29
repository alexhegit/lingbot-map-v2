#!/bin/sh
set -eu

usage() {
  cat >&2 <<'EOF'
Usage: launch.sh --source-root PATH --inductor-cache PATH --triton-cache PATH \
  --model-dir PATH --images PATH --output PATH --gpu PHYSICAL_INDEX [--verify-only]

The cache paths are mandatory immutable lower trees; no host path is guessed.
The output path must not exist. The launch always uses --attention-backend vllm.
EOF
  exit 2
}

SOURCE_ROOT=
INDUCTOR_CACHE=
TRITON_CACHE=
MODEL_DIR=
IMAGES=
OUTPUT=
GPU=
VERIFY_ONLY=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --source-root) [ "$#" -ge 2 ] || usage; SOURCE_ROOT=$2; shift 2 ;;
    --inductor-cache) [ "$#" -ge 2 ] || usage; INDUCTOR_CACHE=$2; shift 2 ;;
    --triton-cache) [ "$#" -ge 2 ] || usage; TRITON_CACHE=$2; shift 2 ;;
    --model-dir) [ "$#" -ge 2 ] || usage; MODEL_DIR=$2; shift 2 ;;
    --images) [ "$#" -ge 2 ] || usage; IMAGES=$2; shift 2 ;;
    --output) [ "$#" -ge 2 ] || usage; OUTPUT=$2; shift 2 ;;
    --gpu) [ "$#" -ge 2 ] || usage; GPU=$2; shift 2 ;;
    --verify-only) VERIFY_ONLY=1; shift ;;
    *) usage ;;
  esac
done

[ -n "$SOURCE_ROOT" ] && [ -n "$INDUCTOR_CACHE" ] && [ -n "$TRITON_CACHE" ] || usage
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
SOURCE_ROOT=$(realpath "$SOURCE_ROOT")
INDUCTOR_CACHE=$(realpath "$INDUCTOR_CACHE")
TRITON_CACHE=$(realpath "$TRITON_CACHE")
SOURCE_DEPLOY=$(realpath "$SOURCE_ROOT/deploy/mi210")
[ "$SCRIPT_DIR" = "$SOURCE_DEPLOY" ] || {
  echo 'executing deployment wrapper must belong to --source-root' >&2
  exit 1
}
RUN_UID=$(id -u)
[ "$RUN_UID" -ne 0 ] || { echo 'deployment launcher refuses root callers' >&2; exit 1; }

SCRATCH=$(mktemp -d "${TMPDIR:-/tmp}/lingbot-mi210.XXXXXX")
trap 'rm -rf "$SCRATCH"' EXIT HUP INT TERM
/usr/bin/python3 "$SCRIPT_DIR/verify_artifacts.py" \
  --source-root "$SOURCE_ROOT" \
  --inductor-cache "$INDUCTOR_CACHE" \
  --triton-cache "$TRITON_CACHE" \
  --snapshot-root "$SCRATCH/artifacts" \
  --validated-manifest-out "$SCRATCH/runtime-manifest.json"
[ "$VERIFY_ONLY" -eq 0 ] || exit 0

manifest_value() {
  /usr/bin/python3 - "$SCRATCH/runtime-manifest.json" "$1" <<'PY'
import json
import sys

value = json.loads(open(sys.argv[1]).read())
for key in sys.argv[2].split("."):
    value = value[key]
print(value)
PY
}
IMAGE=$(manifest_value image.reference)
EXPECTED_TORCH=$(manifest_value runtime.torch)
EXPECTED_HIP=$(manifest_value runtime.hip)
EXPECTED_NUMPY=$(manifest_value runtime.numpy)
EXPECTED_VLLM=$(manifest_value runtime.vllm)
EXPECTED_GPU_COUNT=$(manifest_value gpu.count)
EXPECTED_GPU_ARCH=$(manifest_value gpu.architecture)
EXPECTED_BACKEND=$(manifest_value attention_backend)

[ -n "$MODEL_DIR" ] && [ -n "$IMAGES" ] && [ -n "$OUTPUT" ] && [ -n "$GPU" ] || usage
MODEL_DIR=$(realpath "$MODEL_DIR")
IMAGES=$(realpath "$IMAGES")
[ -f "$MODEL_DIR/model_weights.pt" ] || { echo 'missing model_weights.pt' >&2; exit 1; }
[ -f "$MODEL_DIR/config.json" ] || { echo 'missing config.json' >&2; exit 1; }
[ -d "$IMAGES" ] || { echo 'images must be a directory' >&2; exit 1; }
[ ! -e "$OUTPUT" ] || { echo 'output must not exist' >&2; exit 1; }
OUTPUT_PARENT=$(realpath "$(dirname -- "$OUTPUT")")
OUTPUT_NAME=$(basename -- "$OUTPUT")
case "$OUTPUT_NAME" in ''|.|..) echo 'invalid output name' >&2; exit 1 ;; esac
OUTPUT_STAGING=$(mktemp -d "$OUTPUT_PARENT/.lingbot-$OUTPUT_NAME.XXXXXX")
trap 'rm -rf "$SCRATCH" "$OUTPUT_STAGING"' EXIT HUP INT TERM

mv "$SCRATCH/artifacts/source" "$SCRATCH/source"
mv "$SCRATCH/artifacts/inductor" "$SCRATCH/inductor"
mv "$SCRATCH/artifacts/triton" "$SCRATCH/triton"
rmdir "$SCRATCH/artifacts"

KFD_GID=$(stat -c '%g' /dev/kfd)
case "$GPU" in *[!0-9]*|'') echo 'gpu must be a physical ROCm index' >&2; exit 1 ;; esac
GPU_BUS=$(rocm-smi --showbus --json | /usr/bin/python3 -c '
import json, sys
row = json.load(sys.stdin).get(f"card{sys.argv[1]}")
if not row or "PCI Bus" not in row:
    raise SystemExit(f"physical ROCm GPU {sys.argv[1]} not found")
print(row["PCI Bus"].lower())
' "$GPU")
RENDER_NODE=$(/usr/bin/python3 -c '
import sys
from pathlib import Path
bus = sys.argv[1]
matches = [
    path for path in Path("/sys/class/drm").glob("renderD*")
    if (path / "device").resolve().name.lower() == bus
    and (path / "device/vendor").read_text().strip().lower() == "0x1002"
]
if len(matches) != 1:
    raise SystemExit(f"expected one AMD render node for {bus}, got {len(matches)}")
print(f"/dev/dri/{matches[0].name}")
' "$GPU_BUS")
[ -c "$RENDER_NODE" ] || { echo "missing render node: $RENDER_NODE" >&2; exit 1; }
DRI_GID=$(stat -c '%g' "$RENDER_NODE")

docker run --rm \
  --user "$RUN_UID:$(id -g)" \
  --read-only --security-opt no-new-privileges \
  --tmpfs /tmp:rw,nosuid,nodev,size=4g \
  --device=/dev/kfd --device="$RENDER_NODE" \
  --group-add "$KFD_GID" --group-add "$DRI_GID" \
  -e PYTHONPATH=/workspace \
  -e TORCHINDUCTOR_CACHE_DIR=/eval/cache-maxauto \
  -e TRITON_CACHE_DIR=/eval/triton-maxauto \
  -e EXPECTED_TORCH="$EXPECTED_TORCH" \
  -e EXPECTED_HIP="$EXPECTED_HIP" \
  -e EXPECTED_NUMPY="$EXPECTED_NUMPY" \
  -e EXPECTED_VLLM="$EXPECTED_VLLM" \
  -e EXPECTED_GPU_COUNT="$EXPECTED_GPU_COUNT" \
  -e EXPECTED_GPU_ARCH="$EXPECTED_GPU_ARCH" \
  -v "$SCRATCH/source:/workspace:ro" \
  -v "$MODEL_DIR:/model:ro" \
  -v "$IMAGES:/input:ro" \
  -v "$OUTPUT_STAGING:/output" \
  -v "$SCRATCH/inductor:/eval/cache-maxauto:ro" \
  -v "$SCRATCH/triton:/eval/triton-maxauto:ro" \
  -v "$SCRATCH/source/deploy/mi210/entrypoint.sh:/mi210-entrypoint.sh:ro" \
  --entrypoint /bin/sh \
  "$IMAGE" \
  /mi210-entrypoint.sh \
  python /workspace/infer.py \
    --checkpoint /model/model_weights.pt \
    --config /model/config.json \
    --images /input \
    --output "/output/$OUTPUT_NAME" \
    --attention-backend "$EXPECTED_BACKEND"

/usr/bin/python3 "$SCRATCH/source/deploy/mi210/publish_output.py" \
  --runtime-manifest "$SCRATCH/runtime-manifest.json" \
  "$OUTPUT_STAGING/$OUTPUT_NAME" "$OUTPUT"
