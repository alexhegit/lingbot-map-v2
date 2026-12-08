"""Run Map v2 CLI with the experimental gfx942 HIP graph partition kernel."""

import argparse
import os
from pathlib import Path

from lingbot_map2.layers import rocm_paged_attention
from lingbot_map2.utils.cli import main as run_map2

from .backend import NativePagedAttention


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False, add_help=False
    )
    parser.add_argument("--native-library", required=True, type=Path)
    parser.add_argument(
        "--native-block-m", choices=(32, 64, 128, 256), type=int, default=64
    )
    parser.add_argument("--native-kv-tile", choices=(32, 64), type=int, default=32)
    parser.add_argument("--native-schedule", choices=range(10), type=int, default=0)
    args, argv = parser.parse_known_args()
    if "--hip-graph" not in argv:
        parser.error("the prototype runs in the --hip-graph path")
    os.environ["MAP2_NATIVE_HIP_LIBRARY"] = str(
        args.native_library.resolve(strict=True)
    )

    backend = NativePagedAttention
    if args.native_schedule in (6, 7, 8, 9):
        from .packed_v import PackedVAttention

        backend = PackedVAttention

    class SelectedNativeAttention(backend):
        def __init__(self, capacity, device):
            super().__init__(
                capacity,
                device,
                block_m=args.native_block_m,
                tile=args.native_kv_tile,
                schedule=args.native_schedule,
            )

    rocm_paged_attention.PagedAttention = SelectedNativeAttention
    run_map2(argv)


if __name__ == "__main__":
    main()
