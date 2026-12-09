# MI300X priority freeze

This experiment pins the MI300X application kernel that reached 47.78–47.89 FPS on the original Courthouse and University runs. It inherits the model from commit `4bbeee1` and uses the BF16 backbone, original encoder stride, one-frame lookahead, and the 512×288 input with a 64-frame sliding window.

`run.py` builds the paged-attention specialization in a new Triton cache. The validated configuration uses an isolated copy of the reference Inductor cache. It locates the cache entry by the hashes of the kernel the application loaded. The materializer checks the reference ISA, then emits `s_setprio 1` after the last QK MFMA and `s_setprio 0` after the last PV MFMA. The verifier checks both the normalized instructions and the executable ELF `.text` section against the fingerprints in `reference-code.json`. The test also checks gfx942, 16 KiB LDS, and zero private scratch. Each full replay verifies the assembly and HSACO digests of its live kernel against the new build manifest.

### Compiler selection

The validated route supplies the DOPi Inductor snapshot listed in [VALIDATION.md](VALIDATION.md). It preserves the model's numerical behavior while the script creates a separate Triton cache and compiles the paged-attention specialization. The reference Inductor snapshot can restore model-kernel bundles through PyTorch's compiler cache mechanism.

A diagnostic route starts both caches empty and checks the actual outputs. That route reproduced the priority code but produced depth drift and is recorded as a rejected validation. Use the reference snapshot for the passing frozen baseline.

## Reproduce

Run on MI300X with the model dependencies, PyTorch `2.10.0+rocm7.0`, Triton `3.6.0`, and the ROCm HIP compiler and LLVM utilities available. The historical DOPi validation uses ROCm installed under `/opt/rocm`.

The checkpoint directory contains `model_weights.pt` and `config.json`. The input root contains the exact 286-frame Courthouse and 324-frame University sequences in directories named `courthouse` and `university`. The reference directory contains `target40-integrated-courthouse-0.npz` and `target40-integrated-university-0.npz` with the recorded depth snapshots.

From the repository root, using the intended ROCm Python environment:

```bash
python experiments/mi300x_priority/run.py \
  --output /path/to/new-validation-directory \
  --checkpoint-dir /path/to/checkpoints/base-streaming \
  --input-root /path/to/lingbot-mi300x-inputs \
  --depth-reference-dir /path/to/depth-references \
  --reference-inductor-cache /path/to/unpacked-inductor
```

Supply `--include-dir` once per additional C or Python development-header directory if the environment needs it. `--hipcc` and `--objcopy` select tools from a different ROCm installation. Each invocation creates a new output directory. The reference route starts with an empty Triton cache and makes its own local Inductor copy. The generated cache is specific to the build directory.

```bash
python experiments/mi300x_priority/priority.py \
  --cache /path/to/new-validation-directory/triton \
  --manifest /path/to/new-validation-directory/priority-code.json
```

The runner replays each complete sequence twice. It computes FPS and P95 from frame index 80 onward and requires at least 47 FPS in every run. It compares the recorded depth samples against the earlier references and reports the known outlier pixels. The historical regression check allows zero sampled pixels above 1% relative depth error. The output includes the build manifest, per-run timing and depth data, and `validation.json`.
