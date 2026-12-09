"""Pin and verify the two priority instructions for the gfx942 application kernel."""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

REFERENCE = json.loads(Path(__file__).with_name("reference-code.json").read_text())
INSTRUCTION = re.compile(r"^\t(?:s_|v_|ds_|global_|buffer_|flat_)[^\n]+", re.M)
LOOP = "\n.LBB0_9:"
LOOP_END = "\n.LBB0_10:"
LAST_PV = "\tv_mfma_f32_32x32x8_bf16 v[2:17], v[44:45], v[56:57], v[2:17]\n"


def digest(code):
    return sha256(code).hexdigest()


def inspect_code(assembly, stage):
    fingerprint = digest("\n".join(INSTRUCTION.findall(assembly)).encode())
    if fingerprint != REFERENCE[stage]["isa_sha256"]:
        raise RuntimeError(f"Unexpected {stage} _partition ISA {fingerprint}")
    if not re.search(r"^\s*\.amdhsa_private_segment_fixed_size\s+0\b", assembly, re.M):
        raise RuntimeError("_partition has private scratch storage")
    if '"amdgcn-amd-amdhsa--gfx942"' not in assembly:
        raise RuntimeError("_partition does not target gfx942")
    return {"isa_sha256": fingerprint, "scratch_bytes": 0}


def add_priority(assembly):
    inspect_code(assembly, "vanilla")
    start, stop = assembly.index(LOOP), assembly.index(LOOP_END)
    loop = assembly[start:stop]
    mfma = list(re.finditer(r"^\tv_mfma_f32_32x32x8_bf16 [^\n]+\n", loop, re.M))
    if len(mfma) != 32 or mfma[-1][0] != LAST_PV or loop.count("\ts_nop 9\n") != 1:
        raise RuntimeError("Unexpected QK/PV loop boundaries")
    before = loop.index("\ts_nop 9\n")
    if not mfma[15].end() <= before < mfma[16].start():
        raise RuntimeError("The priority anchor is outside the QK-to-PV transition")
    loop = loop.replace("\ts_nop 9\n", "\ts_setprio 1\n\ts_nop 9\n")
    loop = loop.replace(LAST_PV, LAST_PV + "\ts_setprio 0\n")
    result = assembly[:start] + loop + assembly[stop:]
    inspect_code(result, "priority")
    return result


def verify_text(path, stage, objcopy):
    with TemporaryDirectory() as temp:
        section = Path(temp) / "text.bin"
        subprocess.run([objcopy, "--dump-section", f".text={section}", str(path), str(Path(temp) / "unused-copy.hsaco")], check=True)
        value = digest(section.read_bytes())
    if value != REFERENCE[stage]["text_sha256"]:
        raise RuntimeError(f"Executable {stage} _partition code mismatch {value}")
    return value


def materialize(cache, observed, manifest, objcopy):
    from triton.backends.amd.compiler import HIPBackend, llvm

    live = {(a["asm_sha256"], a["hsaco_sha256"]) for a in observed["loaded"]}
    if len(live) != 1:
        raise RuntimeError(f"Expected one live application specialization, got {len(live)}")
    paths = []
    for assembly in cache.rglob("_partition.amdgcn"):
        binary = assembly.with_suffix(".hsaco")
        if binary.is_file() and (digest(assembly.read_bytes()), digest(binary.read_bytes())) in live:
            paths.append((assembly, binary))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one cache entry for the live specialization, found {len(paths)}")
    assembly, binary = paths[0]
    group = json.loads((assembly.parent / "__grp___partition.json").read_text())["child_paths"]
    for file in (assembly, binary):
        if Path(group[file.name]).resolve() != file.resolve():
            raise RuntimeError(f"Triton manifest points outside the dedicated cache for {file.name}")
    meta = json.loads(assembly.with_suffix(".json").read_text())
    if [meta[k] for k in ("arch", "shared", "num_warps", "waves_per_eu")] != ["gfx942", 16384, 4, 3]:
        raise RuntimeError("Unexpected _partition specialization metadata")
    vanilla = live.pop()
    vanilla_text = verify_text(binary, "vanilla", objcopy)
    new_asm = add_priority(assembly.read_text())
    llvm.init_targets()
    obj = HIPBackend.make_hsaco(new_asm, meta, SimpleNamespace(arch="gfx942"))
    temporary = binary.with_suffix(".hsaco.new")
    temporary.write_bytes(obj)
    text_hash = verify_text(temporary, "priority", objcopy)
    new_source = assembly.with_suffix(".amdgcn.new")
    new_source.write_text(new_asm)
    # No application process is reading this newly created cache during materialization.
    temporary.replace(binary)
    new_source.replace(assembly)
    report = dict(
        cache_key=assembly.parent.name, cache_entry=str(assembly.parent.relative_to(cache)),
        vanilla=dict(asm_sha256=vanilla[0], hsaco_sha256=vanilla[1], text_sha256=vanilla_text),
        priority=dict(**inspect_code(new_asm, "priority"), lds_bytes=meta["shared"],
                      asm_sha256=digest(new_asm.encode()), hsaco_sha256=digest(obj), text_sha256=text_hash),
        toolchain=dict(arch=meta["arch"], triton=meta["triton_version"],
                       warps=meta["num_warps"], waves_per_eu=meta["waves_per_eu"]),
    )
    manifest.write_text(json.dumps(report, indent=2) + "\n")
    return report


def verify_cache(cache, manifest, objcopy):
    expected = json.loads(manifest.read_text())
    scope = cache.resolve()
    entry = (scope / expected["cache_entry"]).resolve()
    if not entry.is_relative_to(scope):
        raise RuntimeError("Cache entry resolves outside the designated build cache")
    assembly, binary = entry / "_partition.amdgcn", entry / "_partition.hsaco"
    source = assembly.read_text()
    code = expected["priority"]
    if digest(source.encode()) != code["asm_sha256"] or digest(binary.read_bytes()) != code["hsaco_sha256"]:
        raise RuntimeError("Priority cache bytes differ from the build manifest")
    observed = inspect_code(source, "priority")
    observed["text_sha256"] = verify_text(binary, "priority", objcopy)
    observed["hsaco_sha256"] = code["hsaco_sha256"]
    meta = json.loads((entry / "_partition.json").read_text())
    if meta["shared"] != 16384:
        raise RuntimeError("Unexpected priority LDS allocation")
    return dict(**observed, lds_bytes=meta["shared"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Verify the frozen gfx942 cache against a build manifest")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--objcopy", default="/opt/rocm/llvm/bin/llvm-objcopy")
    args = parser.parse_args()
    print(json.dumps(verify_cache(args.cache, args.manifest, args.objcopy), indent=2))
