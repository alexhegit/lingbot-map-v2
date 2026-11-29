#!/usr/bin/env python3
"""Fail-closed verifier for the qualified MI210 source, image and cache binding."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import NoReturn

HERE = Path(__file__).resolve().parent
DEFAULT_MANIFEST = HERE / "runtime-manifest.json"
DEFAULT_SCHEMA = HERE / "runtime-manifest.schema.json"


def fail(message) -> NoReturn:
    raise SystemExit(f"FAIL: {message}")


def validate_schema(value, schema, path="manifest"):
    """Validate the strict subset used by the checked-in runtime schema."""
    if "const" in schema and value != schema["const"]:
        fail(f"{path} must equal {schema['const']!r}")
    kind = schema.get("type")
    if kind == "object":
        if not isinstance(value, dict):
            fail(f"{path} must be an object")
        properties = schema.get("properties", {})
        required = set(schema.get("required", ()))
        if missing := required - value.keys():
            fail(f"{path} is missing {sorted(missing)}")
        if schema.get("additionalProperties") is False:
            if extra := value.keys() - properties.keys():
                fail(f"{path} has unsupported fields {sorted(extra)}")
        for name, child in properties.items():
            if name in value:
                validate_schema(value[name], child, f"{path}.{name}")
    elif kind == "string" and not isinstance(value, str):
        fail(f"{path} must be a string")
    elif kind == "integer" and (not isinstance(value, int) or isinstance(value, bool)):
        fail(f"{path} must be an integer")
    if "pattern" in schema and (
        not isinstance(value, str) or re.search(schema["pattern"], value) is None
    ):
        fail(f"{path} does not match its required pattern")


def validate_manifest(manifest):
    try:
        schema = json.loads(DEFAULT_SCHEMA.read_text())
    except (OSError, json.JSONDecodeError) as error:
        fail(f"invalid checked-in runtime schema: {error}")
    validate_schema(manifest, schema)
    reference_digest = manifest["image"]["reference"].rsplit("@", 1)[-1]
    if reference_digest != manifest["image"]["digest"]:
        fail("image reference and digest disagree")


def file_record(path, relative):
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            size += len(chunk)
            digest.update(chunk)
    return {"path": relative, "bytes": size, "sha256": digest.hexdigest()}


def aggregate(records):
    digest = hashlib.sha256()
    for record in records:
        digest.update(
            f"{record['path']}\0{record['bytes']}\0{record['sha256']}\n".encode()
        )
    return digest.hexdigest()


def tree_records(root, label):
    root = root.resolve(strict=True)
    if not root.is_dir():
        fail(f"{label} cache is not a directory: {root}")
    entries = sorted(root.rglob("*"))
    if any(path.is_symlink() for path in entries):
        fail(f"{label} cache contains a symlink")
    return [
        file_record(path, f"{label}/{path.relative_to(root).as_posix()}")
        for path in entries
        if path.is_file()
    ]


def source_paths(root):
    root = root.resolve(strict=True)
    paths = []
    for directory in (root / "lingbot_map2", root / "benchmark"):
        paths.extend(directory.rglob("*.py"))
    paths.extend(
        root / name
        for name in ("infer.py", "demo.py", "download_model.py", "pyproject.toml")
    )
    paths.extend(
        path
        for path in (root / "deploy/mi210").iterdir()
        if path.name not in {"runtime-manifest.json", "runtime-manifest.schema.json"}
        and path.is_file()
    )
    unique = sorted(set(paths))
    if any(not path.is_file() or path.is_symlink() for path in unique):
        fail("source set contains a missing file or symlink")
    return unique


def source_records(root):
    root = root.resolve(strict=True)
    unique = source_paths(root)
    return [file_record(path, path.relative_to(root).as_posix()) for path in unique]


def _snapshot_tree(source, destination, label):
    source = source.resolve(strict=True)
    if not source.is_dir():
        fail(f"{label} cache is not a directory: {source}")
    destination.mkdir(parents=True)
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            fail(f"{label} cache contains a symlink")
        relative = path.relative_to(source)
        target = destination / relative
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)


def snapshot_artifacts(source_root, inductor_cache, triton_cache, destination):
    """Copy only approved source files and cache trees into a private snapshot."""
    source_root = source_root.resolve(strict=True)
    destination = destination.resolve()
    if destination.exists():
        fail(f"snapshot destination already exists: {destination}")
    snapshot_source = destination / "source"
    snapshot_source.mkdir(parents=True)
    for path in source_paths(source_root):
        target = snapshot_source / path.relative_to(source_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    _snapshot_tree(inductor_cache, destination / "inductor", "inductor")
    _snapshot_tree(triton_cache, destination / "triton", "triton")


def verify_image(reference):
    try:
        result = subprocess.run(
            [
                "docker",
                "image",
                "inspect",
                reference,
                "--format",
                "{{json .RepoDigests}}",
            ],
            check=True,
            text=True,
            capture_output=True,
        )
        digests = json.loads(result.stdout)
    except (
        FileNotFoundError,
        subprocess.CalledProcessError,
        json.JSONDecodeError,
    ) as error:
        fail(f"cannot inspect pinned image: {error}")
    if reference not in digests:
        fail(f"local image does not expose pinned digest: {reference}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--inductor-cache", type=Path, required=True)
    parser.add_argument("--triton-cache", type=Path, required=True)
    parser.add_argument("--snapshot-root", type=Path)
    parser.add_argument("--validated-manifest-out", type=Path)
    parser.add_argument("--skip-image", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    try:
        manifest = json.loads(args.manifest.read_text())
    except (OSError, json.JSONDecodeError) as error:
        fail(f"invalid manifest: {error}")
    validate_manifest(manifest)
    if args.validated_manifest_out is not None:
        try:
            with args.validated_manifest_out.open("x") as stream:
                json.dump(manifest, stream, indent=2, sort_keys=True)
                stream.write("\n")
        except OSError as error:
            fail(f"cannot create private validated manifest: {error}")

    if args.snapshot_root is not None:
        snapshot_artifacts(
            args.source_root,
            args.inductor_cache,
            args.triton_cache,
            args.snapshot_root,
        )
        args.source_root = args.snapshot_root / "source"
        args.inductor_cache = args.snapshot_root / "inductor"
        args.triton_cache = args.snapshot_root / "triton"

    source = source_records(args.source_root)
    actual_source = aggregate(source)
    if actual_source != manifest["source"]["aggregate_sha256"]:
        fail(f"source aggregate mismatch: {actual_source}")

    cache = sorted(
        tree_records(args.inductor_cache, "inductor")
        + tree_records(args.triton_cache, "triton"),
        key=lambda record: record["path"],
    )
    expected = manifest["compile_cache"]
    actual = {
        "schema": 2,
        "files": len(cache),
        "bytes": sum(record["bytes"] for record in cache),
        "aggregate_sha256": aggregate(cache),
    }
    if actual != expected:
        fail(f"compile cache mismatch: expected {expected}, got {actual}")

    if not args.skip_image:
        verify_image(manifest["image"]["reference"])
    print(
        f"OK: source/image/cache bound; {actual['files']} files, "
        f"{actual['bytes']} bytes, {actual['aggregate_sha256']}"
    )


if __name__ == "__main__":
    main()
