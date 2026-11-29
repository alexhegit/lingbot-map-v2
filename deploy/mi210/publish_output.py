#!/usr/bin/env python3
"""Validate and atomically publish deployment output without replacement."""

import argparse
import ctypes
import errno
import importlib.util
import os
import stat
from pathlib import Path
from uuid import uuid4

RENAME_NOREPLACE = 1


def _load_verifier():
    path = Path(__file__).resolve().parent / "verify_output.py"
    spec = importlib.util.spec_from_file_location("mi210_verified_output", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the verified output validator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.verify


def _rename_noreplace(directory_fd, source, target, output):
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise OSError(
            errno.ENOSYS,
            "renameat2 is required for fail-closed publication",
        )
    renameat2.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    renameat2.restype = ctypes.c_int
    if renameat2(
        directory_fd,
        os.fsencode(source),
        directory_fd,
        os.fsencode(target),
        RENAME_NOREPLACE,
    ):
        error = ctypes.get_errno()
        if error == errno.EEXIST:
            raise FileExistsError(error, os.strerror(error), output)
        raise OSError(error, os.strerror(error), output)


def publish(source: Path, output: Path, runtime_manifest: Path) -> None:
    """Detach, validate and publish one real staging directory atomically."""
    source = Path(source)
    output = Path(output)
    try:
        source_mode = source.lstat().st_mode
    except OSError as error:
        raise FileNotFoundError(f"cannot inspect source: {error}") from error
    if not stat.S_ISDIR(source_mode) or source.is_symlink():
        raise ValueError("source must be a real directory")
    parent = output.parent.resolve(strict=True)
    if source.parent.parent.resolve(strict=True) != parent:
        raise ValueError("source staging directory must be inside output parent")
    if source.name != output.name or output.name in {"", ".", ".."}:
        raise ValueError("source and output names must match")

    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    directory_fd = os.open(parent, flags)
    source_fd = -1
    quarantine = f"{source.parent.name}/.validated-{uuid4().hex}"
    source_relative = f"{source.parent.name}/{source.name}"
    try:
        try:
            os.stat(output.name, dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), output)
        source_fd = os.open(source_relative, flags, dir_fd=directory_fd)
        opened = os.fstat(source_fd)
        current = os.stat(source_relative, dir_fd=directory_fd, follow_symlinks=False)
        if (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino):
            raise RuntimeError("source changed before validation")

        # Detach the container-visible name before inspecting any receipt bytes.
        _rename_noreplace(directory_fd, source_relative, quarantine, output)
        quarantined = parent / quarantine
        verify = _load_verifier()
        verify(quarantined, runtime_manifest)
        current = os.stat(quarantine, dir_fd=directory_fd, follow_symlinks=False)
        if (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino):
            raise RuntimeError("source changed during validation")
        _rename_noreplace(directory_fd, quarantine, output.name, output)
        os.fsync(directory_fd)
    finally:
        if source_fd >= 0:
            os.close(source_fd)
        os.close(directory_fd)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-manifest", type=Path, required=True)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    publish(args.source, args.output, args.runtime_manifest)


if __name__ == "__main__":
    main()
