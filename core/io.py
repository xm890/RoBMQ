"""Atomic file I/O, SHA-256 digests, verified safetensors writes, and workspace locks."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

import torch

INDEX_FILE = "model.safetensors.index.json"


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path | str, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_suffix(target.suffix + ".tmp")
    pending.write_text(
        json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    pending.replace(target)


def digest_file(path: Path | str, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as src:
        for block in iter(lambda: src.read(chunk_bytes), b""):
            h.update(block)
    return h.hexdigest()


def write_safetensors_verified(
    path: Path | str,
    tensors: dict[str, torch.Tensor],
    metadata: dict[str, str] | None = None,
) -> int:
    """Atomically write a safetensors shard and verify exact byte-for-byte readback."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    save_file(tensors, str(tmp), metadata=metadata or {"format": "pt"})
    with safe_open(str(tmp), framework="pt", device="cpu") as check:
        if set(check.keys()) != set(tensors):
            raise RuntimeError(f"Tensor inventory mismatch in written shard: {tmp}")
        for key, expected in tensors.items():
            actual = check.get_tensor(key)
            if not torch.equal(
                actual.reshape(-1).view(torch.uint8),
                expected.reshape(-1).view(torch.uint8),
            ):
                raise RuntimeError(f"Byte-level readback mismatch for tensor: {key}")
    tmp.replace(target)
    return target.stat().st_size


@contextmanager
def file_lock(lock_path: Path | str) -> Iterator[None]:
    """Exclusive non-blocking flock guard protecting a run directory."""
    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise RuntimeError(f"Workspace is locked by another process: {path}") from exc
    try:
        yield
    finally:
        try:
            fcntl.flock(handle, fcntl.LOCK_UN)
        finally:
            handle.close()


class RecipeGuard:
    """Persists and verifies input/setting SHA-256 signatures for safe resumability."""

    def __init__(self, work_dir: Path, signature: dict[str, Any]) -> None:
        self.work_dir = work_dir
        self.recipe_path = work_dir / "recipe.json"
        self.signature = signature

    def verify_before_write(self) -> None:
        if self.recipe_path.is_file():
            existing = read_json(self.recipe_path)
            if existing != self.signature:
                raise ValueError(
                    f"Input or configuration drift detected against {self.recipe_path}; "
                    "choose a fresh work directory."
                )
        elif self.work_dir.exists() and any(c.name != "run.lock" for c in self.work_dir.iterdir()):
            raise FileExistsError(
                f"Work directory is non-empty and lacks recipe.json: {self.work_dir}"
            )

    def commit(self) -> None:
        self.verify_before_write()
        write_json(self.recipe_path, self.signature)
