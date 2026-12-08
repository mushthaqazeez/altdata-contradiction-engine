"""Atomic Pydantic V2 TypeAdapter JSON read/write helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence, TypeVar

from pydantic import TypeAdapter

T = TypeVar("T")


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Write bytes to a sibling .tmp file and atomically swap into place via os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp_path, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def write_model_atomic(path: Path, model: T, model_type: type[T] | None = None) -> None:
    """Serialize a single Pydantic model atomically to JSON."""
    target_type = model_type if model_type is not None else type(model)
    adapter = TypeAdapter(target_type)
    _atomic_write_bytes(path, adapter.dump_json(model, indent=2))


def read_model(path: Path, model_type: type[T]) -> T:
    """Read and validate a single Pydantic model from JSON."""
    adapter = TypeAdapter(model_type)
    return adapter.validate_json(path.read_bytes())


def write_model_list_atomic(path: Path, models: Sequence[T], item_type: type[T]) -> None:
    """Serialize a sequence of Pydantic models atomically to a JSON array."""
    adapter = TypeAdapter(list[item_type])  # type: ignore[valid-type]
    _atomic_write_bytes(path, adapter.dump_json(list(models), indent=2))


def read_model_list(path: Path, item_type: type[T]) -> list[T]:
    """Read and validate a JSON array into a list of Pydantic models."""
    adapter = TypeAdapter(list[item_type])  # type: ignore[valid-type]
    return adapter.validate_json(path.read_bytes())
