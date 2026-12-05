from __future__ import annotations

import json
import os
import shutil
import time
from typing import Any
import torch


def atomic_persist_shard(
    payload: dict[str, Any],
    stage_dir: str,
    final_dir: str,
    filename: str,
) -> int:
    """
    Write shard to fast local staging disk first, copy to target `.tmp`,
    verify byte parity, and atomically rename to prevent half-written Drive files.
    """
    os.makedirs(stage_dir, exist_ok=True)
    os.makedirs(final_dir, exist_ok=True)
    stage_path = os.path.join(stage_dir, filename)
    tmp_dest = os.path.join(final_dir, filename + ".tmp")
    final_dest = os.path.join(final_dir, filename)

    cpu_payload = {
        k: v.detach().cpu().contiguous() if isinstance(v, torch.Tensor) else v
        for k, v in payload.items()
    }
    torch.save(cpu_payload, stage_path)
    expected_bytes = os.path.getsize(stage_path)

    same_dir = os.path.abspath(stage_dir) == os.path.abspath(final_dir)
    if same_dir:
        os.replace(stage_path, final_dest)
        return expected_bytes

    for attempt in range(3):
        try:
            shutil.copyfile(stage_path, tmp_dest)
            actual_bytes = os.path.getsize(tmp_dest)
            if actual_bytes != expected_bytes:
                raise IOError(f"Shard byte mismatch: stage={expected_bytes}, dest={actual_bytes}")
            os.replace(tmp_dest, final_dest)
            os.remove(stage_path)
            return expected_bytes
        except OSError as exc:
            print(f"[Warn] Persist failed for {final_dest} (attempt {attempt + 1}/3): {exc}")
            time.sleep(2.0 * (attempt + 1))

    raise RuntimeError(f"Failed to persist shard to {final_dest}; staged file kept at {stage_path}")


def update_manifest(base_dir: str, seq_len: int, pool_name: str, info: dict[str, Any]) -> str:
    os.makedirs(base_dir, exist_ok=True)
    manifest_path = os.path.join(base_dir, "manifest.json")
    manifest: dict[str, Any] = {}
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception:
            manifest = {}

    manifest["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest["seq_len"] = seq_len
    manifest.setdefault("pools", {})[pool_name] = info

    tmp_m = manifest_path + ".tmp"
    with open(tmp_m, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    os.replace(tmp_m, manifest_path)
    return manifest_path
