from __future__ import annotations

import argparse
import json
import os
import shutil
from typing import TYPE_CHECKING, Any
import torch

from .config import TimeH2OConfig

if TYPE_CHECKING:
    from .timeh2o import TimeH2OModel

CONFIG_FILENAME = "config.json"
SAFETENSORS_FILENAME = "model.safetensors"

_DTYPE_MAP: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "float32": torch.float32,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
}

_DTYPE_NAME_MAP: dict[torch.dtype, str] = {
    torch.float32: "float32",
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
}


def clean_model_state_dict(
    state_dict: dict[str, torch.Tensor],
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Strip `_orig_mod.` compile wrappers and detach into contiguous CPU tensors for `safetensors`."""
    cleaned: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        kc = k.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
        t = v.detach().cpu()
        if dtype is not None and t.is_floating_point():
            t = t.to(dtype=dtype)
        cleaned[kc] = t.contiguous()
    return cleaned


def save_hf_bundle(
    model: "TimeH2OModel",
    save_directory: str,
    dtype: str | torch.dtype = "float32",
    extra_metadata: dict[str, Any] | None = None,
    stage_dir: str | None = None,
) -> str:
    """
    Save a self-contained HuggingFace-style model folder:
      `<save_directory>/config.json`
      `<save_directory>/model.safetensors`
    Uses atomic staging so Google Drive FUSE or network filesystems never see partial files.
    """
    from safetensors.torch import save_file

    target_dtype = _DTYPE_MAP[dtype] if isinstance(dtype, str) else dtype
    dtype_str = _DTYPE_NAME_MAP.get(target_dtype, "float32")
    tensors = clean_model_state_dict(model.state_dict(), dtype=target_dtype)
    num_params = sum(int(t.numel()) for t in tensors.values())

    hf_config: dict[str, Any] = {
        "architectures": ["TimeH2OModel"],
        "model_type": "timeh2o",
        "torch_dtype": dtype_str,
        **model.cfg.to_dict(),
        "patch_sizes": list(model.cfg.patch_sizes),
        "quantiles": list(model.cfg.quantiles),
        "tsfm_metadata": {
            "num_parameters": num_params,
            **(extra_metadata or {}),
        },
    }

    st_meta = {
        "format": "pt",
        "model_type": "timeh2o",
        "torch_dtype": dtype_str,
    }
    if extra_metadata:
        for mk, mv in extra_metadata.items():
            if mv is not None:
                st_meta[str(mk)] = str(mv)

    os.makedirs(save_directory, exist_ok=True)
    work_dir = stage_dir if stage_dir else os.path.join(save_directory, "_tmp_hf_stage")
    os.makedirs(work_dir, exist_ok=True)

    tmp_cfg = os.path.join(work_dir, CONFIG_FILENAME + ".tmp")
    tmp_st = os.path.join(work_dir, SAFETENSORS_FILENAME + ".tmp")
    with open(tmp_cfg, "w", encoding="utf-8") as f:
        json.dump(hf_config, f, indent=2, ensure_ascii=False)
    save_file(tensors, tmp_st, metadata=st_meta)

    dst_cfg = os.path.join(save_directory, CONFIG_FILENAME)
    dst_st = os.path.join(save_directory, SAFETENSORS_FILENAME)

    if os.path.abspath(work_dir) == os.path.abspath(save_directory):
        os.replace(tmp_cfg, dst_cfg)
        os.replace(tmp_st, dst_st)
    else:
        for src_tmp, final_dst in ((tmp_cfg, dst_cfg), (tmp_st, dst_st)):
            dst_swap = final_dst + ".tmp"
            shutil.copyfile(src_tmp, dst_swap)
            os.replace(dst_swap, final_dst)
            os.remove(src_tmp)
        if not stage_dir:
            shutil.rmtree(work_dir, ignore_errors=True)

    return save_directory


def resolve_model_artifact(path_or_dir: str) -> tuple[str, str]:
    """
    Resolve any supported model path into `(kind, resolved_path)`:
      - `("hf_dir", "<dir>")` when `<dir>/config.json` + `<dir>/model.safetensors` exist
      - `("pt_ckpt", "<file.pt>")` for legacy PyTorch training checkpoints
    Also auto-discovers `<run_dir>/hf_model`, `<run_dir>/adapter/hf_best`, `<run_dir>/adapter/ckpt_best.pt`, etc.
    """
    p = os.path.abspath(path_or_dir)
    if os.path.isfile(p):
        if p.endswith(".safetensors"):
            parent = os.path.dirname(p)
            if not os.path.exists(os.path.join(parent, CONFIG_FILENAME)):
                raise FileNotFoundError(f"Found {p}, but missing {CONFIG_FILENAME} in {parent}")
            return "hf_dir", parent
        return "pt_ckpt", p

    if os.path.isdir(p):
        # 1. Direct HF model folder
        if os.path.exists(os.path.join(p, CONFIG_FILENAME)) and os.path.exists(os.path.join(p, SAFETENSORS_FILENAME)):
            return "hf_dir", p
        # 2. Run root directory containing hf_model/ or phase subdirectories
        for sub in ("hf_model", os.path.join("adapter", "hf_best"), os.path.join("backbone", "hf_best")):
            cand = os.path.join(p, sub)
            if os.path.exists(os.path.join(cand, CONFIG_FILENAME)) and os.path.exists(os.path.join(cand, SAFETENSORS_FILENAME)):
                return "hf_dir", cand
        for sub_pt in (
            os.path.join("adapter", "ckpt_best.pt"),
            os.path.join("backbone", "ckpt_best.pt"),
            "ckpt_best.pt",
            "ckpt_latest.pt",
        ):
            cand_pt = os.path.join(p, sub_pt)
            if os.path.exists(cand_pt):
                return "pt_ckpt", cand_pt

    raise FileNotFoundError(
        f"Could not find `{CONFIG_FILENAME} + {SAFETENSORS_FILENAME}` or `ckpt_best.pt` at: {path_or_dir}"
    )


def load_state_and_config(
    path_or_dir: str,
    map_location: str | torch.device = "cpu",
) -> tuple[TimeH2OConfig, dict[str, torch.Tensor]]:
    """Load `(TimeH2OConfig, clean_fp32_or_native_state_dict)` from either an HF safetensors folder or a `.pt` ckpt."""
    kind, resolved = resolve_model_artifact(path_or_dir)
    if kind == "hf_dir":
        from safetensors.torch import load_file

        with open(os.path.join(resolved, CONFIG_FILENAME), "r", encoding="utf-8") as f:
            raw_cfg = json.load(f)
        cfg = TimeH2OConfig.from_dict(raw_cfg)
        dev_str = str(map_location) if not isinstance(map_location, str) else map_location
        # safetensors load_file expects device string like "cpu", "cuda", "cuda:0"
        state = load_file(os.path.join(resolved, SAFETENSORS_FILENAME), device="cpu")
        state = {k: v.to(device=map_location, dtype=torch.float32) if v.is_floating_point() else v.to(device=map_location) for k, v in state.items()}
        return cfg, state

    ckpt = torch.load(resolved, map_location=map_location, weights_only=False)
    cfg = TimeH2OConfig.from_dict(ckpt["model_config"])
    clean_state = {}
    for k, v in ckpt["model_state"].items():
        kc = k.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
        clean_state[kc] = v.float() if v.is_floating_point() else v
    return cfg, clean_state


def convert_checkpoint_to_hf(
    src_path: str,
    out_dir: str,
    dtype: str = "float32",
) -> str:
    """Convert any existing `.pt` checkpoint or run folder into a clean `config.json + model.safetensors` folder."""
    from .timeh2o import TimeH2OModel

    kind, resolved = resolve_model_artifact(src_path)
    extra_meta: dict[str, Any] = {"converted_from": os.path.basename(resolved)}
    if kind == "pt_ckpt":
        ckpt = torch.load(resolved, map_location="cpu", weights_only=False)
        extra_meta["step"] = ckpt.get("step")
        extra_meta["best_val_loss"] = ckpt.get("best_val_loss")
        tcfg = ckpt.get("train_config", {})
        if isinstance(tcfg, dict) and "phase" in tcfg:
            extra_meta["phase"] = tcfg["phase"]

    model = TimeH2OModel.from_pretrained(resolved, map_location="cpu")
    save_hf_bundle(model, out_dir, dtype=dtype, extra_metadata=extra_meta)
    st_mb = os.path.getsize(os.path.join(out_dir, SAFETENSORS_FILENAME)) / (1024 ** 2)
    print(f"[HF Export | OK] {resolved} -> {out_dir} ({CONFIG_FILENAME} + {SAFETENSORS_FILENAME}, {st_mb:.1f} MB, dtype={dtype})", flush=True)
    return out_dir


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export TimeH2O checkpoints into HuggingFace (config.json + model.safetensors) folders")
    p.add_argument("--src", type=str, default="", help="Path to ckpt_best.pt or a single run directory (e.g. .../small_l4)")
    p.add_argument("--out", type=str, default="", help="Output HF model folder (defaults to <run_dir>/hf_model)")
    p.add_argument("--runs-root", type=str, default="", help="Batch-convert every run folder inside a runs root (e.g. /content/drive/MyDrive/timeh2o_runs)")
    p.add_argument("--dtype", type=str, default="float32", choices=("float32", "fp32", "bfloat16", "bf16", "float16", "fp16"))
    args = p.parse_args(argv)

    if args.runs_root:
        root = os.path.abspath(args.runs_root)
        converted = 0
        for name in sorted(os.listdir(root)):
            rdir = os.path.join(root, name)
            if not os.path.isdir(rdir) or name.startswith("_") or name.startswith("."):
                continue
            try:
                out_d = os.path.join(rdir, "hf_model")
                convert_checkpoint_to_hf(rdir, out_d, dtype=args.dtype)
                converted += 1
            except FileNotFoundError:
                continue
        print(f"=== Batch export finished: {converted} run(s) exported under {root} ===", flush=True)
        return 0

    if not args.src:
        p.error("Provide either --src <ckpt_or_run_dir> or --runs-root <runs_parent_dir>")

    src_abs = os.path.abspath(args.src)
    if args.out:
        out_dir = os.path.abspath(args.out)
    elif os.path.isdir(src_abs):
        out_dir = os.path.join(src_abs, "hf_model")
    else:
        out_dir = os.path.join(os.path.dirname(src_abs), "hf_best")

    convert_checkpoint_to_hf(src_abs, out_dir, dtype=args.dtype)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
