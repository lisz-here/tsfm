from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random
import numpy as np
import torch
import torch.distributed as dist

from tsfm.data import TimeH2OMMapDataset, stage_shards_to_local_ssd
from tsfm.models import TimeH2OConfig, TimeH2OModel
from tsfm.synth.rng import resolve_device
from tsfm.train.trainer import TimeH2OTrainer, TrainConfig


def _default_train_config_path() -> Path:
    repo_candidate = Path(__file__).resolve().parents[3] / "configs" / "train_timeh2o_v1.json"
    if repo_candidate.exists():
        return repo_candidate
    return Path.cwd() / "configs" / "train_timeh2o_v1.json"


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _init_distributed(requested_device: str) -> tuple[torch.device, int, int, int]:
    """Auto-detect `torchrun` DDP environment (`WORLD_SIZE > 1`) vs standalone execution."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        if torch.cuda.is_available() and requested_device in ("auto", "cuda"):
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            backend = "nccl"
        else:
            device = torch.device("cpu")
            backend = "gloo"
        dist.init_process_group(backend=backend)
        return device, rank, world_size, local_rank
    return resolve_device(requested_device), 0, 1, 0


def _run_single_phase(
    phase: str,
    preset_cfg: dict,
    args: argparse.Namespace,
    device: torch.device,
    local_cache_dir: str | None,
    stage_ckpt_dir: str,
    rank: int = 0,
    world_size: int = 1,
    local_rank: int = 0,
) -> int:
    phase_overrides = dict(preset_cfg[phase])
    if args.max_steps > 0:
        phase_overrides["max_steps"] = args.max_steps
    if phase == "backbone" and args.backbone_steps > 0:
        phase_overrides["max_steps"] = args.backbone_steps
    if phase == "adapter" and args.adapter_steps > 0:
        phase_overrides["max_steps"] = args.adapter_steps
    if args.batch_size > 0:
        phase_overrides["batch_size"] = args.batch_size
    if args.grad_accum > 0:
        phase_overrides["grad_accum_steps"] = args.grad_accum
    elif device.type == "cuda" and world_size == 1:
        # Auto-collapse grad_accum into single larger batch on L4 (22.5GB) / A100 (40GB+) for higher throughput
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        if vram_gb >= 20.0 and int(phase_overrides.get("grad_accum_steps", 1)) > 1:
            eff_bs = int(phase_overrides["batch_size"]) * int(phase_overrides["grad_accum_steps"])
            if phase == "backbone" or vram_gb >= 35.0:
                phase_overrides["batch_size"] = eff_bs
                phase_overrides["grad_accum_steps"] = 1
            else:
                phase_overrides["batch_size"] = int(phase_overrides["batch_size"]) * 2
                phase_overrides["grad_accum_steps"] = max(1, int(phase_overrides["grad_accum_steps"]) // 2)

    if args.num_workers >= 0:
        phase_overrides["num_workers"] = args.num_workers

    max_tok = int(phase_overrides.pop("max_tokens_per_series", preset_cfg.get("max_tokens_per_series", 512)))
    if phase == "adapter" and device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        if vram_gb < 20.0:
            max_tok = min(max_tok, 256)

    curriculum_mode = args.curriculum or str(preset_cfg.get("curriculum_mode", "two_stage"))
    tcfg = TrainConfig(
        phase=phase,
        model_preset=args.model_preset or preset_cfg["model_preset"],
        window_len=args.window_len if args.window_len > 0 else int(preset_cfg["window_len"]),
        max_tokens_per_series=max_tok,
        backbone_lr_mult=args.backbone_lr_mult,
        max_minutes=args.max_minutes,
        use_compile=args.compile,
        curriculum_mode=curriculum_mode,
        seed=args.seed,
        **phase_overrides,
    )

    phase_save_dir = os.path.join(os.path.abspath(args.save_root), phase)
    os.makedirs(phase_save_dir, exist_ok=True)
    latest_ckpt = os.path.join(phase_save_dir, "ckpt_latest.pt")

    # Fast skip if already completed in a prior session
    if args.resume == "auto" and os.path.exists(latest_ckpt):
        meta = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        if int(meta.get("step", 0)) >= tcfg.max_steps:
            if rank == 0:
                print(f"[{phase}] Already completed ({meta['step']}/{tcfg.max_steps} steps) in {phase_save_dir}, skipping.", flush=True)
            return 0

    # Stage only the pools required by this phase onto fast local NVMe SSD (rank 0 copies, others wait)
    data_root = os.path.abspath(args.data_root)
    if phase == "backbone":
        raw_dirs = [
            os.path.join(data_root, "univariate_kernelsynth"),
            os.path.join(data_root, "univariate_tsi"),
        ]
        raw_dirs = [d for d in raw_dirs if os.path.isdir(d)]
        real_dirs = [os.path.abspath(d) for d in args.real_univariate_dirs] if args.real_univariate_dirs else None
    else:
        raw_dirs = [os.path.join(data_root, "multivariate_tcm")]
        if args.real_multivariate_dirs:
            for mvd in args.real_multivariate_dirs:
                abs_mvd = os.path.abspath(mvd)
                if os.path.isdir(abs_mvd) and any(fn.endswith(".pt") for fn in os.listdir(abs_mvd)):
                    raw_dirs.append(abs_mvd)
        real_dirs = None

    if rank == 0:
        active_dirs = stage_shards_to_local_ssd(raw_dirs, local_cache_dir)
        staged_real = stage_shards_to_local_ssd(real_dirs, local_cache_dir) if real_dirs else None
    if world_size > 1:
        dist.barrier()
    if rank != 0:
        active_dirs = stage_shards_to_local_ssd(raw_dirs, local_cache_dir)
        staged_real = stage_shards_to_local_ssd(real_dirs, local_cache_dir) if real_dirs else None

    ds_stage = "univariate" if phase == "backbone" else "covariate"
    init_Mix = (0.20, 0.60) if (staged_real and curriculum_mode == "anneal_only") else ((0.20, 0.10) if staged_real else (0.0, 0.0))
    train_ds = TimeH2OMMapDataset(
        shard_dirs=active_dirs,
        stage=ds_stage,
        window_len=tcfg.window_len,
        split="train",
        real_shard_dirs=staged_real,
        tsmixup_prob=init_Mix[0],
        real_raw_prob=init_Mix[1],
        flip_aug=False,  # Flip equivariance is built natively into TimeH2OModel weights!
    )
    # In dedicated Stage-2 Real Annealing, evaluate validation strictly on held-out REAL public shards!
    val_source_dirs = staged_real if (phase == "backbone" and staged_real and curriculum_mode == "anneal_only") else active_dirs
    val_ds = TimeH2OMMapDataset(
        shard_dirs=val_source_dirs,
        stage=ds_stage,
        window_len=tcfg.window_len,
        split="val",
        val_ratio=0.10 if val_source_dirs is staged_real else 0.05,
        flip_aug=False,
    )

    mcfg = TimeH2OConfig.from_preset(tcfg.model_preset)
    model = TimeH2OModel(mcfg)
    trainer = TimeH2OTrainer(
        model=model,
        tcfg=tcfg,
        train_ds=train_ds,
        val_ds=val_ds,
        save_dir=phase_save_dir,
        stage_dir=os.path.join(stage_ckpt_dir, phase),
        device=device,
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
    )

    best_ckpt = os.path.join(phase_save_dir, "ckpt_best.pt")
    auto_ckpt = latest_ckpt if os.path.exists(latest_ckpt) else (best_ckpt if os.path.exists(best_ckpt) else "")
    if args.resume == "auto" and auto_ckpt:
        trainer.load_checkpoint(auto_ckpt, weights_only_init=False)
    elif args.resume not in ("", "none", "auto") and os.path.exists(args.resume):
        trainer.load_checkpoint(args.resume, weights_only_init=False)
    elif phase == "backbone" and args.init_ckpt:
        if not os.path.exists(args.init_ckpt):
            raise FileNotFoundError(f"--init-ckpt not found: {args.init_ckpt}")
        trainer.load_checkpoint(args.init_ckpt, weights_only_init=True)
    elif phase == "adapter":
        cand_hf = os.path.join(os.path.abspath(args.save_root), "backbone", "hf_best")
        cand_best = os.path.join(os.path.abspath(args.save_root), "backbone", "ckpt_best.pt")
        cand_last = os.path.join(os.path.abspath(args.save_root), "backbone", "ckpt_latest.pt")
        if os.path.exists(os.path.join(cand_hf, "model.safetensors")):
            init_path = cand_hf
        elif os.path.exists(cand_best):
            init_path = cand_best
        elif os.path.exists(cand_last):
            init_path = cand_last
        else:
            init_path = args.init_ckpt
        if init_path and os.path.exists(init_path):
            trainer.load_checkpoint(init_path, weights_only_init=True)
            if args.warmstart_adapter_ckpt and os.path.exists(args.warmstart_adapter_ckpt):
                trainer.load_adapter_warmstart(args.warmstart_adapter_ckpt)
        else:
            print("[Warn] Starting 'adapter' phase without a pretrained Stage 1 backbone checkpoint!", flush=True)

    try:
        return trainer.fit()
    finally:
        del trainer, model, train_ds, val_ds
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="From-Scratch TimeH2O Pretraining & Covariate Adapter CLI")
    p.add_argument("--config", type=str, default=str(_default_train_config_path()))
    p.add_argument(
        "--preset",
        type=str,
        default="small_l4",
        help="Training recipe name from configs/train_timeh2o_v1.json (e.g. tiny_l4, tiny_anneal_real, tiny_server_24g, tiny_server_anneal_24g, small_l4, small_anneal_real, server_24g, server_anneal_24g, base_108m, base_ddp)",
    )
    p.add_argument("--phase", type=str, default="both", choices=("backbone", "adapter", "both"))
    p.add_argument("--data-root", type=str, required=True, help="Root dir containing univariate_kernelsynth / univariate_tsi / multivariate_tcm")
    p.add_argument("--save-root", type=str, required=True, help="Persistent checkpoint directory (e.g. Google Drive)")
    p.add_argument("--local-cache", type=str, default="auto", help="Local SSD shard cache dir ('auto' uses /content/local_synth_cache on Colab, 'none' disables)")
    p.add_argument("--real-univariate-dirs", nargs="*", default=[], help="Optional real univariate shard dirs for TSMixup & Stage 2 annealing")
    p.add_argument("--real-multivariate-dirs", nargs="*", default=[], help="Optional real multivariate/covariate shard dirs (e.g. from GiftEvalPretrain) for adapter phase")
    p.add_argument("--init-ckpt", type=str, default="", help="Pretrained Stage-1 backbone checkpoint path for Stage-2 annealing or adapter")
    p.add_argument("--warmstart-adapter-ckpt", type=str, default="", help="Optional Stage-1 adapter checkpoint to warm-start variate_attn weights")
    p.add_argument("--curriculum", type=str, default="", choices=("", "two_stage", "anneal_only"))
    p.add_argument("--resume", type=str, default="auto", help="'auto' resumes from ckpt_latest.pt if present, 'none' starts fresh")
    p.add_argument("--model-preset", type=str, default="", help="Override model scale: tiny | small | base")
    p.add_argument("--window-len", type=int, default=0, help="Override sequence window length")
    p.add_argument("--max-steps", type=int, default=0, help="Override max training steps for all phases")
    p.add_argument("--backbone-steps", type=int, default=0, help="Override Stage 1 backbone max_steps")
    p.add_argument("--adapter-steps", type=int, default=0, help="Override Stage 2 adapter max_steps")
    p.add_argument("--batch-size", type=int, default=0, help="Override batch size")
    p.add_argument("--backbone-lr-mult", type=float, default=0.0, help="Trunk LR multiplier during adapter phase (0.0 = strictly frozen)")
    p.add_argument("--max-minutes", type=float, default=180.0, help="Session time budget before clean checkpoint exit")
    p.add_argument("--grad-accum", type=int, default=0, help="Override grad_accum_steps (e.g. 1 on L4/A100/4090)")
    p.add_argument("--num-workers", type=int, default=-1, help="Override DataLoader num_workers (e.g. 4~8 on multi-core servers)")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile kernel fusion on GPU")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=20261205)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    device, rank, world_size, local_rank = _init_distributed(args.device)
    _seed_everything(args.seed + rank)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if args.preset not in cfg["presets"]:
        avail = ", ".join(sorted(cfg["presets"].keys()))
        raise SystemExit(f"cli.py: error: unknown --preset '{args.preset}' (available in {args.config}: {avail})")
    preset_cfg = cfg["presets"][args.preset]

    if args.local_cache == "none":
        local_cache_dir = None
    elif args.local_cache == "auto":
        if os.path.isdir("/content") and os.access("/content", os.W_OK):
            local_cache_dir = "/content/local_synth_cache"
        else:
            local_cache_dir = None
    else:
        local_cache_dir = os.path.abspath(args.local_cache)

    if os.path.isdir("/content") and os.access("/content", os.W_OK):
        stage_ckpt_dir = "/content/staging_ckpts"
    else:
        stage_ckpt_dir = os.path.join(os.path.abspath(args.save_root), "_staging_ckpts")

    if rank == 0:
        gpu_str = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        print(
            f"=== TimeH2O Pretrain CLI | device={device} ({gpu_str}) | world_size={world_size} | "
            f"preset={args.preset} | phase={args.phase} ===",
            flush=True,
        )

    phases = ("backbone", "adapter") if args.phase == "both" else (args.phase,)
    try:
        for ph in phases:
            rc = _run_single_phase(
                ph, preset_cfg, args, device, local_cache_dir, stage_ckpt_dir,
                rank=rank, world_size=world_size, local_rank=local_rank,
            )
            if rc != 0:
                return rc
        return 0
    finally:
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
