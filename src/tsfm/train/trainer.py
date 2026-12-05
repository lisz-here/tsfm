from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
import random
import shutil
import time
from typing import Any
import torch
from torch.utils.data import DataLoader

from tsfm.data.dataset import TimeH2OMMapDataset
from tsfm.models import TimeH2OConfig, TimeH2OModel
from tsfm.train.plotting import append_jsonl, save_forecast_preview_png, save_training_curves_png


@dataclass
class TrainConfig:
    phase: str = "backbone"               # "backbone" (Stage 1 univariate) | "adapter" (Stage 2 TCM covariates)
    model_preset: str = "small"           # "tiny" (~6M) | "small" (~28.5M) | "base" (~108.5M)
    window_len: int = 2048
    max_tokens_per_series: int = 512      # Caps sequence tokens when P=2 (1024 steps) to keep step time fast
    batch_size: int = 32
    grad_accum_steps: int = 1
    max_steps: int = 10000
    warmup_steps: int = 500
    peak_lr: float = 1e-3
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.05
    backbone_lr_mult: float = 0.0         # In "adapter" phase: 0.0 freezes trunk completely; e.g. 0.05 fine-tunes gently
    grad_clip: float = 1.0
    num_workers: int = 2
    log_every: int = 50
    val_every: int = 250
    val_batches: int = 24
    save_every: int = 500
    max_minutes: float = 180.0            # Clean checkpoint exit before Colab session timeout
    use_compile: bool = False             # torch.compile kernel fusion (~1.8x faster on L4/A100)
    seed: int = 20261205
    # Two-stage curriculum annealing (active when real_data_dirs is provided)
    curriculum_mode: str = "two_stage"    # "two_stage" (80% stage1 -> 20% stage2) | "anneal_only" (pure Stage 2: 60% real + 20% mixup + 20% synth)
    anneal_start_ratio: float = 0.80      # First 80% broad synthetic pretraining -> last 20% real-heavy annealing

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _select_amp_dtype(device: torch.device) -> tuple[torch.dtype, bool]:
    """Return `(autocast_dtype, use_grad_scaler)` matched to GPU architecture."""
    if device.type != "cuda":
        return torch.float32, False
    if torch.cuda.is_bf16_supported():
        # L4 / A100 support native bf16 without GradScaler overflow risk
        return torch.bfloat16, False
    # T4 (sm_75) uses fp16 + GradScaler
    return torch.float16, True


def _atomic_save_ckpt(payload: dict[str, Any], stage_dir: str, save_dir: str, filename: str) -> None:
    os.makedirs(stage_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)
    stage_p = os.path.join(stage_dir, filename)
    tmp_p = os.path.join(save_dir, filename + ".tmp")
    final_p = os.path.join(save_dir, filename)

    torch.save(payload, stage_p)
    if os.path.abspath(stage_dir) == os.path.abspath(save_dir):
        os.replace(stage_p, final_p)
    else:
        shutil.copyfile(stage_p, tmp_p)
        os.replace(tmp_p, final_p)
        os.remove(stage_p)


class TimeH2OTrainer:
    """
    End-to-end Pretraining & Adapter Trainer for TimeH2O:
      - Variable per-step patch sampling `{2, 4, 8, 16}`
      - Mixed-precision (`bf16` on L4/A100, `fp16` on T4)
      - Two-stage synthetic-to-real curriculum schedule
      - Stage 2 Covariate Shuffle Ablation Probe (`cov_gain_wql`)
      - Atomic Google Drive checkpointing + automatic resume
    """

    def __init__(
        self,
        model: TimeH2OModel,
        tcfg: TrainConfig,
        train_ds: TimeH2OMMapDataset,
        val_ds: TimeH2OMMapDataset,
        save_dir: str,
        stage_dir: str,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.tcfg = tcfg
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.save_dir = save_dir
        self.stage_dir = stage_dir
        self.device = device

        param_stats = self.model.configure_trainable_phase(
            phase=tcfg.phase,
            backbone_lr_mult=tcfg.backbone_lr_mult,
        )
        print(
            f"[Model | {tcfg.model_preset} | phase={tcfg.phase}] "
            f"total={param_stats['total_params']/1e6:.2f}M | trainable={param_stats['trainable_params']/1e6:.2f}M",
            flush=True,
        )

        self.optimizer = self._build_optimizer()
        self.amp_dtype, use_scaler = _select_amp_dtype(device)
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        self.raw_model = model
        if tcfg.use_compile and device.type == "cuda":
            print("[Compile] Enabling torch.compile(dynamic=True) model wrapper...", flush=True)
            self.model = torch.compile(self.raw_model, dynamic=True)
        self.step = 0
        self.best_val_loss = float("inf")
        self.history: list[dict[str, Any]] = []
        self.train_history: list[dict[str, Any]] = []

    def _build_optimizer(self) -> torch.optim.Optimizer:
        adapter_decay, adapter_nodecay = [], []
        trunk_decay, trunk_nodecay = [], []

        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            is_adapter = ("variate_attn" in name) or ("role_emb" in name)
            use_wd = p.ndim >= 2
            if is_adapter:
                (adapter_decay if use_wd else adapter_nodecay).append(p)
            else:
                (trunk_decay if use_wd else trunk_nodecay).append(p)

        groups = []
        trunk_lr = self.tcfg.peak_lr if self.tcfg.phase == "backbone" else (self.tcfg.peak_lr * self.tcfg.backbone_lr_mult)
        if adapter_decay:
            groups.append({"params": adapter_decay, "lr": self.tcfg.peak_lr, "base_lr": self.tcfg.peak_lr, "weight_decay": self.tcfg.weight_decay})
        if adapter_nodecay:
            groups.append({"params": adapter_nodecay, "lr": self.tcfg.peak_lr, "base_lr": self.tcfg.peak_lr, "weight_decay": 0.0})
        if trunk_decay:
            groups.append({"params": trunk_decay, "lr": trunk_lr, "base_lr": trunk_lr, "weight_decay": self.tcfg.weight_decay})
        if trunk_nodecay:
            groups.append({"params": trunk_nodecay, "lr": trunk_lr, "base_lr": trunk_lr, "weight_decay": 0.0})

        fused_ok = self.device.type == "cuda"
        return torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=fused_ok)

    def _update_lr_and_curriculum(self, step: int) -> float:
        cfg = self.tcfg
        if step < cfg.warmup_steps:
            mult = float(step + 1) / float(max(1, cfg.warmup_steps))
        else:
            progress = float(step - cfg.warmup_steps) / float(max(1, cfg.max_steps - cfg.warmup_steps))
            progress = min(1.0, max(0.0, progress))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            mult = cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine

        for g in self.optimizer.param_groups:
            g["lr"] = g["base_lr"] * mult

        # Curriculum mixing when real data pool is mounted
        if self.train_ds.real_index:
            if cfg.curriculum_mode == "anneal_only":
                # Dedicated post-pretrain Stage 2 Annealing: 60% Real + 20% TSMixup + 20% Synthetic
                self.train_ds.set_curriculum_probs(tsmixup_prob=0.20, real_raw_prob=0.60)
            else:
                frac = float(step) / float(max(1, cfg.max_steps))
                if frac < cfg.anneal_start_ratio:
                    # Stage 1: 70% synthetic + 20% TSMixup + 10% real
                    self.train_ds.set_curriculum_probs(tsmixup_prob=0.20, real_raw_prob=0.10)
                else:
                    # Stage 2: 20% synthetic + 20% TSMixup + 60% real
                    self.train_ds.set_curriculum_probs(tsmixup_prob=0.20, real_raw_prob=0.60)

        return cfg.peak_lr * mult

    def load_checkpoint(self, ckpt_path: str, weights_only_init: bool = False) -> None:
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        clean_state = {k.replace("._orig_mod.", "."): v for k, v in ckpt["model_state"].items()}
        if any(k.startswith("_orig_mod.") for k in clean_state):
            clean_state = {k.removeprefix("_orig_mod."): v for k, v in clean_state.items()}
        self.raw_model.load_state_dict(clean_state, strict=True)
        if not weights_only_init:
            self.optimizer.load_state_dict(ckpt["optimizer_state"])
            if "scaler_state" in ckpt and self.scaler.is_enabled():
                self.scaler.load_state_dict(ckpt["scaler_state"])
            self.step = int(ckpt.get("step", 0))
            self.best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            self.history = list(ckpt.get("history", []))
            self.train_history = list(ckpt.get("train_history", []))
            print(f"[Resume] Restored full training state from {ckpt_path} at step={self.step}", flush=True)
        else:
            print(f"[Init] Loaded pretrained weights from {ckpt_path} for phase='{self.tcfg.phase}'", flush=True)

    def load_adapter_warmstart(self, adapter_ckpt_path: str) -> None:
        """Overlay ONLY adapter parameters (`variate_attn` & `role_emb`) onto an already-loaded annealed trunk."""
        ckpt = torch.load(adapter_ckpt_path, map_location=self.device, weights_only=False)
        src_state = {k.replace("._orig_mod.", "."): v for k, v in ckpt["model_state"].items()}
        cur_state = self.raw_model.state_dict()
        copied = 0
        for k, v in src_state.items():
            k_clean = k.removeprefix("_orig_mod.")
            if ("variate_attn" in k_clean or "role_emb" in k_clean) and k_clean in cur_state:
                cur_state[k_clean] = v
                copied += 1
        self.raw_model.load_state_dict(cur_state, strict=True)
        print(f"[Warmstart] Overlaid {copied} adapter tensors from {adapter_ckpt_path} onto annealed trunk", flush=True)

    def save_checkpoint(self, filename: str) -> None:
        payload = {
            "step": self.step,
            "model_config": self.raw_model.cfg.to_dict(),
            "train_config": self.tcfg.to_dict(),
            "model_state": self.raw_model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scaler_state": self.scaler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "history": self.history,
            "train_history": self.train_history,
        }
        _atomic_save_ckpt(payload, self.stage_dir, self.save_dir, filename)

    def _sample_patch_and_split(self, raw_len: int) -> tuple[int, int, int, int]:
        """
        Choose `patch_size` P in `{2, 4, 8, 16}` and slice `(start, eff_len, ctx_len)`
        so `eff_len // P <= max_tokens_per_series` and `ctx_len` is a random multiple of `P`.
        """
        valid_ps = [p for p in self.raw_model.cfg.patch_sizes if raw_len >= p * 4]
        p = random.choice(valid_ps)
        eff_len = min(raw_len, p * self.tcfg.max_tokens_per_series)
        eff_len = (eff_len // p) * p
        start = 0 if eff_len == raw_len else random.randint(0, raw_len - eff_len)

        n_tok = eff_len // p
        min_pred_tok = max(1, n_tok // 8)
        max_pred_tok = max(min_pred_tok, n_tok // 3)
        pred_tok = random.randint(min_pred_tok, max_pred_tok)
        ctx_len = (n_tok - pred_tok) * p
        return p, start, eff_len, ctx_len

    def _forward_batch(self, batch, patch_size: int, start: int, eff_len: int, ctx_len: int) -> dict[str, torch.Tensor]:
        enable_adapter = self.tcfg.phase == "adapter"
        if self.tcfg.phase == "backbone":
            obs_w, clean_w = batch
            obs_slice = obs_w[:, start : start + eff_len].to(self.device, non_blocking=True)
            clean_slice = clean_w[:, start : start + eff_len].to(self.device, non_blocking=True)
            return self.model(
                x_window=obs_slice,
                y_future_clean=clean_slice[:, ctx_len:],
                ctx_len=ctx_len,
                patch_size=patch_size,
                roles=None,
                enable_adapter=False,
                y_ctx_clean=clean_slice[:, :ctx_len],
            )
        else:
            x_win, y_clean_tgt, obs_roles, _ = batch
            x_slice = x_win[:, :, start : start + eff_len].to(self.device, non_blocking=True)
            y_slice = y_clean_tgt[:, start : start + eff_len].to(self.device, non_blocking=True)
            roles_dev = obs_roles.to(self.device, non_blocking=True)
            return self.model(
                x_window=x_slice,
                y_future_clean=y_slice[:, ctx_len:],
                ctx_len=ctx_len,
                patch_size=patch_size,
                roles=roles_dev,
                enable_adapter=enable_adapter,
                y_ctx_clean=None,
            )

    @torch.no_grad()
    def evaluate(self, val_loader: DataLoader) -> dict[str, float]:
        self.model.eval()
        raw_len = self.tcfg.window_len
        eval_ps = [p for p in (4, 8, 16) if raw_len >= p * 4] or [self.model.cfg.patch_sizes[0]]

        losses, maes, wqls, shuf_wqls = [], [], [], []
        use_amp = self.device.type == "cuda"

        for b_idx, batch in enumerate(val_loader):
            if b_idx >= self.tcfg.val_batches:
                break
            p = eval_ps[b_idx % len(eval_ps)]
            eff_len = (min(raw_len, p * self.tcfg.max_tokens_per_series) // p) * p
            ctx_len = (int(eff_len * 0.75) // p) * p
            ctx_len = max(p, min(eff_len - p, ctx_len))

            with torch.amp.autocast(self.device.type, dtype=self.amp_dtype, enabled=use_amp):
                out = self._forward_batch(batch, p, 0, eff_len, ctx_len)
                losses.append(float(out["loss_fut"].item()))
                maes.append(float(out["mae"].item()))
                wqls.append(float(out["wql"].item()))

                # Stage 2 Sanity Probe: shuffle covariates across batch to measure genuine causal gain!
                if self.tcfg.phase == "adapter" and batch[0].shape[0] >= 2:
                    x_win, y_clean_tgt, obs_roles, _ = batch
                    x_shuf = x_win.clone()
                    # Roll covariate channels (slots 1..V-1) across batch dimension B while keeping Target (slot 0)
                    x_shuf[:, 1:, :] = torch.roll(x_shuf[:, 1:, :], shifts=1, dims=0)
                    roles_shuf = obs_roles.clone()
                    roles_shuf[:, 1:] = torch.roll(roles_shuf[:, 1:], shifts=1, dims=0)
                    out_shuf = self._forward_batch((x_shuf, y_clean_tgt, roles_shuf, roles_shuf), p, 0, eff_len, ctx_len)
                    shuf_wqls.append(float(out_shuf["wql"].item()))

        self.model.train()
        mean_loss = sum(losses) / max(1, len(losses))
        mean_mae = sum(maes) / max(1, len(maes))
        mean_wql = sum(wqls) / max(1, len(wqls))
        metrics = {"val_loss": mean_loss, "val_mae": mean_mae, "val_wql": mean_wql}
        if shuf_wqls:
            mean_shuf = sum(shuf_wqls) / len(shuf_wqls)
            metrics["val_wql_shuffled"] = mean_shuf
            metrics["cov_gain_wql"] = mean_shuf - mean_wql
        return metrics

    def fit(self) -> int:
        pin = self.device.type == "cuda"
        nw = self.tcfg.num_workers if self.device.type == "cuda" else 0
        train_loader = DataLoader(
            self.train_ds,
            batch_size=self.tcfg.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=nw,
            pin_memory=pin,
            persistent_workers=(nw > 0),
        )
        val_loader = DataLoader(
            self.val_ds,
            batch_size=self.tcfg.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=0,
            pin_memory=pin,
        )

        self.model.train()
        use_amp = self.device.type == "cuda"
        t_start = time.perf_counter()
        max_sec = self.tcfg.max_minutes * 60.0

        data_iter = iter(train_loader)
        running_loss = 0.0
        running_wql = 0.0
        log_steps = 0
        t_log = time.perf_counter()

        while self.step < self.tcfg.max_steps:
            if (time.perf_counter() - t_start) > max_sec:
                print(f"[Budget Guard] Reached max_minutes={self.tcfg.max_minutes}; saving & exiting cleanly.", flush=True)
                self.save_checkpoint("ckpt_latest.pt")
                return 2

            lr_now = self._update_lr_and_curriculum(self.step)
            self.optimizer.zero_grad(set_to_none=True)

            step_loss_val = 0.0
            step_wql_val = 0.0
            for _ in range(self.tcfg.grad_accum_steps):
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(train_loader)
                    batch = next(data_iter)

                p, s_idx, eff_len, ctx_len = self._sample_patch_and_split(self.tcfg.window_len)
                with torch.amp.autocast(self.device.type, dtype=self.amp_dtype, enabled=use_amp):
                    out = self._forward_batch(batch, p, s_idx, eff_len, ctx_len)
                    loss = out["loss"] / float(self.tcfg.grad_accum_steps)

                if self.scaler.is_enabled():
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                step_loss_val += float(out["loss_fut"].item()) / float(self.tcfg.grad_accum_steps)
                step_wql_val += float(out["wql"].item()) / float(self.tcfg.grad_accum_steps)

            if self.scaler.is_enabled():
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.tcfg.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.tcfg.grad_clip)
                self.optimizer.step()

            self.step += 1
            running_loss += step_loss_val
            running_wql += step_wql_val
            log_steps += 1

            if self.step % self.tcfg.log_every == 0 or self.step == 1:
                dt = time.perf_counter() - t_log
                steps_per_s = log_steps / max(1e-6, dt)
                avg_l = running_loss / log_steps
                avg_w = running_wql / log_steps
                rec = {"type": "train", "step": self.step, "loss": round(avg_l, 5), "wql": round(avg_w, 5), "lr": lr_now}
                self.train_history.append(rec)
                append_jsonl(rec, os.path.join(self.save_dir, "metrics.jsonl"))
                print(
                    f"[Step {self.step:6d}/{self.tcfg.max_steps}] "
                    f"loss={avg_l:.4f} | wql={avg_w:.4f} | "
                    f"lr={lr_now:.2e} | {steps_per_s:.2f} step/s",
                    flush=True,
                )
                running_loss = 0.0
                running_wql = 0.0
                log_steps = 0
                t_log = time.perf_counter()

            if self.step % self.tcfg.val_every == 0 or self.step == self.tcfg.max_steps:
                v_metrics = self.evaluate(val_loader)
                v_metrics["step"] = self.step
                self.history.append(v_metrics)
                append_jsonl({"type": "val", **v_metrics}, os.path.join(self.save_dir, "metrics.jsonl"))
                save_training_curves_png(self.train_history, self.history, self.tcfg.phase, self.stage_dir, self.save_dir)
                try:
                    preview_batch = next(iter(val_loader))
                    p_ctx = int(self.tcfg.window_len * 0.75 // 16) * 16
                    p_ctx = max(16, min(self.tcfg.window_len - 16, p_ctx))
                    save_forecast_preview_png(
                        self.raw_model, preview_batch, self.tcfg.phase,
                        ctx_len=p_ctx, pred_len=min(128, self.tcfg.window_len - p_ctx),
                        device=self.device, stage_dir=self.stage_dir, save_dir=self.save_dir,
                    )
                except Exception as plot_err:
                    print(f"[Plot Warn] {plot_err}", flush=True)
                probe_str = (
                    f" | shuf_wql={v_metrics['val_wql_shuffled']:.4f} (cov_gain={v_metrics['cov_gain_wql']:+.4f})"
                    if "cov_gain_wql" in v_metrics
                    else ""
                )
                print(
                    f"  >> [Val @ {self.step}] val_loss={v_metrics['val_loss']:.4f} | "
                    f"val_wql={v_metrics['val_wql']:.4f} | val_mae={v_metrics['val_mae']:.4f}{probe_str}",
                    flush=True,
                )
                if v_metrics["val_loss"] < self.best_val_loss:
                    self.best_val_loss = v_metrics["val_loss"]
                    self.save_checkpoint("ckpt_best.pt")

            if self.step % self.tcfg.save_every == 0 or self.step == self.tcfg.max_steps:
                self.save_checkpoint("ckpt_latest.pt")

        print(f"=== Phase '{self.tcfg.phase}' finished ({self.step} steps) | best_val_loss={self.best_val_loss:.4f} ===", flush=True)
        return 0
