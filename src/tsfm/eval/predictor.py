from __future__ import annotations

from typing import Iterable, Iterator, Sequence
import numpy as np
import torch

from tsfm.models import TimeH2OConfig, TimeH2OModel

FORECAST_KEYS = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "mean"]


def load_trained_timeh2o(ckpt_path: str, device: torch.device) -> TimeH2OModel:
    """Load any Stage-1 or Stage-2 `TimeH2OModel` checkpoint cleanly onto `device`."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = TimeH2OConfig(**ckpt["model_config"])
    model = TimeH2OModel(cfg).to(device)
    clean_state = {}
    for k, v in ckpt["model_state"].items():
        kc = k.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
        clean_state[kc] = v
    model.load_state_dict(clean_state, strict=True)
    model.eval()
    return model


class TimeH2OGluonTSPredictor:
    """
    GluonTS-compatible zero-shot probabilistic predictor for official `GIFT-Eval` benchmarking:
      - Outputs all 9 native quantiles (`0.1 .. 0.9`) + `mean` wrapped in `gluonts.model.QuantileForecast`
      - Supports univariate `[L]`, multivariate `[D, L]`, and dynamic covariates `feat_dynamic_real`
      - Handles arbitrary long horizons (`pred_len > 512`) via chunked rollout without OOM
    """

    def __init__(
        self,
        model: TimeH2OModel,
        prediction_length: int,
        device: torch.device,
        batch_size: int = 64,
        max_context_len: int = 1536,
        max_single_step_pred: int = 512,
        patch_sizes: Sequence[int] = (2, 4, 8, 16),
        enable_adapter: bool = True,
    ) -> None:
        self.model = model
        self.prediction_length = int(prediction_length)
        self.device = device
        self.batch_size = int(batch_size)
        self.max_context_len = int(max_context_len)
        self.max_single_step_pred = int(max_single_step_pred)
        self.patch_sizes = tuple(patch_sizes)
        self.enable_adapter = bool(enable_adapter)

    @torch.no_grad()
    def _forecast_1d_batch(self, ctx_list: list[np.ndarray]) -> np.ndarray:
        """
        Batch-predict heterogeneous-length 1D histories on GPU by left-padding with NaNs!
        Returns numpy array `[B, prediction_length, 10]` corresponding to `FORECAST_KEYS`.
        """
        B = len(ctx_list)
        trimmed = [c[-self.max_context_len :] for c in ctx_list]
        max_l = max(max(len(c) for c in trimmed), 16)

        ctx_buf = np.full((B, max_l), np.nan, dtype=np.float32)
        for i, c in enumerate(trimmed):
            if len(c) > 0:
                ctx_buf[i, -len(c) :] = c

        ctx_t = torch.from_numpy(ctx_buf).to(self.device)
        rem = self.prediction_length
        chunks_q9 = []
        cur_ctx = ctx_t

        use_amp = self.device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

        while rem > 0:
            step_h = min(rem, self.max_single_step_pred)
            with torch.amp.autocast(self.device.type, dtype=amp_dtype, enabled=use_amp):
                q9 = self.model.predict(
                    context=cur_ctx,
                    pred_len=step_h,
                    patch_sizes=self.patch_sizes,
                    enable_adapter=False,
                )  # [B, step_h, 9]
            q9 = torch.nan_to_num(q9.float(), nan=0.0, posinf=0.0, neginf=0.0)
            chunks_q9.append(q9.cpu().numpy())
            rem -= step_h
            if rem > 0:
                # Roll forward using median trajectory (`q=0.5`, index 4)
                med = q9[:, :, 4]
                cur_ctx = torch.cat([cur_ctx, med], dim=-1)[:, -self.max_context_len :]

        full_q9 = np.concatenate(chunks_q9, axis=1)  # [B, pred_len, 9]
        mean_col = full_q9.mean(axis=-1, keepdims=True)
        return np.concatenate([full_q9, mean_col], axis=-1)  # [B, pred_len, 10]

    @torch.no_grad()
    def _forecast_single_with_covariates(self, target_1d: np.ndarray, feat_dyn: np.ndarray) -> np.ndarray:
        """
        Single-item covariate-aware forecast using Stage-2 Covariate Adapter (`feat_dynamic_real`).
        Returns `[prediction_length, 10]`.
        """
        L_hist = len(target_1d)
        take_ctx = min(L_hist, self.max_context_len)
        tgt_ctx = target_1d[-take_ctx:].astype(np.float32)

        # feat_dynamic_real has shape [K, L_hist + prediction_length]
        fdr = np.asarray(feat_dyn, dtype=np.float32)
        if fdr.ndim == 1:
            fdr = fdr[None, :]
        max_cov = 11  # Total variates <= 12
        fdr = fdr[:max_cov, L_hist - take_ctx : L_hist + self.prediction_length]
        K = fdr.shape[0]

        ctx_vars = np.zeros((1, 1 + K, take_ctx), dtype=np.float32)
        ctx_vars[0, 0] = tgt_ctx
        ctx_vars[0, 1:] = fdr[:, :take_ctx]

        kf_vars = np.full((1, 1 + K, self.prediction_length), np.nan, dtype=np.float32)
        if fdr.shape[1] >= take_ctx + self.prediction_length:
            kf_vars[0, 1:] = fdr[:, take_ctx : take_ctx + self.prediction_length]
            roles = [0] + [1] * K
        else:
            roles = [0] + [2] * K

        use_amp = self.device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.amp.autocast(self.device.type, dtype=amp_dtype, enabled=use_amp):
            q9 = self.model.predict(
                context=torch.from_numpy(ctx_vars).to(self.device),
                pred_len=self.prediction_length,
                known_future_vars=torch.from_numpy(kf_vars).to(self.device),
                roles=torch.tensor([roles], dtype=torch.long, device=self.device),
                patch_sizes=self.patch_sizes,
                enable_adapter=True,
            )[0]  # [pred_len, 9]

        q9_np = torch.nan_to_num(q9.float(), nan=0.0, posinf=0.0, neginf=0.0).cpu().numpy()
        mean_col = q9_np.mean(axis=-1, keepdims=True)
        return np.concatenate([q9_np, mean_col], axis=-1)

    def predict(self, dataset: Iterable[dict]) -> Iterator:
        """Standard GluonTS Predictor generator yielding `QuantileForecast` objects."""
        from gluonts.model.forecast import QuantileForecast

        pending_entries = []
        pending_1d_arrays: list[np.ndarray] = []
        pending_meta: list[tuple[int, int]] = []  # (entry_idx, n_channels)

        def _flush_pending():
            if not pending_1d_arrays:
                return []
            outs = []
            for s in range(0, len(pending_1d_arrays), self.batch_size):
                outs.append(self._forecast_1d_batch(pending_1d_arrays[s : s + self.batch_size]))
            all_preds = np.concatenate(outs, axis=0)  # [Total_Ch, pred_len, 10]

            forecasts = []
            cursor = 0
            for e_idx, n_ch in pending_meta:
                ent = pending_entries[e_idx]
                start_date = ent["start"] + ent["target"].shape[-1]
                item_id = ent.get("item_id", None)
                if n_ch == 1:
                    # Shape: (10, pred_len)
                    arr = all_preds[cursor].T
                else:
                    # Multivariate shape: (10, pred_len, D)
                    arr = np.transpose(all_preds[cursor : cursor + n_ch], (2, 1, 0))
                cursor += n_ch
                forecasts.append(
                    QuantileForecast(
                        forecast_arrays=arr,
                        forecast_keys=FORECAST_KEYS,
                        start_date=start_date,
                        item_id=item_id,
                    )
                )
            pending_entries.clear()
            pending_1d_arrays.clear()
            pending_meta.clear()
            return forecasts

        for entry in dataset:
            tgt = np.asarray(entry["target"], dtype=np.float32)
            has_fdr = (
                self.enable_adapter
                and tgt.ndim == 1
                and "feat_dynamic_real" in entry
                and entry["feat_dynamic_real"] is not None
                and self.prediction_length <= self.max_single_step_pred
            )
            if has_fdr:
                for fc in _flush_pending():
                    yield fc
                pred_10 = self._forecast_single_with_covariates(tgt, entry["feat_dynamic_real"])
                yield QuantileForecast(
                    forecast_arrays=pred_10.T,
                    forecast_keys=FORECAST_KEYS,
                    start_date=entry["start"] + len(tgt),
                    item_id=entry.get("item_id", None),
                )
                continue

            e_idx = len(pending_entries)
            pending_entries.append(entry)
            if tgt.ndim == 1:
                pending_1d_arrays.append(tgt)
                pending_meta.append((e_idx, 1))
            else:
                # Multivariate target [D, L]
                for ch in range(tgt.shape[0]):
                    pending_1d_arrays.append(tgt[ch])
                pending_meta.append((e_idx, tgt.shape[0]))

            if len(pending_1d_arrays) >= self.batch_size:
                for fc in _flush_pending():
                    yield fc

        for fc in _flush_pending():
            yield fc
