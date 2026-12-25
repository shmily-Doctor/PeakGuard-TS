"""
CS-PeakPlug: Lightweight, Leakage-Free, Backbone-Agnostic Peak-Preserving Imputation Plugin
for PyPOTS 2.1 (SAITS and iTransformer), zero modification to site-packages.

Implements all 3 fixes verified against PyPOTS 2.1 source code (20261222_方法线B重新预注册方案_v2_1.md):
1. Subclasses _SAITS and _iTransformer cores to cleanly separate ORT (standard equal-weight MAE
   on base channels :d_base) from MIT (AsymTailMITLoss ONLY on indicating_mask target channels
   when use_c3=True) and validation_metric (standard MSE strictly on :d_base).
2. Subclasses SAITS and iTransformer fit() to inject CrossSiteBlockMITDataset with deterministic
   per-(seed, sample_call, idx) RNG + seeded DataLoader shuffle generator -> 100% bit-exact
   reproducibility across repeated runs. When C1=C2=C3=False, falls back to exact DatasetForSAITS
   to reproduce Vanilla v2 baseline within <1e-4.
3. Single shared compute_c2_context_np() function used identically across train (post-masking),
   validation (post-MCAR20-masking, indicating_mask[:,-4:]=0), and test (impute() post-masking,
   slicing [:d_base] on output).
"""

from typing import Optional, Union
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from pygrinder import fill_and_get_mask_torch
from pypots.imputation.saits.core import _SAITS
from pypots.imputation.saits.model import SAITS
from pypots.imputation.saits.data import DatasetForSAITS
from pypots.imputation.itransformer.core import _iTransformer
from pypots.imputation.itransformer.model import iTransformer
from pypots.nn.modules.loss import Criterion, MAE, MSE
from pypots.optim.adam import Adam
from pypots.optim.base import Optimizer


def compute_c2_context_np(
    X_masked_base: np.ndarray,
    z_p90_per_station: np.ndarray,
    n_stations: int,
    n_feat_per_station: int,
) -> np.ndarray:
    """
    Causal, leakage-free online cross-site extreme context from ALREADY-MASKED input.
    X_masked_base: (..., L, S*F) with NaNs at missing positions.
    z_p90_per_station: (S,) standardized training-set P90 thresholds.
    Returns: (..., L, 4) float32 with [c_mean, c_max, c_exceed_p90, c_online_ratio], zero NaNs.
    """
    orig_shape = X_masked_base.shape
    L = orig_shape[-2]
    D = orig_shape[-1]
    assert D == n_stations * n_feat_per_station, f"D={D} != {n_stations}*{n_feat_per_station}"

    flat = X_masked_base.reshape(-1, L, n_stations, n_feat_per_station)
    target_z = flat[:, :, :, 0]  # (B, L, S) target variable (PM2.5 or Load_kW)
    obs = ~np.isnan(target_z)    # (B, L, S)
    n_online = obs.sum(axis=-1).astype(np.float32)  # (B, L)
    has_online = n_online > 0

    safe_sum = np.where(obs, target_z, 0.0).sum(axis=-1)
    c_mean = np.where(has_online, safe_sum / np.maximum(n_online, 1.0), 0.0)

    neg_inf_filled = np.where(obs, target_z, -1e9)
    raw_max = neg_inf_filled.max(axis=-1)
    c_max = np.where(has_online, raw_max, 0.0)

    exceed = obs & (target_z >= z_p90_per_station[None, None, :])
    c_exceed = np.where(has_online, exceed.sum(axis=-1) / np.maximum(n_online, 1.0), 0.0)

    c_online_ratio = n_online / float(n_stations)

    ctx = np.stack([c_mean, c_max, c_exceed, c_online_ratio], axis=-1).astype(np.float32)
    return ctx.reshape(*orig_shape[:-1], 4)


def append_c2_to_windows_np(
    X_masked_win: np.ndarray,
    z_p90_per_station: np.ndarray,
    n_stations: int,
    n_feat_per_station: int,
) -> np.ndarray:
    ctx = compute_c2_context_np(X_masked_win, z_p90_per_station, n_stations, n_feat_per_station)
    return np.concatenate([X_masked_win, ctx], axis=-1).astype(np.float32)


def prepare_val_set_for_plug(
    val_win_masked_base: np.ndarray,
    val_win_ori_base: np.ndarray,
    use_c2: bool,
    z_p90_per_station: np.ndarray,
    n_stations: int,
    n_feat_per_station: int,
) -> dict:
    """
    Prepare val_set ensuring identical MCAR(0.2) base validation mask across Vanilla and all variants.
    When use_c2=True, appends 4 C2 columns computed ONLY from val_win_masked_base to BOTH X and X_ori
    so indicating_mask = obs(X_ori) - obs(X) is identically 0 on the 4 C2 columns!
    """
    if not use_c2:
        return {"X": val_win_masked_base, "X_ori": val_win_ori_base}
    ctx = compute_c2_context_np(val_win_masked_base, z_p90_per_station, n_stations, n_feat_per_station)
    # Put identical non-NaN ctx in both X and X_ori -> indicating_mask[:, :, -4:] == 0
    X_val = np.concatenate([val_win_masked_base, ctx], axis=-1).astype(np.float32)
    X_ori_val = np.concatenate([val_win_ori_base, ctx], axis=-1).astype(np.float32)
    return {"X": X_val, "X_ori": X_ori_val}


class CrossSiteBlockMITDataset(Dataset):
    """
    Deterministic, reproducible dynamic training dataset supporting C1 (50% Cross-Site Block + 50% MCAR)
    and C2 (post-masking online cross-site extreme context).
    Strictly excludes natural NaNs from indicating_mask.
    """

    def __init__(
        self,
        X_train_base: np.ndarray,
        n_stations: int,
        n_feat_per_station: int,
        use_c1: bool,
        use_c2: bool,
        z_p90_per_station: np.ndarray,
        seed: int = 42,
        mcar_rate: float = 0.2,
        block_prob: float = 0.5,
        block_lens: tuple = (6, 12, 24),
    ):
        super().__init__()
        self.X_base = X_train_base.astype(np.float32)
        self.N, self.L, self.D_base = self.X_base.shape
        self.S = n_stations
        self.F = n_feat_per_station
        assert self.D_base == self.S * self.F
        self.use_c1 = use_c1
        self.use_c2 = use_c2
        self.z_p90 = z_p90_per_station.astype(np.float32)
        self.seed = int(seed)
        self.mcar_rate = float(mcar_rate)
        self.block_prob = float(block_prob)
        self.block_lens = tuple(block_lens)
        self._sample_calls = np.zeros(self.N, dtype=np.int64)
        self.min_k = max(1, int(round(self.S * 0.4)))
        self.max_k = min(self.S, int(round(self.S * 0.6)))

    def reset_calls(self):
        self._sample_calls[:] = 0

    def __len__(self):
        return self.N

    def _inject_mask(self, x_ori: np.ndarray, rng: np.random.Generator):
        x_m = x_ori.copy()
        is_block = False
        b_len = 0
        n_drop_st = 0
        if self.use_c1 and (rng.random() < self.block_prob):
            is_block = True
            b_len = int(rng.choice(self.block_lens))
            t0 = int(rng.integers(0, max(1, self.L - b_len + 1)))
            k = int(rng.integers(self.min_k, self.max_k + 1))
            n_drop_st = k
            st_idx = rng.choice(self.S, size=k, replace=False)
            x_3d = x_m.reshape(self.L, self.S, self.F)
            x_3d[t0 : t0 + b_len, st_idx, :] = np.nan
            x_m = x_3d.reshape(self.L, self.D_base)
        else:
            obs = ~np.isnan(x_m)
            drop = (rng.random(x_m.shape) < self.mcar_rate) & obs
            x_m[drop] = np.nan
        return x_m, is_block, b_len, n_drop_st

    def __getitem__(self, idx: int):
        call_no = int(self._sample_calls[idx])
        self._sample_calls[idx] += 1
        rng = np.random.default_rng(self.seed * 1_000_003 + call_no * 10_007 + int(idx))

        x_ori_base = self.X_base[idx].copy()
        x_masked_base, _, _, _ = self._inject_mask(x_ori_base, rng)

        if self.use_c2:
            ctx = compute_c2_context_np(x_masked_base, self.z_p90, self.S, self.F)  # (L, 4)
            x_masked_full = np.concatenate([x_masked_base, ctx], axis=-1)
            # Identical non-NaN ctx in x_ori_full -> indicating_mask[:, -4:] == 0
            x_ori_full = np.concatenate([x_ori_base, ctx], axis=-1)
        else:
            x_masked_full = x_masked_base
            x_ori_full = x_ori_base

        X_t, missing_mask = fill_and_get_mask_torch(torch.from_numpy(x_masked_full))
        X_ori_t, X_ori_missing_mask = fill_and_get_mask_torch(torch.from_numpy(x_ori_full))
        # indicating_mask == 1 ONLY where originally observed AND artificially masked
        indicating_mask = (X_ori_missing_mask - missing_mask).to(torch.float32)

        return [torch.tensor(idx), X_t, missing_mask, X_ori_t, indicating_mask]


def compute_base_mae(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, d_base: int) -> torch.Tensor:
    p = pred[:, :, :d_base]
    t = target[:, :, :d_base]
    m = mask[:, :, :d_base]
    return torch.sum(torch.abs(p - t) * m) / (torch.sum(m) + 1e-9)


def compute_base_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, d_base: int) -> torch.Tensor:
    p = pred[:, :, :d_base]
    t = target[:, :, :d_base]
    m = mask[:, :, :d_base]
    return torch.sum(((p - t) ** 2) * m) / (torch.sum(m) + 1e-9)


class AsymTailMITLoss(nn.Module):
    """
    C3: Asymmetric tail-preserving MIT loss ONLY on indicating_mask of base channels (:d_base).
    Target channels s*F receive asymmetric penalty w = 1 + alpha * ReLU(X_ori - z_q) * 1[pred < X_ori];
    non-target auxiliary channels keep weight 1.0.
    """

    def __init__(self, d_base: int, target_cols: list, z_q_per_station: np.ndarray, alpha: float):
        super().__init__()
        self.d_base = int(d_base)
        self.alpha = float(alpha)
        is_target = torch.zeros(1, 1, d_base, dtype=torch.float32)
        z_q_full = torch.zeros(1, 1, d_base, dtype=torch.float32)
        for s_idx, col in enumerate(target_cols):
            is_target[0, 0, col] = 1.0
            z_q_full[0, 0, col] = float(z_q_per_station[s_idx])
        self.register_buffer("is_target", is_target)
        self.register_buffer("z_q_full", z_q_full)
        # Diagnostics recorded on latest forward pass for smoke-test audit
        self.last_stats = {}

    def forward(self, pred: torch.Tensor, target: torch.Tensor, indicating_mask: torch.Tensor) -> torch.Tensor:
        p = pred[:, :, : self.d_base]
        t = target[:, :, : self.d_base]
        m = indicating_mask[:, :, : self.d_base]

        if self.alpha <= 0.0:
            return torch.sum(torch.abs(p - t) * m) / (torch.sum(m) + 1e-9)

        under = (p < t).to(torch.float32)
        excess = torch.relu(t - self.z_q_full)
        weights = 1.0 + self.alpha * self.is_target * excess * under
        active_w = weights[m > 0.5]
        if active_w.numel() > 0:
            self.last_stats = {
                "n_masked_pts": int(active_w.numel()),
                "n_weighted_pts": int((active_w > 1.0001).sum().item()),
                "max_weight": round(float(active_w.max().item()), 4),
                "mean_weight": round(float(active_w.mean().item()), 4),
            }
        return torch.sum(weights * torch.abs(p - t) * m) / (torch.sum(m) + 1e-9)


class _PlugSAITSCore(_SAITS):
    def __init__(self, d_base: int, use_c3: bool, mit_loss_module: Optional[AsymTailMITLoss], **kwargs):
        super().__init__(**kwargs)
        self.d_base = int(d_base)
        self.use_c3 = bool(use_c3)
        self.mit_loss_module = mit_loss_module

    def forward(self, inputs: dict, calc_criterion: bool = False, **kwargs) -> dict:
        if not calc_criterion:
            return super().forward(inputs, calc_criterion=False, **kwargs)

        results = super().forward(inputs, calc_criterion=False, **kwargs)
        X, missing_mask = inputs["X"], inputs["missing_mask"]
        X_ori, indicating_mask = inputs["X_ori"], inputs["indicating_mask"]
        X_tilde_1, X_tilde_2, X_tilde_3 = results["X_tilde_1"], results["X_tilde_2"], results["X_tilde_3"]

        if self.training:
            ort = (
                compute_base_mae(X_tilde_1, X, missing_mask, self.d_base)
                + compute_base_mae(X_tilde_2, X, missing_mask, self.d_base)
                + compute_base_mae(X_tilde_3, X, missing_mask, self.d_base)
            ) / 3.0
            ORT_loss = self.ORT_weight * ort
            if self.use_c3 and self.mit_loss_module is not None:
                mit = self.mit_loss_module(X_tilde_3, X_ori, indicating_mask)
            else:
                mit = compute_base_mae(X_tilde_3, X_ori, indicating_mask, self.d_base)
            MIT_loss = self.MIT_weight * mit
            results["ORT_loss"] = ORT_loss
            results["MIT_loss"] = MIT_loss
            results["loss"] = ORT_loss + MIT_loss
        else:
            results["metric"] = compute_base_mse(X_tilde_3, X_ori, indicating_mask, self.d_base)
        return results


class _PlugiTransformerCore(_iTransformer):
    def __init__(self, d_base: int, use_c3: bool, mit_loss_module: Optional[AsymTailMITLoss], **kwargs):
        super().__init__(**kwargs)
        self.d_base = int(d_base)
        self.use_c3 = bool(use_c3)
        self.mit_loss_module = mit_loss_module

    def forward(self, inputs: dict, calc_criterion: bool = False, **kwargs) -> dict:
        if not calc_criterion:
            return super().forward(inputs, calc_criterion=False, **kwargs)

        results = super().forward(inputs, calc_criterion=False, **kwargs)
        X, missing_mask = inputs["X"], inputs["missing_mask"]
        X_ori, indicating_mask = inputs["X_ori"], inputs["indicating_mask"]
        reconstruction = results["reconstruction"]

        if self.training:
            ORT_loss = self.ORT_weight * compute_base_mae(reconstruction, X, missing_mask, self.d_base)
            if self.use_c3 and self.mit_loss_module is not None:
                mit = self.mit_loss_module(reconstruction, X_ori, indicating_mask)
            else:
                mit = compute_base_mae(reconstruction, X_ori, indicating_mask, self.d_base)
            MIT_loss = self.MIT_weight * mit
            results["ORT_loss"] = ORT_loss
            results["MIT_loss"] = MIT_loss
            results["loss"] = ORT_loss + MIT_loss
        else:
            results["metric"] = compute_base_mse(reconstruction, X_ori, indicating_mask, self.d_base)
        return results


class PlugSAITS(SAITS):
    def __init__(
        self,
        n_steps: int,
        d_base: int,
        n_stations: int,
        n_feat_per_station: int,
        z_p90_per_station: np.ndarray,
        use_c1: bool = False,
        use_c2: bool = False,
        use_c3: bool = False,
        alpha: float = 1.0,
        seed: int = 42,
        optimizer: Union[Optimizer, type] = Adam,
        **kwargs,
    ):
        self.d_base = int(d_base)
        self.n_stations = int(n_stations)
        self.n_feat_per_station = int(n_feat_per_station)
        self.z_p90_per_station = np.asarray(z_p90_per_station, dtype=np.float32)
        self.use_c1 = bool(use_c1)
        self.use_c2 = bool(use_c2)
        self.use_c3 = bool(use_c3)
        self.alpha = float(alpha)
        self.seed = int(seed)
        n_features_total = self.d_base + (4 if self.use_c2 else 0)

        super().__init__(n_steps=n_steps, n_features=n_features_total, optimizer=optimizer, **kwargs)

        if self.use_c1 or self.use_c2 or self.use_c3:
            target_cols = [s * self.n_feat_per_station for s in range(self.n_stations)]
            mit_mod = AsymTailMITLoss(self.d_base, target_cols, self.z_p90_per_station, self.alpha) if self.use_c3 else None
            self.model = _PlugSAITSCore(
                d_base=self.d_base,
                use_c3=self.use_c3,
                mit_loss_module=mit_mod,
                n_layers=self.n_layers,
                n_steps=self.n_steps,
                n_features=self.n_features,
                d_model=self.d_model,
                n_heads=self.n_heads,
                d_k=self.d_k,
                d_v=self.d_v,
                d_ffn=self.d_ffn,
                dropout=self.dropout,
                attn_dropout=self.attn_dropout,
                diagonal_attention_mask=self.diagonal_attention_mask,
                ORT_weight=self.ORT_weight,
                MIT_weight=self.MIT_weight,
                training_loss=self.training_loss,
                validation_metric=self.validation_metric,
            )
            self._send_model_to_given_device()
            self.optimizer.init_optimizer(self.model.parameters())

    def fit(self, train_set: dict, val_set: Optional[dict] = None, file_type: str = "hdf5") -> None:
        if not (self.use_c1 or self.use_c2):
            # Exact Vanilla DatasetForSAITS path (even if only C3 is active, or pure Vanilla)
            return super().fit(train_set=train_set, val_set=val_set, file_type=file_type)

        train_dataset = CrossSiteBlockMITDataset(
            X_train_base=train_set["X"],
            n_stations=self.n_stations,
            n_feat_per_station=self.n_feat_per_station,
            use_c1=self.use_c1,
            use_c2=self.use_c2,
            z_p90_per_station=self.z_p90_per_station,
            seed=self.seed,
        )
        g = torch.Generator()
        g.manual_seed(self.seed)
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=g,
            num_workers=0,
        )
        val_dataloader = None
        if val_set is not None:
            val_prepped = prepare_val_set_for_plug(
                val_set["X"], val_set["X_ori"], self.use_c2,
                self.z_p90_per_station, self.n_stations, self.n_feat_per_station,
            )
            val_dataset = DatasetForSAITS(val_prepped, return_X_ori=True, return_y=False, file_type=file_type)
            val_dataloader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=0)

        self._train_model(train_dataloader, val_dataloader)
        self.model.load_state_dict(self.best_model_dict)

    def impute(self, test_set: dict, file_type: str = "hdf5", diagonal_attention_mask: bool = True) -> np.ndarray:
        X_in = test_set["X"]
        if self.use_c2:
            X_in = append_c2_to_windows_np(X_in, self.z_p90_per_station, self.n_stations, self.n_feat_per_station)
        out = super().impute({"X": X_in}, file_type=file_type, diagonal_attention_mask=diagonal_attention_mask)
        return out[:, :, : self.d_base]


class PlugiTransformer(iTransformer):
    def __init__(
        self,
        n_steps: int,
        d_base: int,
        n_stations: int,
        n_feat_per_station: int,
        z_p90_per_station: np.ndarray,
        use_c1: bool = False,
        use_c2: bool = False,
        use_c3: bool = False,
        alpha: float = 1.0,
        seed: int = 42,
        optimizer: Union[Optimizer, type] = Adam,
        **kwargs,
    ):
        self.d_base = int(d_base)
        self.n_stations = int(n_stations)
        self.n_feat_per_station = int(n_feat_per_station)
        self.z_p90_per_station = np.asarray(z_p90_per_station, dtype=np.float32)
        self.use_c1 = bool(use_c1)
        self.use_c2 = bool(use_c2)
        self.use_c3 = bool(use_c3)
        self.alpha = float(alpha)
        self.seed = int(seed)
        n_features_total = self.d_base + (4 if self.use_c2 else 0)

        super().__init__(n_steps=n_steps, n_features=n_features_total, optimizer=optimizer, **kwargs)

        if self.use_c1 or self.use_c2 or self.use_c3:
            target_cols = [s * self.n_feat_per_station for s in range(self.n_stations)]
            mit_mod = AsymTailMITLoss(self.d_base, target_cols, self.z_p90_per_station, self.alpha) if self.use_c3 else None
            self.model = _PlugiTransformerCore(
                d_base=self.d_base,
                use_c3=self.use_c3,
                mit_loss_module=mit_mod,
                n_steps=self.n_steps,
                n_features=self.n_features,
                n_layers=self.n_layers,
                d_model=self.d_model,
                n_heads=self.n_heads,
                d_k=self.d_k,
                d_v=self.d_v,
                d_ffn=self.d_ffn,
                dropout=self.dropout,
                attn_dropout=self.attn_dropout,
                ORT_weight=self.ORT_weight,
                MIT_weight=self.MIT_weight,
                training_loss=self.training_loss,
                validation_metric=self.validation_metric,
            )
            self._send_model_to_given_device()
            self.optimizer.init_optimizer(self.model.parameters())

    def fit(self, train_set: dict, val_set: Optional[dict] = None, file_type: str = "hdf5") -> None:
        if not (self.use_c1 or self.use_c2):
            return super().fit(train_set=train_set, val_set=val_set, file_type=file_type)

        train_dataset = CrossSiteBlockMITDataset(
            X_train_base=train_set["X"],
            n_stations=self.n_stations,
            n_feat_per_station=self.n_feat_per_station,
            use_c1=self.use_c1,
            use_c2=self.use_c2,
            z_p90_per_station=self.z_p90_per_station,
            seed=self.seed,
        )
        g = torch.Generator()
        g.manual_seed(self.seed)
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=g,
            num_workers=0,
        )
        val_dataloader = None
        if val_set is not None:
            val_prepped = prepare_val_set_for_plug(
                val_set["X"], val_set["X_ori"], self.use_c2,
                self.z_p90_per_station, self.n_stations, self.n_feat_per_station,
            )
            val_dataset = DatasetForSAITS(val_prepped, return_X_ori=True, return_y=False, file_type=file_type)
            val_dataloader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=0)

        self._train_model(train_dataloader, val_dataloader)
        self.model.load_state_dict(self.best_model_dict)

    def impute(self, test_set: dict, file_type: str = "hdf5") -> np.ndarray:
        X_in = test_set["X"]
        if self.use_c2:
            X_in = append_c2_to_windows_np(X_in, self.z_p90_per_station, self.n_stations, self.n_feat_per_station)
        out = super().impute({"X": X_in}, file_type=file_type)
        return out[:, :, : self.d_base]
