from __future__ import annotations

from typing import Optional

import torch
from torch import nn


def activation_layer(name: str) -> nn.Module:
    name = str(name).lower().strip()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    if name == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.01)
    raise ValueError("activation must be one of {'relu', 'gelu', 'silu', 'leaky_relu'}.")


def mlp(
    dims: list[int],
    dropout: float,
    use_batchnorm: bool,
    activation: str,
    final_activation: bool = False,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    for idx in range(len(dims) - 1):
        in_dim = int(dims[idx])
        out_dim = int(dims[idx + 1])
        is_last = idx == len(dims) - 2
        layers.append(nn.Linear(in_dim, out_dim))
        if not is_last or final_activation:
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(out_dim))
            layers.append(activation_layer(activation))
            if float(dropout) > 0.0:
                layers.append(nn.Dropout(float(dropout)))
    return nn.Sequential(*layers)


class ReliabilityAwareMultiViewTokenDTA(nn.Module):
    def __init__(
        self,
        drug_dim: int,
        protein_dim: int,
        token_dim: int,
        num_views: int,
        reliability_dim: int,
        token_hidden_dim: int,
        token_output_dim: int,
        gamma: float,
        gamma_learnable: bool,
        residual_clip_value: float,
        residual_clip_mode: str,
        no_gate: bool,
        hard_zero_support_mask: bool,
        zero_support_stat_index: int,
        quality_zmask_enabled: bool,
        quality_gate_mode: str,
        quality_zmask_mean: Optional[list[float]],
        quality_zmask_std: Optional[list[float]],
        quality_zmask_min_threshold: float,
        quality_zmask_single_support_penalty: bool,
        quality_zmask_single_support_penalty_value: float,
        quality_zmask_eps: float,
        dropout: float,
        use_batchnorm: bool,
        activation: str,
    ) -> None:
        super().__init__()
        self.num_views = int(num_views)
        self.token_dim = int(token_dim)
        self.reliability_dim = int(reliability_dim)
        self.no_gate = bool(no_gate)
        self.residual_clip_value = float(residual_clip_value)
        self.residual_clip_mode = str(residual_clip_mode).lower().strip()
        self.hard_zero_support_mask = bool(hard_zero_support_mask)
        self.zero_support_stat_index = int(zero_support_stat_index)
        self.quality_zmask_enabled = bool(quality_zmask_enabled)
        self.quality_gate_mode = str(quality_gate_mode).lower().strip()
        self.quality_zmask_min_threshold = float(quality_zmask_min_threshold)
        self.quality_zmask_single_support_penalty = bool(quality_zmask_single_support_penalty)
        self.quality_zmask_single_support_penalty_value = float(quality_zmask_single_support_penalty_value)
        self.quality_zmask_eps = float(quality_zmask_eps)
        q_mean = torch.zeros((self.num_views,), dtype=torch.float32)
        q_std = torch.ones((self.num_views,), dtype=torch.float32)
        if quality_zmask_mean is not None and len(quality_zmask_mean) == self.num_views:
            q_mean = torch.as_tensor(quality_zmask_mean, dtype=torch.float32)
        if quality_zmask_std is not None and len(quality_zmask_std) == self.num_views:
            q_std = torch.as_tensor(quality_zmask_std, dtype=torch.float32).clamp_min(1e-6)
        self.register_buffer("quality_zmask_mean", q_mean)
        self.register_buffer("quality_zmask_std", q_std)
        self.drug_proj = mlp([int(drug_dim), 256], dropout, use_batchnorm, activation, final_activation=True)
        self.protein_proj = mlp([int(protein_dim), 256], dropout, use_batchnorm, activation, final_activation=True)
        self.base_head = mlp([256 * 4, 512, 256, 128, 1], dropout, use_batchnorm, activation)
        self.view_encoders = nn.ModuleList(
            [
                mlp(
                    [self.token_dim, int(token_hidden_dim), int(token_output_dim)],
                    dropout,
                    False,
                    activation,
                    final_activation=True,
                )
                for _ in range(self.num_views)
            ]
        )
        self.delta_heads = nn.ModuleList([nn.Linear(int(token_output_dim), 1) for _ in range(self.num_views)])
        gate_input_dim = int(token_output_dim) + 256 * 4 + self.reliability_dim
        self.gate_heads = nn.ModuleList(
            [
                mlp([gate_input_dim, 128, 32, 1], dropout, False, activation)
                for _ in range(self.num_views)
            ]
        )
        gamma_tensor = torch.full((self.num_views,), float(gamma), dtype=torch.float32)
        if gamma_learnable:
            self.gamma = nn.Parameter(gamma_tensor)
        else:
            self.register_buffer("gamma", gamma_tensor)
        self._last_output: dict[str, torch.Tensor] = {}

    def forward(
        self,
        drug_emb: torch.Tensor,
        protein_emb: torch.Tensor,
        view_tokens: torch.Tensor,
        reliability: torch.Tensor,
    ) -> torch.Tensor:
        details = self.forward_details(drug_emb, protein_emb, view_tokens, reliability)
        return details["pred"]

    def forward_details(
        self,
        drug_emb: torch.Tensor,
        protein_emb: torch.Tensor,
        view_tokens: torch.Tensor,
        reliability: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if view_tokens.ndim != 3:
            raise ValueError("view_tokens must have shape [batch, num_views, token_dim].")
        if view_tokens.shape[1] != self.num_views or view_tokens.shape[2] != self.token_dim:
            raise ValueError(
                "view_tokens shape mismatch: "
                f"expected views={self.num_views} token_dim={self.token_dim}, got {tuple(view_tokens.shape)}"
            )
        if reliability.ndim != 2 or reliability.shape[1] != self.reliability_dim:
            raise ValueError(
                f"reliability shape mismatch: expected dim={self.reliability_dim}, got {tuple(reliability.shape)}"
            )
        drug_z = self.drug_proj(drug_emb)
        protein_z = self.protein_proj(protein_emb)
        pair_feature = torch.cat([drug_z, protein_z, drug_z * protein_z, torch.abs(drug_z - protein_z)], dim=1)
        base_pred = self.base_head(pair_feature).squeeze(-1)
        alphas = []
        deltas = []
        for idx, encoder in enumerate(self.view_encoders):
            h = encoder(view_tokens[:, idx, :])
            delta = self.delta_heads[idx](h).squeeze(-1)
            if self.no_gate:
                alpha = torch.ones_like(delta)
            else:
                gate_input = torch.cat([h, pair_feature, reliability], dim=1)
                alpha = torch.sigmoid(self.gate_heads[idx](gate_input)).squeeze(-1)
            alphas.append(alpha)
            deltas.append(delta)
        alpha_tensor = torch.stack(alphas, dim=1)
        gate_raw = alpha_tensor
        delta_tensor = torch.stack(deltas, dim=1)
        alpha_before_quality = alpha_tensor
        support_count = view_tokens[:, :, 6].clamp_min(0.0)
        has_support = (support_count > 0.0).to(dtype=alpha_tensor.dtype)
        if self.hard_zero_support_mask:
            zero_flag = view_tokens[:, :, self.zero_support_stat_index].clamp(0.0, 1.0)
            alpha_before_quality = alpha_before_quality * (1.0 - zero_flag)
        raw_quality = self._quality_zmask_raw_quality(view_tokens)
        normalized_quality = (raw_quality - self.quality_zmask_mean.view(1, -1)) / self.quality_zmask_std.view(1, -1)
        if self.quality_zmask_enabled:
            if self.quality_gate_mode == "hard":
                quality_gate = (normalized_quality >= self.quality_zmask_min_threshold).to(dtype=alpha_tensor.dtype)
            else:
                quality_gate = torch.sigmoid(normalized_quality)
            quality_gate = quality_gate * has_support
            alpha_tensor = alpha_before_quality * quality_gate
        else:
            quality_gate = torch.ones_like(alpha_tensor)
            alpha_tensor = alpha_before_quality
        gamma = self.gamma.view(1, -1).to(dtype=delta_tensor.dtype, device=delta_tensor.device)
        scaled_delta = gamma * delta_tensor
        unbounded_view_contribution = alpha_tensor * scaled_delta
        unbounded_residual = unbounded_view_contribution.sum(dim=1)
        residual = self._bound_residual(unbounded_residual)
        nonzero_residual = torch.abs(unbounded_residual) > 1e-12
        shrink = torch.where(
            nonzero_residual,
            residual / torch.where(nonzero_residual, unbounded_residual, torch.ones_like(unbounded_residual)),
            torch.ones_like(residual),
        )
        view_contribution = unbounded_view_contribution * shrink.view(-1, 1)
        pred = base_pred + residual
        self._last_output = {
            "pred": pred,
            "base_pred": base_pred,
            "gate_raw": gate_raw,
            "residual_shrink_factor": shrink,
            "alpha": alpha_tensor,
            "alpha_before_quality": alpha_before_quality,
            "alpha_after_quality": alpha_tensor,
            "delta": delta_tensor,
            "scaled_delta": scaled_delta,
            "unbounded_view_contribution": unbounded_view_contribution,
            "unbounded_residual": unbounded_residual,
            "residual": residual,
            "raw_quality": raw_quality,
            "normalized_quality": normalized_quality,
            "quality_gate": quality_gate,
            "has_support": has_support,
            "view_contribution": view_contribution,
        }
        return self._last_output

    def last_output(self) -> dict[str, torch.Tensor]:
        return self._last_output

    def _bound_residual(self, residual: torch.Tensor) -> torch.Tensor:
        clip = float(self.residual_clip_value)
        mode = self.residual_clip_mode
        if clip <= 0.0 or mode in {"", "none", "off", "false"}:
            return residual
        if mode == "hard":
            return residual.clamp(min=-clip, max=clip)
        if mode == "tanh":
            clip_tensor = torch.as_tensor(clip, dtype=residual.dtype, device=residual.device)
            return clip_tensor * torch.tanh(residual / clip_tensor)
        raise ValueError("residual_clip_mode must be one of {'none', 'hard', 'tanh'}.")

    def _quality_zmask_raw_quality(self, tokens: torch.Tensor) -> torch.Tensor:
        support = tokens[:, :, 6].clamp_min(0.0)
        valid_ratio = tokens[:, :, 7].clamp_min(0.0)
        sim_mean = tokens[:, :, 9].clamp_min(0.0)
        sim_max = tokens[:, :, 8].clamp_min(0.0)
        sim_score = torch.where(sim_mean > 0.0, sim_mean, sim_max)
        affinity_std = torch.sqrt(tokens[:, :, 10].clamp_min(0.0))
        consistency = 1.0 / (affinity_std + self.quality_zmask_eps)
        if self.quality_zmask_single_support_penalty:
            consistency = torch.where(
                support <= 1.0,
                torch.full_like(consistency, self.quality_zmask_single_support_penalty_value),
                consistency,
            )
        quality = torch.log1p(support) * valid_ratio * sim_score * consistency
        return torch.where(support > 0.0, quality, torch.zeros_like(quality))


class RABaseOnly(nn.Module):
    def __init__(self, drug_dim, protein_dim, dropout, use_batchnorm, activation):
        super().__init__()
        self.drug_proj = mlp([drug_dim, 256], dropout, use_batchnorm, activation, final_activation=True)
        self.protein_proj = mlp([protein_dim, 256], dropout, use_batchnorm, activation, final_activation=True)
        self.base_head = mlp([1024, 512, 256, 128, 1], dropout, use_batchnorm, activation)
    def forward(self, drug_emb, protein_emb, metapath=None):
        d, p = self.drug_proj(drug_emb), self.protein_proj(protein_emb)
        return self.base_head(torch.cat([d, p, d*p, torch.abs(d-p)], dim=1)).squeeze(-1)
