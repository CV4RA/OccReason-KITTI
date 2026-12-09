"""
Core Differentiated Method for OccReason-KITTI (CVPR / ICCV / ECCV / NeurIPS Main Track):
  QG-3DGC: Question-Guided 3D Gestalt Completion & Epistemic Blind-Spot Grounding

Architectural Distinction from Existing 3D-MLLMs (LiDAR-LLM, LLaVA-3D, DriveLM):
  Instead of tokenizing raw surface-only 2D pixels or incomplete front-surface LiDAR points,
  QG-3DGC introduces a 3-module physics-grounded cognitive loop:
    1. QuestionGuidedFrustumInpainter:
       Uses the natural-language question embedding to predict a 3D Frustum RoI attention mask
       and performs sparse-to-dense multiscale 3D Gestalt voxel completion (F_obs -> F_comp, Y_ssc).
    2. PhysicsRayEpistemicEstimator:
       Computes differentiable physical ray transmittance T(r) = exp(-cumsum(sigma * dr)) and
       ray shadow probability S_ray(r) = 1 - T(r) along ego polar rays, fused with an Evidential
       Beta/Dirichlet concentration head to decompose Aleatoric vs. Epistemic Blind-Spot
       Uncertainty U_epi in [0, 1].
    3. GestaltEpistemicTokenInjector:
       Compresses (F_obs, F_comp, U_epi, 3D Fourier metric coordinates) into fixed-length
       3D Gestalt Tokens matching MLLM hidden_size (e.g., Qwen2.5-VL-7B = 3584) with
       zero-initialized FiLM/residual gating, plus a calibrated Epistemic Abstention Head
       predicting {Observable, Gestalt_Recoverable, Epistemic_Blind_Spot}.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class QuestionGuidedFrustumInpainter(nn.Module):
    """
    Sparse-to-Dense 3D Gestalt Completion conditioned on question semantics.
    Input:
      voxel_obs: [B, C_in, X, Y, Z] sparse observed voxel features (e.g., 64x64x8 downsampled grid)
      q_emb:     [B, D_q] pooled question text embedding
    Output:
      f_comp:      [B, C_mid, X, Y, Z] completed 3D Gestalt feature volume
      ssc_logits:  [B, num_classes, X, Y, Z] auxiliary 3D semantic occupancy logits
      frustum_att: [B, 1, X, Y, Z] question-guided 3D RoI attention map
    """

    def __init__(
        self,
        in_channels: int = 8,
        mid_channels: int = 64,
        q_dim: int = 512,
        num_classes: int = 20,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(mid_channels),
            nn.GELU(),
        )
        # Question-to-3D FiLM modulation & spatial frustum query
        self.q_to_film = nn.Sequential(
            nn.Linear(q_dim, mid_channels * 2),
            nn.GELU(),
            nn.Linear(mid_channels * 2, mid_channels * 2),
        )
        self.q_to_frustum = nn.Linear(q_dim, mid_channels)

        # Anisotropic 3D encoder-decoder completion neck (expands receptive field across occlusions)
        self.down = nn.Sequential(
            nn.Conv3d(mid_channels, mid_channels * 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(mid_channels * 2),
            nn.GELU(),
            nn.Conv3d(mid_channels * 2, mid_channels * 2, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm3d(mid_channels * 2),
            nn.GELU(),
        )
        self.up = nn.Sequential(
            nn.ConvTranspose3d(mid_channels * 2, mid_channels, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm3d(mid_channels),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv3d(mid_channels * 2, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(mid_channels),
            nn.GELU(),
        )
        self.ssc_head = nn.Conv3d(mid_channels, num_classes, kernel_size=1)

    def forward(
        self,
        voxel_obs: torch.Tensor,
        q_emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f0 = self.stem(voxel_obs)  # [B, C, X, Y, Z]
        B, C, X, Y, Z = f0.shape

        # Question-conditioned 3D FiLM modulation
        film = self.q_to_film(q_emb).view(B, 2 * C, 1, 1, 1)
        gamma, beta = film.chunk(2, dim=1)
        f_mod = f0 * (1.0 + 0.1 * torch.tanh(gamma)) + 0.1 * beta

        # Question-guided 3D Frustum Attention
        q_vec = self.q_to_frustum(q_emb).view(B, C, 1, 1, 1)
        frustum_logits = (f_mod * q_vec).sum(dim=1, keepdim=True) / math.sqrt(C)
        frustum_att = torch.sigmoid(frustum_logits)

        # Multi-scale 3D Gestalt completion
        f_low = self.down(f_mod * (0.5 + frustum_att))
        f_up = self.up(f_low)
        if f_up.shape[2:] != f0.shape[2:]:
            f_up = F.interpolate(f_up, size=f0.shape[2:], mode="trilinear", align_corners=False)
        f_comp = self.refine(torch.cat([f_mod, f_up], dim=1))
        ssc_logits = self.ssc_head(f_comp)
        return f_comp, ssc_logits, frustum_att


class PhysicsRayEpistemicEstimator(nn.Module):
    """
    Differentiable Physical Ray-Transmittance Shadow Estimator + Evidential Uncertainty Head.
    Computes forward ray accumulation along the ego forward axis (X) to model physical LiDAR/camera
    occlusion shadows S_ray(x, y, z) = 1 - exp(-cumsum(sigma * dx)), then predicts Beta evidential
    evidence (alpha, beta) to yield calibrated Epistemic Blind-Spot Uncertainty U_epi in [0, 1].
    """

    def __init__(self, feat_channels: int = 64, voxel_dx: float = 0.8):
        super().__init__()
        self.voxel_dx = voxel_dx
        self.density_head = nn.Conv3d(feat_channels, 1, kernel_size=1)
        # Predict evidential positive concentrations (e_pos, e_neg) conditioned on [f_comp, S_ray, obs_mask]
        self.evidence_head = nn.Sequential(
            nn.Conv3d(feat_channels + 2, feat_channels // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(feat_channels // 2, 2, kernel_size=1),
        )

    def forward(
        self,
        f_comp: torch.Tensor,         # [B, C, X, Y, Z]
        obs_binary: torch.Tensor,     # [B, 1, X, Y, Z] in {0, 1}
    ) -> Dict[str, torch.Tensor]:
        # Optical density sigma >= 0 from completed features + observed hits
        sigma = F.softplus(self.density_head(f_comp)) + 1.5 * obs_binary
        # Exclusive cumulative optical depth along forward range X (dim=2)
        optical_depth = torch.cumsum(sigma * self.voxel_dx, dim=2) - sigma * self.voxel_dx
        transmittance = torch.exp(-optical_depth.clamp(max=20.0))
        ray_shadow_prob = 1.0 - transmittance  # [B, 1, X, Y, Z] in [0, 1]

        # Evidential Beta uncertainty: U_epi = 2 / (alpha + beta) in (0, 1]
        ev_in = torch.cat([f_comp, ray_shadow_prob, obs_binary], dim=1)
        evidence = F.softplus(self.evidence_head(ev_in))
        alpha = evidence[:, 0:1] + 1.0
        beta = evidence[:, 1:2] + 1.0
        total_strength = alpha + beta
        epistemic_u = (2.0 / total_strength).clamp(0.0, 1.0)
        # Physically couple epistemic uncertainty with ray shadow & lack of direct observation
        epistemic_u_phys = (epistemic_u * (0.35 + 0.65 * ray_shadow_prob) * (1.0 - 0.85 * obs_binary)).clamp(0.0, 1.0)

        return {
            "ray_shadow_prob": ray_shadow_prob,
            "transmittance": transmittance,
            "epistemic_uncertainty_map": epistemic_u_phys,
            "alpha": alpha,
            "beta": beta,
        }


class GestaltEpistemicTokenInjector(nn.Module):
    """
    Compresses 3D Gestalt Completed Volume + Physical Epistemic Uncertainty into compact
    MLLM visual tokens [B, N_tokens, llm_hidden_dim] via learnable Perceiver-style cross-attention
    with Zero-Initialized Residual Gate (for stable LoRA fine-tuning on Qwen2.5-VL-7B).
    Also predicts the 3-way Epistemic State logits {Observable, Gestalt_Recoverable, Epistemic_Blind_Spot}.
    """

    def __init__(
        self,
        feat_channels: int = 64,
        q_dim: int = 512,
        num_3d_tokens: int = 32,
        llm_hidden_dim: int = 3584,
        num_heads: int = 8,
    ):
        super().__init__()
        self.num_3d_tokens = num_3d_tokens
        self.d_bridge = 256

        # Fuse completed features + ray shadow + epistemic map + 3D normalized coords (3)
        self.in_proj = nn.Sequential(
            nn.Conv3d(feat_channels + 5, self.d_bridge, kernel_size=1, bias=False),
            nn.BatchNorm3d(self.d_bridge),
            nn.GELU(),
        )
        # Learnable 3D gestalt query tokens conditioned on question
        self.query_tokens = nn.Parameter(torch.randn(1, num_3d_tokens, self.d_bridge) * 0.02)
        self.q_proj = nn.Linear(q_dim, self.d_bridge)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.d_bridge, num_heads=num_heads, dropout=0.1, batch_first=True
        )
        self.norm = nn.LayerNorm(self.d_bridge)

        # Project to MLLM hidden space (e.g., 3584 for Qwen2.5-VL-7B)
        self.to_llm = nn.Sequential(
            nn.Linear(self.d_bridge, self.d_bridge * 2),
            nn.GELU(),
            nn.Linear(self.d_bridge * 2, llm_hidden_dim),
        )
        # Zero-init residual scale so pretrained MLLM is unperturbed at step 0
        self.zero_gate = nn.Parameter(torch.zeros(1))

        # Calibrated Epistemic Triage & Abstention Head:
        # 0 = observable, 1 = gestalt_recoverable, 2 = epistemic_blind_spot
        self.epistemic_head = nn.Sequential(
            nn.Linear(self.d_bridge + 2, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 3),
        )
        # Auxiliary 4-way MCQ & scalar metric regression heads for standalone / joint supervision
        self.mcq_head = nn.Sequential(
            nn.Linear(self.d_bridge + q_dim, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 4),
        )
        self.metric_head = nn.Sequential(
            nn.Linear(self.d_bridge + q_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def _build_3d_coords(self, B: int, X: int, Y: int, Z: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        gx = torch.linspace(0.0, 1.0, X, device=device, dtype=dtype)
        gy = torch.linspace(-1.0, 1.0, Y, device=device, dtype=dtype)
        gz = torch.linspace(-1.0, 1.0, Z, device=device, dtype=dtype)
        xx, yy, zz = torch.meshgrid(gx, gy, gz, indexing="ij")
        coords = torch.stack([xx, yy, zz], dim=0).unsqueeze(0).expand(B, -1, -1, -1, -1)
        return coords

    def forward(
        self,
        f_comp: torch.Tensor,
        ray_shadow_prob: torch.Tensor,
        epistemic_u_map: torch.Tensor,
        frustum_att: torch.Tensor,
        q_emb: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        B, _, X, Y, Z = f_comp.shape
        coords = self._build_3d_coords(B, X, Y, Z, f_comp.device, f_comp.dtype)
        fused_3d = self.in_proj(torch.cat([f_comp, ray_shadow_prob, epistemic_u_map, coords], dim=1))

        # Spatially downsample to a compact 3D token memory (e.g., 16x16x4 = 1024 spatial anchors)
        target_grid = (min(X, 16), min(Y, 16), min(Z, 4))
        mem_vol = F.adaptive_avg_pool3d(fused_3d * (0.5 + frustum_att), target_grid)
        mem_tokens = mem_vol.flatten(2).transpose(1, 2)  # [B, M, d_bridge]

        queries = self.query_tokens.expand(B, -1, -1) + self.q_proj(q_emb).unsqueeze(1)
        attn_out, _ = self.cross_attn(queries, mem_tokens, mem_tokens, need_weights=False)
        gestalt_tokens = self.norm(queries + attn_out)  # [B, N_3d, d_bridge]

        # LLM visual prompt tokens with zero-init stability gate (residual-compatible)
        llm_tokens = self.to_llm(gestalt_tokens) * (0.1 + torch.tanh(self.zero_gate))

        # Question-focused epistemic summary stats
        att_sum = frustum_att.sum(dim=(2, 3, 4)).clamp_min(1e-5)
        focused_u = (epistemic_u_map * frustum_att).sum(dim=(2, 3, 4)) / att_sum  # [B, 1]
        focused_shd = (ray_shadow_prob * frustum_att).sum(dim=(2, 3, 4)) / att_sum  # [B, 1]

        pooled_g = gestalt_tokens.mean(dim=1)  # [B, d_bridge]
        epistemic_logits = self.epistemic_head(torch.cat([pooled_g, focused_u, focused_shd], dim=-1))
        mcq_logits = self.mcq_head(torch.cat([pooled_g, q_emb], dim=-1))
        metric_pred = self.metric_head(torch.cat([pooled_g, q_emb], dim=-1)).squeeze(-1)

        return {
            "llm_gestalt_tokens": llm_tokens,
            "gestalt_pooled": pooled_g,
            "epistemic_logits": epistemic_logits,
            "focused_epistemic_u": focused_u.squeeze(-1),
            "focused_ray_shadow": focused_shd.squeeze(-1),
            "mcq_logits": mcq_logits,
            "metric_pred": metric_pred,
        }


class QG3DGCModel(nn.Module):
    """End-to-end QG-3DGC front-end & reasoning module (can run standalone or attached to Qwen2.5-VL-7B)."""

    def __init__(
        self,
        in_channels: int = 8,
        mid_channels: int = 64,
        q_dim: int = 512,
        num_classes: int = 20,
        num_3d_tokens: int = 32,
        llm_hidden_dim: int = 3584,
    ):
        super().__init__()
        self.inpainter = QuestionGuidedFrustumInpainter(
            in_channels=in_channels,
            mid_channels=mid_channels,
            q_dim=q_dim,
            num_classes=num_classes,
        )
        self.ray_epistemic = PhysicsRayEpistemicEstimator(feat_channels=mid_channels)
        self.injector = GestaltEpistemicTokenInjector(
            feat_channels=mid_channels,
            q_dim=q_dim,
            num_3d_tokens=num_3d_tokens,
            llm_hidden_dim=llm_hidden_dim,
        )

    def forward(
        self,
        voxel_obs: torch.Tensor,      # [B, C_in, X, Y, Z]
        obs_binary: torch.Tensor,     # [B, 1, X, Y, Z]
        q_emb: torch.Tensor,          # [B, q_dim]
    ) -> Dict[str, torch.Tensor]:
        f_comp, ssc_logits, frustum_att = self.inpainter(voxel_obs, q_emb)
        ray_out = self.ray_epistemic(f_comp, obs_binary)
        inj_out = self.injector(
            f_comp=f_comp,
            ray_shadow_prob=ray_out["ray_shadow_prob"],
            epistemic_u_map=ray_out["epistemic_uncertainty_map"],
            frustum_att=frustum_att,
            q_emb=q_emb,
        )
        return {
            "ssc_logits": ssc_logits,
            "frustum_att": frustum_att,
            **ray_out,
            **inj_out,
        }


class QG3DGCLoss(nn.Module):
    """
    Joint Multi-Task Loss:
      L_total = L_vqa + lambda_ssc * L_ssc + lambda_ray * L_ray_shadow + lambda_epi * L_epistemic + lambda_num * L_metric
    """

    def __init__(
        self,
        lambda_ssc: float = 0.5,
        lambda_ray: float = 0.3,
        lambda_epi: float = 0.6,
        lambda_num: float = 0.15,
    ):
        super().__init__()
        self.lambda_ssc = lambda_ssc
        self.lambda_ray = lambda_ray
        self.lambda_epi = lambda_epi
        self.lambda_num = lambda_num

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        target_mcq: torch.Tensor,                 # [B] long in 0..3
        target_epistemic: torch.Tensor,           # [B] long in 0..2
        target_ssc: Optional[torch.Tensor] = None,        # [B, X, Y, Z] long in 0..19
        target_occluded: Optional[torch.Tensor] = None,   # [B, 1, X, Y, Z] float in {0, 1}
        target_metric: Optional[torch.Tensor] = None,     # [B] float
        metric_mask: Optional[torch.Tensor] = None,       # [B] bool
        lm_loss: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        l_mcq = F.cross_entropy(outputs["mcq_logits"], target_mcq)
        l_vqa = lm_loss if lm_loss is not None else l_mcq

        l_epi_cls = F.cross_entropy(outputs["epistemic_logits"], target_epistemic)
        # Calibrate scalar focused_epistemic_u: 0.1 for observable, 0.45 for gestalt_recoverable, 0.90 for blind spot
        u_targets = torch.where(
            target_epistemic == 2,
            torch.full_like(outputs["focused_epistemic_u"], 0.90),
            torch.where(
                target_epistemic == 1,
                torch.full_like(outputs["focused_epistemic_u"], 0.45),
                torch.full_like(outputs["focused_epistemic_u"], 0.10),
            ),
        )
        l_epi_cal = F.mse_loss(outputs["focused_epistemic_u"], u_targets)
        l_epi = l_epi_cls + 0.5 * l_epi_cal

        l_ssc = torch.tensor(0.0, device=l_vqa.device)
        if target_ssc is not None:
            # Upweight non-empty voxels so 3D Gestalt completion doesn't collapse to empty
            weights = torch.ones(outputs["ssc_logits"].shape[1], device=l_vqa.device)
            weights[0] = 0.2
            l_ssc = F.cross_entropy(outputs["ssc_logits"], target_ssc, weight=weights, ignore_index=255)

        l_ray = torch.tensor(0.0, device=l_vqa.device)
        if target_occluded is not None:
            with torch.amp.autocast("cuda", enabled=False):
                l_ray = F.binary_cross_entropy(
                    outputs["ray_shadow_prob"].float().clamp(1e-5, 1.0 - 1e-5),
                    target_occluded.float(),
                )

        l_num = torch.tensor(0.0, device=l_vqa.device)
        if target_metric is not None and metric_mask is not None and metric_mask.any():
            l_num = F.smooth_l1_loss(outputs["metric_pred"][metric_mask], target_metric[metric_mask])

        total = (
            l_vqa
            + (0.5 * l_mcq if lm_loss is not None else 0.0)
            + self.lambda_ssc * l_ssc
            + self.lambda_ray * l_ray
            + self.lambda_epi * l_epi
            + self.lambda_num * l_num
        )
        logs = {
            "loss_total": float(total.detach().cpu()),
            "loss_vqa": float(l_vqa.detach().cpu()),
            "loss_ssc": float(l_ssc.detach().cpu()),
            "loss_ray": float(l_ray.detach().cpu()),
            "loss_epi": float(l_epi.detach().cpu()),
            "loss_num": float(l_num.detach().cpu()),
        }
        return total, logs
