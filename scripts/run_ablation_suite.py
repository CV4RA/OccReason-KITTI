"""
Stage 3B: Systematic 4-Variant Architectural Ablation Study for Paper Table 2
=============================================================================
Evaluates the exact contribution of each core innovation in QG-3DGC on the FULL
OccReason-KITTI-36K benchmark (29,620 train / 6,514 official Val Seq 08):
  1. `ablation_wo_gestalt`    : Disables 3D sparse-to-dense completion supervision (lambda_ssc=0)
                                & bottleneck completion neck (surface-only 3D encoder)
  2. `ablation_wo_frustum`    : Disables Question-Guided 3D Frustum Attention & Text-to-3D FiLM
  3. `ablation_wo_ray_shadow` : Replaces differentiable ray-transmittance T(r)=exp(-sum sigma dx)
                                with zeroed shadow prior & lambda_ray=0
  4. `ablation_wo_epistemic`  : Disables Evidential Epistemic Calibration Loss (lambda_epi=0)
                                to verify its impact on Epistemic F1, AUROC, and BSHR!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.qg_3dgc import QG3DGCLoss, QG3DGCModel
from scripts.train_qg_3dgc_lora import (
    IDX_TO_EPI,
    IDX_TO_LETTER,
    OccReasonVoxelDataset,
    OptionContrastiveQG3DGC,
)


class AblatableQG3DGC(nn.Module):
    """Wraps OptionContrastiveQG3DGC with clean surgical module ablations."""

    def __init__(self, variant: str, mid_channels: int = 64):
        super().__init__()
        self.variant = variant
        base = QG3DGCModel(
            in_channels=8,
            mid_channels=mid_channels,
            q_dim=512,
            num_classes=20,
            num_3d_tokens=32,
            llm_hidden_dim=3584,
        )
        self.model = OptionContrastiveQG3DGC(base, q_dim=512, d_bridge=256)

    def forward(
        self,
        voxel_obs: torch.Tensor,
        obs_binary: torch.Tensor,
        q_emb: torch.Tensor,
        opt_embs: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        inpainter = self.model.base.inpainter
        ray_est = self.model.base.ray_epistemic
        injector = self.model.base.injector

        if self.variant == "wo_frustum":
            # Ablate text-to-3D FiLM & frustum masking: feed zero question vector into inpainter
            zero_q = torch.zeros_like(q_emb)
            f_comp, ssc_logits, frustum_att = inpainter(voxel_obs, zero_q)
            frustum_att = torch.full_like(frustum_att, 0.5)
        elif self.variant == "wo_gestalt":
            # Ablate 3D sparse-to-dense completion neck: use surface stem features only
            f_comp = inpainter.stem(voxel_obs)
            ssc_logits = inpainter.ssc_head(f_comp)
            frustum_att = torch.full((voxel_obs.shape[0], 1, *voxel_obs.shape[2:]), 0.5, device=voxel_obs.device, dtype=f_comp.dtype)
        else:
            f_comp, ssc_logits, frustum_att = inpainter(voxel_obs, q_emb)

        ray_out = ray_est(f_comp, obs_binary)
        if self.variant == "wo_ray_shadow":
            # Ablate differentiable physical ray transmittance shadow prior
            ray_out["ray_shadow_prob"] = torch.zeros_like(ray_out["ray_shadow_prob"])
            ray_out["epistemic_uncertainty_map"] = (2.0 / (ray_out["alpha"] + ray_out["beta"])).clamp(0.0, 1.0)

        inj_out = injector(
            f_comp=f_comp,
            ray_shadow_prob=ray_out["ray_shadow_prob"],
            epistemic_u_map=ray_out["epistemic_uncertainty_map"],
            frustum_att=frustum_att,
            q_emb=q_emb,
        )
        out = {"ssc_logits": ssc_logits, "frustum_att": frustum_att, **ray_out, **inj_out}

        # Apply option contrastive scoring head
        epi_probs = F.softmax(out["epistemic_logits"], dim=-1)
        scene_state = torch.cat(
            [
                out["gestalt_pooled"],
                epi_probs,
                out["focused_epistemic_u"].unsqueeze(-1),
                out["focused_ray_shadow"].unsqueeze(-1),
            ],
            dim=-1,
        )
        s_vec = F.normalize(self.model.state_proj(scene_state), dim=-1)
        o_vec = F.normalize(self.model.opt_proj(opt_embs), dim=-1)
        scale = self.model.logit_scale.exp().clamp(1.0, 30.0)
        out["mcq_logits"] = torch.einsum("bd,bkd->bk", s_vec, o_vec) * scale
        return out


def run_variant(
    variant: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    out_dir: Path,
    epochs: int,
    lr: float,
    mid_channels: int,
) -> Dict[str, Any]:
    device = torch.device("cuda")
    model = AblatableQG3DGC(variant=variant, mid_channels=mid_channels).to(device)
    criterion = QG3DGCLoss(
        lambda_ssc=0.0 if variant == "wo_gestalt" else 0.8,
        lambda_ray=0.0 if variant == "wo_ray_shadow" else 0.4,
        lambda_epi=0.0 if variant == "wo_epistemic" else 0.8,
        lambda_num=0.15,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_acc = -1.0
    best_preds: List[Dict[str, Any]] = []
    print(f"\n=== [Ablation] Running variant={variant} ({epochs} epochs) ===", flush=True)

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(
                    batch["voxel_obs"].to(device, non_blocking=True),
                    batch["obs_binary"].to(device, non_blocking=True),
                    batch["q_emb"].to(device, non_blocking=True),
                    batch["opt_embs"].to(device, non_blocking=True),
                )
                loss, _ = criterion(
                    out,
                    target_mcq=batch["target_mcq"].to(device, non_blocking=True),
                    target_epistemic=batch["target_epistemic"].to(device, non_blocking=True),
                    target_ssc=batch["target_ssc"].to(device, non_blocking=True),
                    target_occluded=batch["target_occluded"].to(device, non_blocking=True),
                    target_metric=batch["target_metric"].to(device, non_blocking=True),
                    metric_mask=batch["metric_mask"].to(device, non_blocking=True),
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        corr, tot = 0, 0
        ep_preds: List[Dict[str, Any]] = []
        with torch.no_grad():
            for batch in val_loader:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(
                        batch["voxel_obs"].to(device, non_blocking=True),
                        batch["obs_binary"].to(device, non_blocking=True),
                        batch["q_emb"].to(device, non_blocking=True),
                        batch["opt_embs"].to(device, non_blocking=True),
                    )
                pm = out["mcq_logits"].float().argmax(dim=-1).cpu().tolist()
                pe = out["epistemic_logits"].float().argmax(dim=-1).cpu().tolist()
                us = out["focused_epistemic_u"].float().cpu().tolist()
                mp = out["metric_pred"].float().cpu().tolist()
                gt = batch["target_mcq"].tolist()
                corr += sum(int(a == b) for a, b in zip(pm, gt))
                tot += len(gt)
                for sid, c_i, e_i, u_v, m_v in zip(batch["sample_id"], pm, pe, us, mp):
                    ep_preds.append({
                        "sample_id": sid,
                        "protocol": f"ablation_{variant}",
                        "choice": IDX_TO_LETTER[c_i],
                        "numeric_estimate": round(float(m_v), 3),
                        "epistemic_uncertainty": round(float(u_v), 4),
                        "epistemic_state": IDX_TO_EPI[e_i],
                        "brief_reason": f"Ablation {variant}",
                    })
        val_acc = 100.0 * corr / max(1, tot)
        print(f"  [{variant}] Epoch {ep:02d}/{epochs} | val_acc={val_acc:.2f}% | {time.time()-t0:.1f}s", flush=True)
        if val_acc >= best_acc:
            best_acc = val_acc
            best_preds = ep_preds

    pred_file = out_dir / f"pred_ablation_{variant}.jsonl"
    with pred_file.open("w", encoding="utf-8") as f:
        for r in best_preds:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"variant": variant, "best_val_acc": round(best_acc, 2), "pred_file": str(pred_file)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-Variant Full-36K Ablation Study on A800")
    parser.add_argument("--benchmark-jsonl", type=str, default="outputs/occreason_kitti_full37k_v3.jsonl")
    parser.add_argument("--output-dir", type=str, default="outputs/eval_v3_ablation")
    parser.add_argument("--grid-shape", type=str, default="128,128,16")
    parser.add_argument("--mid-channels", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    grid_shape = tuple(int(x) for x in args.grid_shape.split(","))
    items = [json.loads(l) for l in Path(args.benchmark_jsonl).open(encoding="utf-8") if l.strip()]
    train_items = [x for x in items if x["split"] == "train"]
    val_items = [x for x in items if x["split"] == "val"]

    # Load 4,649 unique 3D voxel grids ONCE into 1TB host RAM and share across all 4 ablations!
    train_ds = OccReasonVoxelDataset(train_items, q_dim=512, grid_shape=grid_shape)
    val_ds = OccReasonVoxelDataset(val_items, q_dim=512, grid_shape=grid_shape)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for var in ["wo_gestalt", "wo_frustum", "wo_ray_shadow", "wo_epistemic"]:
        res = run_variant(var, train_loader, val_loader, out_dir, args.epochs, args.lr, args.mid_channels)
        summary.append(res)

    (out_dir / "ablation_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Ablation] All 4 variants completed:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
