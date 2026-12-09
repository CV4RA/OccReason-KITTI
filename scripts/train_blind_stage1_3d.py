"""
Stage 1 (Zero-Leakage Blind Test): Dual-Head QG-3DGC Pure 3D trained STRICTLY FROM SCRATCH on Seq 00-07.

Key Guarantees:
  1. ZERO Pretrained Checkpoint Leakage: 100% random initialization (NO qg_3dgc_best.pt!).
  2. Strict 3-Way Sequence Assertions: Train={00..07}, Val={08}, Test={09,10} disjoint.
  3. 32GB VRAM Safe Equivalent Training: BF16, micro_bs=6, grad_accum=4 (effective batch=24),
     optional gradient checkpointing on 3D UNet inpainter.
  4. Best checkpoint selected STRICTLY on Val Seq 08.
  5. Single-pass frozen evaluation on Blind Test (Seq 09+10) + Natural-Prevalence Val08 & Test09+10.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.qg_3dgc import QG3DGCModel
from scripts.train_qg_3dgc_lora import (
    LETTER_TO_IDX,
    OptionContrastiveQG3DGC,
    deterministic_text_embedding,
)
from scripts.train_v4_dualhead_3d import (
    DualHeadQG3DGCv4,
    LETTERS,
    VoxelDiskCache,
    compute_aurc,
    parse_prompt_xy_ego,
)

TRAIN_SEQS = {"00", "01", "02", "03", "04", "05", "06", "07"}
VAL_SEQS = {"08"}
TEST_SEQS = {"09", "10"}


def build_text_roi_caches(items: List[Dict[str, Any]]):
    q_cache, opt_cache, roi_cache = {}, {}, {}
    for x in items:
        sid = x["sample_id"]
        opt_str = " ".join(f"{k}: {x['options'][k]}" for k in LETTERS)
        q_cache[sid] = torch.from_numpy(deterministic_text_embedding(f"[{x['task_subtype']}] {x['question']} {opt_str}", 512))
        opt_cache[sid] = torch.from_numpy(
            np.stack([deterministic_text_embedding(f"{x['question']} => {x['options'][k]}", 512) for k in LETTERS], axis=0)
        )
        xc, yc, hw = parse_prompt_xy_ego(x["question"], x["task_subtype"])
        roi_cache[sid] = torch.tensor([xc, yc, hw], dtype=torch.float32)
    return q_cache, opt_cache, roi_cache


@torch.no_grad()
def evaluate_items(
    model: DualHeadQG3DGCv4,
    items: List[Dict[str, Any]],
    vox_cache: VoxelDiskCache,
    q_cache: Dict[str, torch.Tensor],
    opt_cache: Dict[str, torch.Tensor],
    roi_cache: Dict[str, torch.Tensor],
    device: torch.device,
    eval_bs: int = 8,
) -> List[Dict[str, Any]]:
    model.eval()
    preds = []
    for b0 in range(0, len(items), eval_bs):
        batch = items[b0 : b0 + eval_bs]
        f8s, obs = [], []
        for x in batch:
            key = f"{x['sequence_id']}_{x['frame_id']}_{vox_cache.load_gt}"
            f8, ob, _, _ = vox_cache._cache[key] if key in vox_cache._cache else vox_cache._load_one(x)
            f8s.append(f8)
            obs.append(ob)
        v_obs = torch.stack(f8s).to(device, non_blocking=True).float()
        o_bin = torch.stack(obs).to(device, non_blocking=True).float()
        q_emb = torch.stack([q_cache[x["sample_id"]] for x in batch]).to(device, non_blocking=True)
        opt_e = torch.stack([opt_cache[x["sample_id"]] for x in batch]).to(device, non_blocking=True)
        roi_b = torch.stack([roi_cache[x["sample_id"]] for x in batch]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(v_obs, o_bin, q_emb, opt_e, roi_b)
        ch_i = out["mcq_logits"].argmax(dim=-1).cpu().tolist()
        u_envs = out["u_env"].float().cpu().tolist()
        u_env_logits = out["u_env_logit"].float().cpu().tolist()
        u_mods = out["u_model"].float().cpu().tolist()
        p_ents = out["pred_entropy"].float().cpu().tolist()
        m_preds = out["metric_pred"].float().cpu().tolist()
        for x, ci, ue, uel, um, pe, mp in zip(batch, ch_i, u_envs, u_env_logits, u_mods, p_ents, m_preds):
            preds.append({
                "sample_id": x["sample_id"],
                "sequence_id": x["sequence_id"],
                "frame_id": x["frame_id"],
                "task_subtype": x["task_subtype"],
                "choice": LETTERS[ci],
                "u_env": round(float(ue), 5),
                "u_env_logit": round(float(uel), 5),
                "u_model": round(float(um), 5),
                "pred_entropy": round(float(pe), 5),
                "numeric_estimate": round(float(mp), 3),
                "gt_answer": x["answer"],
                "gt_y_env": int(x["geometry_gt"]["y_env"]),
                "sub_cls": x["geometry_gt"].get("sub_cls"),
            })
    return preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="outputs/blind_test_seq09_10")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/blind_seq09_10/stage1_3d_scratch")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--micro-bs", type=int, default=12)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--eval-bs", type=int, default=16)
    parser.add_argument("--grad-ckpt", action="store_true", help="Enable gradient checkpointing on full 3D UNet inpainter")
    parser.add_argument("--grad-ckpt-down", action="store_true", help="Enable gradient checkpointing ONLY on inpainter.down")
    parser.add_argument("--probe-steps", type=int, default=0, help="Run N microbatches and exit (for VRAM probing)")
    args = parser.parse_args()

    out_dir = Path(args.data_dir)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Also keep lightweight symlink/reference inside out_dir/checkpoints if desired
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(42)
    np.random.seed(42)
    rng = random.Random(42)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    all_items = [json.loads(l) for l in (out_dir / "occreason_clean_blind.jsonl").open("r", encoding="utf-8") if l.strip()]
    train_items = [x for x in all_items if x["split"] == "train"]
    val_items = [x for x in all_items if x["split"] == "val"]
    test_items = [x for x in all_items if x["split"] == "test"]

    # STRICT RUNTIME ZERO-OVERLAP ASSERTIONS
    assert {x["sequence_id"] for x in train_items} <= TRAIN_SEQS
    assert {x["sequence_id"] for x in val_items} <= VAL_SEQS
    assert {x["sequence_id"] for x in test_items} <= TEST_SEQS
    assert TRAIN_SEQS.isdisjoint(VAL_SEQS) and TRAIN_SEQS.isdisjoint(TEST_SEQS) and VAL_SEQS.isdisjoint(TEST_SEQS)

    print(
        f"[Stage1 From-Scratch 3D] Train(00-07)={len(train_items)} | Val(08)={len(val_items)} | "
        f"BlindTest(09-10)={len(test_items)} | micro_bs={args.micro_bs} x grad_accum={args.grad_accum} (eff={args.micro_bs*args.grad_accum})",
        flush=True,
    )

    # STRICT FROM-SCRATCH RANDOM INITIALIZATION (NO PRETRAINED CKPT!)
    base_3d = QG3DGCModel(in_channels=8, mid_channels=96, q_dim=512, num_classes=20, num_3d_tokens=32, llm_hidden_dim=3584)
    qg_wrapped = OptionContrastiveQG3DGC(base_3d, q_dim=512, d_bridge=256)
    model = DualHeadQG3DGCv4(qg_wrapped, c_mid=96, q_dim=512, llm_dim=3584).to(device)
    print("  [Init] STRICT RANDOM INITIALIZATION FROM SCRATCH (zero pretrained weights loaded!)", flush=True)

    # Optional gradient checkpointing wrapper on 3D UNet inpainter for 32GB safety
    if args.grad_ckpt:
        orig_fwd = model.wrapped.base.inpainter.forward
        def _ckpt_fwd(voxel_obs, q_emb):
            if model.training:
                return torch.utils.checkpoint.checkpoint(orig_fwd, voxel_obs, q_emb, use_reentrant=False)
            return orig_fwd(voxel_obs, q_emb)
        model.wrapped.base.inpainter.forward = _ckpt_fwd
        print("  [VRAM] Gradient checkpointing ENABLED on full 3D UNet inpainter.", flush=True)
    elif args.grad_ckpt_down:
        orig_down = model.wrapped.base.inpainter.down.forward
        def _ckpt_down(x):
            if model.training:
                return torch.utils.checkpoint.checkpoint(orig_down, x, use_reentrant=False)
            return orig_down(x)
        model.wrapped.base.inpainter.down.forward = _ckpt_down
        print("  [VRAM] Selective gradient checkpointing ENABLED on inpainter.down.", flush=True)

    print("  Pre-encoding text & RoI anchor tensors (Train + Val ONLY during training)...", flush=True)
    probe_slice = slice(0, max(128, args.micro_bs * 16)) if args.probe_steps > 0 else slice(None)
    q_cache, opt_cache, roi_cache = build_text_roi_caches(train_items[probe_slice] + val_items[probe_slice])

    tr_cache = VoxelDiskCache(grid_shape=(128, 128, 16), load_gt=True, max_items=5000)
    va_cache = VoxelDiskCache(grid_shape=(128, 128, 16), load_gt=False, max_items=1500)
    tr_cache.preload_all(train_items[probe_slice], workers=16)
    va_cache.preload_all(val_items[probe_slice], workers=16)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_ep = math.ceil(len(train_items) / (args.micro_bs * args.grad_accum))
    total_steps = args.epochs * steps_per_ep
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    ssc_w = torch.ones(20, device=device)
    ssc_w[0] = 0.2

    best_score = -1.0
    best_epoch = -1
    history = []
    t_total = time.time()

    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        by_fr: Dict[Any, List] = {}
        for x in train_items:
            by_fr.setdefault((x["sequence_id"], x["frame_id"]), []).append(x)
        fr_keys = list(by_fr.keys())
        rng.shuffle(fr_keys)
        ordered_tr = [x for fk in fr_keys for x in by_fr[fk]]
        if args.probe_steps > 0:
            ordered_tr = train_items[: args.micro_bs * args.probe_steps]

        optimizer.zero_grad(set_to_none=True)
        tr_loss_sum, tr_correct, tr_tot = 0.0, 0, 0
        micro_i = 0
        opt_step = 0

        for b0 in range(0, len(ordered_tr), args.micro_bs):
            batch = ordered_tr[b0 : b0 + args.micro_bs]
            f8s, obs, yds, ods = [], [], [], []
            for x in batch:
                key = f"{x['sequence_id']}_{x['frame_id']}_{tr_cache.load_gt}"
                f8, ob, yd, od = tr_cache._cache[key] if key in tr_cache._cache else tr_cache._load_one(x)
                f8s.append(f8); obs.append(ob); yds.append(yd); ods.append(od)
            v_obs = torch.stack(f8s).to(device, non_blocking=True).float()
            o_bin = torch.stack(obs).to(device, non_blocking=True).float()
            y_ssc = torch.stack(yds).to(device, non_blocking=True).long()
            o_ray = torch.stack(ods).to(device, non_blocking=True).float()
            q_emb = torch.stack([q_cache[x["sample_id"]] for x in batch]).to(device, non_blocking=True)
            opt_e = torch.stack([opt_cache[x["sample_id"]] for x in batch]).to(device, non_blocking=True)
            roi_b = torch.stack([roi_cache[x["sample_id"]] for x in batch]).to(device, non_blocking=True)
            t_mcq = torch.tensor([LETTER_TO_IDX[x["answer"]] for x in batch], dtype=torch.long, device=device)
            t_env = torch.tensor([float(x["geometry_gt"]["y_env"]) for x in batch], dtype=torch.float32, device=device)
            is_env = torch.tensor([x["task_subtype"] == "V4-ENV" for x in batch], dtype=torch.bool, device=device)
            t_num = torch.tensor([float((x.get("numeric_gt") or {}).get("value", 0.0)) for x in batch], dtype=torch.float32, device=device)
            has_num = torch.tensor([x.get("numeric_gt") is not None and x["numeric_gt"].get("unit") in {"m", "m3"} for x in batch], dtype=torch.bool, device=device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(v_obs, o_bin, q_emb, opt_e, roi_b)
                l_mcq = F.cross_entropy(out["mcq_logits"], t_mcq)
                w_env = torch.where(is_env, torch.full_like(t_env, 2.5), torch.full_like(t_env, 0.25))
                l_env = (F.binary_cross_entropy_with_logits(out["u_env_logit"].float(), t_env, reduction="none") * w_env).mean()
                with torch.no_grad():
                    is_wrong = (out["mcq_logits"].argmax(dim=-1) != t_mcq).float()
                l_mod = F.binary_cross_entropy_with_logits(out["u_model_logit"].float(), is_wrong)
                l_ssc = F.cross_entropy(out["ssc_logits"], y_ssc, weight=ssc_w, ignore_index=255)
                with torch.amp.autocast("cuda", enabled=False):
                    l_ray = F.binary_cross_entropy(out["ray_shadow_prob"].float().clamp(1e-5, 1.0 - 1e-5), o_ray.float())
                l_num = F.smooth_l1_loss(out["metric_pred"][has_num], t_num[has_num]) if has_num.any() else torch.tensor(0.0, device=device)
                loss = l_mcq + 0.8 * l_env + 0.6 * l_mod + 0.35 * l_ssc + 0.25 * l_ray + 0.15 * l_num

            (loss / args.grad_accum).backward()
            micro_i += 1
            done = min(b0 + args.micro_bs, len(ordered_tr))
            if micro_i % args.grad_accum == 0 or done == len(ordered_tr):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

            tr_loss_sum += float(loss.detach().cpu()) * len(batch)
            tr_correct += int((out["mcq_logits"].argmax(dim=-1) == t_mcq).sum().item())
            tr_tot += len(batch)

            if opt_step > 0 and opt_step % 250 == 0 and micro_i % args.grad_accum == 0:
                vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                print(
                    f"    [Ep {epoch}/{args.epochs} | {tr_tot}/{len(ordered_tr)}] "
                    f"loss={tr_loss_sum/tr_tot:.4f} acc={tr_correct/tr_tot*100:.2f}% peak_vram={vram_gb:.2f}GB ({time.time()-t_ep:.0f}s)",
                    flush=True,
                )

        if args.probe_steps > 0:
            peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)
            print(f"[PROBE SUCCESS] micro_bs={args.micro_bs} grad_accum={args.grad_accum} grad_ckpt={args.grad_ckpt} grad_ckpt_down={args.grad_ckpt_down} -> Peak VRAM={peak_gb:.2f} GB ({time.time()-t_ep:.1f}s)", flush=True)
            return

        # Evaluate STRICTLY on Val Seq 08 (ZERO Blind Test peeking!)
        val_preds = evaluate_items(model, val_items, va_cache, q_cache, opt_cache, roi_cache, device, eval_bs=args.eval_bs)
        val_acc = float(np.mean([p["choice"] == p["gt_answer"] for p in val_preds]) * 100.0)
        env_p = [p for p in val_preds if p["task_subtype"] == "V4-ENV"]
        env_auroc = float(roc_auc_score([p["gt_y_env"] for p in env_p], [p["u_env"] for p in env_p]) * 100.0)
        env_acc = float(np.mean([p["choice"] == p["gt_answer"] for p in env_p]) * 100.0)
        errs = np.array([0 if p["choice"] == p["gt_answer"] else 1 for p in val_preds], dtype=np.float64)
        mod_auroc = float(roc_auc_score(errs, [p["u_model"] for p in val_preds]) * 100.0)
        ent_auroc = float(roc_auc_score(errs, [p["pred_entropy"] for p in val_preds]) * 100.0)
        aurc_mod = compute_aurc(errs, np.array([p["u_model"] for p in val_preds]))
        peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)

        rec = {
            "epoch": epoch,
            "train_loss": round(tr_loss_sum / tr_tot, 4),
            "train_acc": round(tr_correct / tr_tot * 100.0, 2),
            "val08_acc": round(val_acc, 2),
            "val08_env_auroc": round(env_auroc, 2),
            "val08_env_acc": round(env_acc, 2),
            "val08_u_model_err_auroc": round(mod_auroc, 2),
            "val08_pred_ent_err_auroc": round(ent_auroc, 2),
            "val08_aurc_u_model": aurc_mod,
            "peak_vram_gb": peak_gb,
            "elapsed_s": round(time.time() - t_ep, 1),
        }
        history.append(rec)
        print(
            f"  [Ep {epoch}/{args.epochs}] Val08 Acc={val_acc:.2f}% | ENV AUROC={env_auroc:.2f}% (Acc={env_acc:.2f}%) "
            f"| U_mod ErrAUC={mod_auroc:.2f}% (Ent={ent_auroc:.2f}%) | AURC={aurc_mod:.2f}% | VRAM={peak_gb:.2f}GB | {rec['elapsed_s']}s",
            flush=True,
        )

        comb_score = val_acc + 0.5 * env_auroc
        if comb_score > best_score:
            best_score = comb_score
            best_epoch = epoch
            torch.save({"model_state_dict": model.state_dict(), "metrics": rec, "epoch": epoch}, ckpt_dir / "stage1_3d_best.pt")
            with (out_dir / "pred_val08_stage1_3d.jsonl").open("w", encoding="utf-8") as fout:
                for p in val_preds:
                    fout.write(json.dumps(p, ensure_ascii=False) + "\n")

    # =========================================================================
    # FROZEN SINGLE-PASS EVALUATION ON BLIND TEST (SEQ 09 + 10) & NATURAL PREVALENCE
    # =========================================================================
    print(f"\n[Stage1 FROZEN EVAL] Reloading Val-08-selected best checkpoint (Ep {best_epoch}) for SINGLE-PASS Blind Test (Seq 09+10)...", flush=True)
    best_ck = torch.load(ckpt_dir / "stage1_3d_best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(best_ck["model_state_dict"])

    nat_val = [json.loads(l) for l in (out_dir / "env_natural_prevalence_val08.jsonl").open("r", encoding="utf-8") if l.strip()]
    nat_test = [json.loads(l) for l in (out_dir / "env_natural_prevalence_test09_10.jsonl").open("r", encoding="utf-8") if l.strip()]
    assert {x["sequence_id"] for x in nat_val} <= VAL_SEQS
    assert {x["sequence_id"] for x in nat_test} <= TEST_SEQS

    te_q, te_opt, te_roi = build_text_roi_caches(test_items + nat_val + nat_test)
    te_cache = VoxelDiskCache(grid_shape=(128, 128, 16), load_gt=False, max_items=1500)
    te_cache.preload_all(test_items, workers=16)

    test_preds = evaluate_items(model, test_items, te_cache, te_q, te_opt, te_roi, device, eval_bs=args.eval_bs)
    with (out_dir / "pred_test09_10_stage1_3d.jsonl").open("w", encoding="utf-8") as fout:
        for p in test_preds:
            fout.write(json.dumps(p, ensure_ascii=False) + "\n")

    nat_val_preds = evaluate_items(model, nat_val, va_cache, te_q, te_opt, te_roi, device, eval_bs=args.eval_bs)
    with (out_dir / "pred_natprev_val08_stage1_3d.jsonl").open("w", encoding="utf-8") as fout:
        for p in nat_val_preds:
            fout.write(json.dumps(p, ensure_ascii=False) + "\n")

    nat_test_preds = evaluate_items(model, nat_test, te_cache, te_q, te_opt, te_roi, device, eval_bs=args.eval_bs)
    with (out_dir / "pred_natprev_test09_10_stage1_3d.jsonl").open("w", encoding="utf-8") as fout:
        for p in nat_test_preds:
            fout.write(json.dumps(p, ensure_ascii=False) + "\n")

    te_acc = float(np.mean([p["choice"] == p["gt_answer"] for p in test_preds]) * 100.0)
    te_env = [p for p in test_preds if p["task_subtype"] == "V4-ENV"]
    te_env_auc = float(roc_auc_score([p["gt_y_env"] for p in te_env], [p["u_env"] for p in te_env]) * 100.0)
    te_errs = np.array([0 if p["choice"] == p["gt_answer"] else 1 for p in test_preds], dtype=np.float64)
    te_mod_auc = float(roc_auc_score(te_errs, [p["u_model"] for p in test_preds]) * 100.0)
    te_aurc = compute_aurc(te_errs, np.array([p["u_model"] for p in test_preds]))

    summary = {
        "stage": "Stage 1 Dual-Head QG-3DGC Pure 3D (From Scratch)",
        "init_mode": "random_from_scratch_zero_pretrained",
        "best_epoch_on_val08": best_epoch,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
        "total_wall_time_s": round(time.time() - t_total, 1),
        "blind_test_quick_summary": {
            "all6_acc": round(te_acc, 2),
            "env_auroc": round(te_env_auc, 2),
            "u_model_err_auroc": round(te_mod_auc, 2),
            "aurc_u_model": te_aurc,
        },
        "history": history,
    }
    (out_dir / "stage1_3d_train_log.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[Stage1 DONE] Best Ep={best_epoch} | Blind Test(09+10) All-6={te_acc:.2f}% | ENV AUROC={te_env_auc:.2f}% "
        f"| U_mod ErrAUC={te_mod_auc:.2f}% | AURC={te_aurc:.2f}% | Peak VRAM={summary['peak_vram_gb']}GB | Total={summary['total_wall_time_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
