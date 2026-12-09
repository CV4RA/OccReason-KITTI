"""
Stage 2 (v4): Fair Identically-Supervised Multimodal LoRA Trainer on OccReason-v4-Clean.
Supports BOTH:
  1. --mode rgb_only_lora  (Fair Supervised Baseline: Qwen2.5-VL-7B + Front RGB image_2 + LoRA r=32, ZERO 3D!)
  2. --mode qg3dgc_lora    (Flagship Dual-Head: QG-3DGC-v4 36 Continuous 3D Tokens + Front RGB + Qwen2.5-VL-7B LoRA!)

Crucially, at evaluation time on ALL 4,716 Val Seq 08 samples:
  - Extracts EXACT native first-choice-token Softmax Entropy H(p_LM(A,B,C,D)) directly from Qwen2.5-VL-7B's
    logits (`output_scores=True`) as pure, native, single-pass Model Predictive Uncertainty U_model!
  - Extracts native Environmental Risk U_env from JSON prediction (+ 3D RoI env_risk_head in qg3dgc_lora mode)!
  - Zero GT leakage at inference!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.qg_3dgc import QG3DGCModel
from scripts.train_qg_3dgc_lora import OptionContrastiveQG3DGC, deterministic_text_embedding
from scripts.train_v4_dualhead_3d import DualHeadQG3DGCv4, VoxelDiskCache, compute_aurc, parse_prompt_xy_ego

LETTERS = ["A", "B", "C", "D"]

V4_SYSTEM_PROMPT = (
    "You are an autonomous driving 3D spatial reasoning and risk calibration expert in ego coordinates (+x forward, +y left, +z up). "
    "Answer the occluded 3D question concisely in JSON. Output your choice (A/B/C/D) FIRST, followed by env_risk (0.0-1.0 probability "
    "that the queried occluded zone conceals a hidden traffic participant/hazard) and numeric_estimate (float or null)."
)


def format_v4_user_prompt(sample: Dict[str, Any], mode: str) -> str:
    ctx = (
        "Inputs: Front RGB camera image + 36 Continuous Latent 3D Gestalt & RoI-Anchored Tokens (from single-scan LiDAR via QG-3DGC-v4)."
        if mode == "qg3dgc_lora"
        else "Input: Front RGB camera image only."
    )
    opts = sample["options"]
    return (
        f"{ctx}\n"
        f"Question: {sample['question']}\n"
        f"A. {opts['A']}\nB. {opts['B']}\nC. {opts['C']}\nD. {opts['D']}\n"
        'Respond ONLY with JSON: {"choice": "A|B|C|D", "env_risk": <0.0-1.0>, "numeric_estimate": <float|null>}'
    )


def build_v4_target_json(sample: Dict[str, Any]) -> str:
    y_env = float(sample["geometry_gt"]["y_env"])
    num_gt = sample.get("numeric_gt") or {}
    val = num_gt.get("value") if num_gt.get("unit") in {"m", "m3"} else None
    # Choice comes FIRST so we can read exact A/B/C/D logit entropy cleanly during generation!
    obj = {
        "choice": sample["answer"],
        "env_risk": round(0.90 if y_env >= 0.5 else 0.10, 2),
        "numeric_estimate": round(float(val), 2) if val is not None else None,
    }
    return json.dumps(obj, ensure_ascii=False)


def parse_v4_json(text: str) -> Dict[str, Any]:
    s, e = text.find("{"), text.rfind("}")
    if s != -1 and e > s:
        try:
            obj = json.loads(text[s : e + 1])
            m = re.search(r"([A-D])", str(obj.get("choice", "")).upper())
            obj["choice"] = m.group(1) if m else "A"
            return obj
        except Exception:
            pass
    m = re.search(r"\b([A-D])\b", text.upper())
    return {"choice": m.group(1) if m else "A", "env_risk": 0.5, "numeric_estimate": None}


class V4MultimodalModel(nn.Module):
    def __init__(self, qwen_model: nn.Module, dual3d: Optional[DualHeadQG3DGCv4] = None):
        super().__init__()
        self.qwen = qwen_model
        self.dual3d = dual3d
        if self.dual3d is not None:
            # Freeze heavy 3D CNN stem/neck; keep RoI + Dual Heads + LLM 3D token projections trainable!
            for p in self.dual3d.wrapped.base.inpainter.parameters():
                p.requires_grad = False
            for p in self.dual3d.wrapped.base.ray_epistemic.parameters():
                p.requires_grad = False
            self.token_ln = nn.LayerNorm(3584)
        else:
            self.token_ln = None

    def _inject_visual_and_3d(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: Optional[torch.Tensor],
        image_grid_thw: Optional[torch.Tensor],
        z3d: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        embed_layer = self.qwen.get_input_embeddings()
        text_embeds = embed_layer(input_ids)
        if pixel_values is not None and image_grid_thw is not None:
            base_m = self.qwen.base_model.model if hasattr(self.qwen, "base_model") else self.qwen
            visual = base_m.visual if hasattr(base_m, "visual") else base_m.model.visual
            img_embeds = visual(pixel_values.to(dtype=torch.bfloat16), grid_thw=image_grid_thw)
            img_mask = input_ids == self.qwen.config.image_token_id
            if img_mask.sum() == img_embeds.shape[0]:
                text_embeds = text_embeds.clone()
                text_embeds[img_mask] = img_embeds.to(text_embeds.dtype)
        if z3d is not None:
            B, N3d, _ = z3d.shape
            inputs_embeds = torch.cat([z3d.to(text_embeds.dtype), text_embeds], dim=1)
            prefix_mask = torch.ones((B, N3d), dtype=attention_mask.dtype, device=attention_mask.device)
            full_mask = torch.cat([prefix_mask, attention_mask], dim=1)
            return inputs_embeds, full_mask
        return text_embeds, attention_mask

    def forward_train(self, enc, v_obs=None, o_bin=None, q_emb=None, opt_e=None, roi_b=None, t_env=None, is_env=None):
        z3d, out3d = None, None
        if self.dual3d is not None:
            out3d = self.dual3d(v_obs, o_bin, q_emb, opt_e, roi_b)
            z3d = self.token_ln(out3d["llm_tokens_36"].float()) * 0.05
        inputs_embeds, full_mask = self._inject_visual_and_3d(
            enc["input_ids"], enc["attention_mask"], enc.get("pixel_values"), enc.get("image_grid_thw"), z3d
        )
        labels = enc["labels"]
        if z3d is not None:
            prefix_lbl = torch.full((z3d.shape[0], z3d.shape[1]), -100, dtype=labels.dtype, device=labels.device)
            labels = torch.cat([prefix_lbl, labels], dim=1)
        lm_out = self.qwen(inputs_embeds=inputs_embeds, attention_mask=full_mask, labels=labels, use_cache=False)
        loss = lm_out.loss
        if out3d is not None and t_env is not None:
            w_e = torch.where(is_env, torch.full_like(t_env, 1.5), torch.full_like(t_env, 0.2))
            l_env = (F.binary_cross_entropy_with_logits(out3d["u_env_logit"].float(), t_env, reduction="none") * w_e).mean()
            loss = loss + 0.35 * l_env
        return loss


def extract_choice_token_entropy(
    gen_ids: torch.Tensor,
    scores: Tuple[torch.Tensor, ...],
    letter_token_ids: List[int],
) -> Tuple[List[float], List[float]]:
    """
    Locate the exact generation step where A/B/C/D choice token is emitted for each item in the batch,
    and compute EXACT 4-way normalized Shannon entropy H(p_LM(A,B,C,D)) & (1 - max_prob) directly from LLM logits!
    """
    B = gen_ids.shape[0]
    ents, inv_confs = [], []
    lid_t = torch.tensor(letter_token_ids, device=gen_ids.device)
    for b in range(B):
        found_step = None
        for t in range(min(len(scores), gen_ids.shape[1])):
            tid = int(gen_ids[b, t].item())
            if tid in letter_token_ids:
                found_step = t
                break
        if found_step is None:
            ents.append(0.5)
            inv_confs.append(0.5)
        else:
            logits_4 = scores[found_step][b, lid_t].float()
            p4 = F.softmax(logits_4, dim=-1)
            h = float(-(p4 * torch.log(p4.clamp_min(1e-7))).sum().item() / math.log(4.0))
            ents.append(round(h, 4))
            inv_confs.append(round(float(1.0 - p4.max().item()), 4))
    return ents, inv_confs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=["rgb_only_lora", "qg3dgc_lora"], required=True)
    parser.add_argument("--v4-jsonl", type=str, default="outputs/v4_clean/occreason_kitti_v4_clean.jsonl")
    parser.add_argument("--dual3d-ckpt", type=str, default="checkpoints/qg3dgc_v4_dualhead/qg3dgc_v4_best.pt")
    parser.add_argument("--qwen-path", type=str, default="artifacts/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--pred-out", type=str, required=True)
    parser.add_argument("--max-train", type=int, default=14500, help="Identical balanced train budget for fair comparison")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--micro-bs", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--eval-bs", type=int, default=16)
    args = parser.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    torch.manual_seed(42)
    np.random.seed(42)
    rng = random.Random(2026)
    device = torch.device("cuda")

    items = [json.loads(l) for l in Path(args.v4_jsonl).open("r", encoding="utf-8") if l.strip()]
    train_all = [x for x in items if x["split"] == "train" and Path(x["inputs"]["rgb_image_2"]).exists()]
    val_items = [x for x in items if x["split"] == "val"]

    # Stratified balanced subsample of train_all (ensuring ALL 3,450 V4-ENV + balanced other subtasks!)
    by_st = {}
    for x in train_all:
        by_st.setdefault(x["task_subtype"], []).append(x)
    train_items = []
    for st, lst in sorted(by_st.items()):
        rng.shuffle(lst)
        cap = len(lst) if st == "V4-ENV" else min(len(lst), max(1300, (args.max_train - 3450) // 5))
        train_items.extend(lst[:cap])
    rng.shuffle(train_items)
    print(f"[Stage 2 v4 | mode={args.mode}] Train={len(train_items)} | Val={len(val_items)}", flush=True)

    dual3d = None
    vox_cache = None
    if args.mode == "qg3dgc_lora":
        base_3d = QG3DGCModel(in_channels=8, mid_channels=96, q_dim=512, num_classes=20, num_3d_tokens=32, llm_hidden_dim=3584)
        qg_wrapped = OptionContrastiveQG3DGC(base_3d, q_dim=512, d_bridge=256)
        dual3d = DualHeadQG3DGCv4(qg_wrapped, c_mid=96, q_dim=512, llm_dim=3584)
        ck = torch.load(args.dual3d_ckpt, map_location="cpu", weights_only=True)
        dual3d.load_state_dict(ck["model_state_dict"])
        dual3d = dual3d.to(device)
        vox_cache = VoxelDiskCache(grid_shape=(128, 128, 16), load_gt=False, max_items=6000)
        vox_cache.preload_all(train_items + val_items, workers=16)
        print(f"  Loaded DualHead QG-3DGC-v4 from {args.dual3d_ckpt} ({ck.get('metrics', {})})", flush=True)

    processor = AutoProcessor.from_pretrained(args.qwen_path, min_pixels=256 * 28 * 28, max_pixels=448 * 28 * 28)
    qwen = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.qwen_path, torch_dtype=torch.bfloat16, device_map={"": 0})
    lora_cfg = LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none", task_type="CAUSAL_LM",
    )
    qwen = get_peft_model(qwen, lora_cfg)
    model = V4MultimodalModel(qwen, dual3d=dual3d).to(device)
    qwen.enable_input_require_grads()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    num_micro = math.ceil(len(train_items) / args.micro_bs)
    total_steps = max(1, math.ceil((num_micro * args.epochs) / args.grad_accum))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    # Exact Qwen2.5 assistant header token sequence (<|im_start|>assistant\n) for zero-overhead batched label masking
    asst_hdr = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    hdr_len = len(asst_hdr)

    def prep_train_batch(batch: List[Dict[str, Any]]):
        processor.tokenizer.padding_side = "right"
        imgs = [Image.open(x["inputs"]["rgb_image_2"]).convert("RGB") for x in batch]
        f_strs = []
        for x, img in zip(batch, imgs):
            f_msgs = [
                {"role": "system", "content": [{"type": "text", "text": V4_SYSTEM_PROMPT}]},
                {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": format_v4_user_prompt(x, args.mode)}]},
                {"role": "assistant", "content": [{"type": "text", "text": build_v4_target_json(x)}]},
            ]
            f_strs.append(processor.apply_chat_template(f_msgs, tokenize=False, add_generation_prompt=False))
        enc_f = processor(text=f_strs, images=imgs, padding=True, return_tensors="pt")
        ids = enc_f["input_ids"]
        attn = enc_f["attention_mask"]
        lbl = ids.clone()
        lbl[attn == 0] = -100
        for i in range(ids.shape[0]):
            seq = ids[i].tolist()
            cut = 0
            for j in range(len(seq) - hdr_len, -1, -1):
                if seq[j : j + hdr_len] == asst_hdr:
                    cut = j + hdr_len
                    break
            lbl[i, :cut] = -100
        enc_f["labels"] = lbl
        return {k: v.to(device) for k, v in enc_f.items()}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    step = 0
    micro_i = 0
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train_items)
        run_l = 0.0
        run_n = 0
        for b0 in range(0, len(train_items), args.micro_bs):
            batch = train_items[b0 : b0 + args.micro_bs]
            enc = prep_train_batch(batch)
            v_obs = o_bin = q_emb = opt_e = roi_b = t_env = is_env = None
            if args.mode == "qg3dgc_lora":
                f8s, obs, qs, opts_l, rois, tenvs, isenvs = [], [], [], [], [], [], []
                for item in batch:
                    f8, ob, _, _ = vox_cache.get(item)
                    f8s.append(f8); obs.append(ob)
                    opt_str = " ".join(f"{k}: {item['options'][k]}" for k in LETTERS)
                    qs.append(torch.from_numpy(deterministic_text_embedding(f"[{item['task_subtype']}] {item['question']} {opt_str}", 512)))
                    opts_l.append(torch.from_numpy(np.stack([deterministic_text_embedding(f"{item['question']} => {item['options'][k]}", 512) for k in LETTERS], axis=0)))
                    xc, yc, hw = parse_prompt_xy_ego(item["question"], item["task_subtype"])
                    rois.append(torch.tensor([xc, yc, hw], dtype=torch.float32))
                    tenvs.append(float(item["geometry_gt"]["y_env"]))
                    isenvs.append(item["task_subtype"] == "V4-ENV")
                v_obs = torch.stack(f8s).to(device)
                o_bin = torch.stack(obs).to(device)
                q_emb = torch.stack(qs).to(device)
                opt_e = torch.stack(opts_l).to(device)
                roi_b = torch.stack(rois).to(device)
                t_env = torch.tensor(tenvs, dtype=torch.float32, device=device)
                is_env = torch.tensor(isenvs, dtype=torch.bool, device=device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model.forward_train(enc, v_obs, o_bin, q_emb, opt_e, roi_b, t_env, is_env)
                (loss / args.grad_accum).backward()

            run_l += float(loss.detach().cpu())
            run_n += 1
            micro_i += 1
            done_samples = min(b0 + args.micro_bs, len(train_items))
            if micro_i % args.grad_accum == 0 or done_samples == len(train_items):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 50 == 0 or done_samples == len(train_items):
                    print(f"  [{args.mode} Ep {epoch}/{args.epochs} | {done_samples}/{len(train_items)} | step {step}/{total_steps}] loss={run_l/max(1,run_n):.4f} | {time.time()-t0:.0f}s", flush=True)
                    run_l = 0.0
                    run_n = 0

        qwen.save_pretrained(str(out_dir / "lora_adapter"))
        if dual3d is not None:
            torch.save({"dual3d": dual3d.state_dict(), "token_ln": model.token_ln.state_dict()}, out_dir / "bridge_v4.pt")

    # Batched Evaluation on ALL 4,716 Val Seq 08 samples with EXACT choice-token logit entropy!
    print(f"[{args.mode} Eval] Evaluating {len(val_items)} Val Seq 08 samples (extracting exact LM logit entropy)...", flush=True)
    model.eval()
    processor.tokenizer.padding_side = "left"
    letter_ids = [processor.tokenizer.encode(ch, add_special_tokens=False)[-1] for ch in LETTERS]
    preds = []
    t_ev = time.time()

    with torch.no_grad():
        for b0 in range(0, len(val_items), args.eval_bs):
            batch = val_items[b0 : b0 + args.eval_bs]
            imgs = [Image.open(x["inputs"]["rgb_image_2"]).convert("RGB") for x in batch]
            p_strs = []
            for x, img in zip(batch, imgs):
                msgs = [
                    {"role": "system", "content": [{"type": "text", "text": V4_SYSTEM_PROMPT}]},
                    {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": format_v4_user_prompt(x, args.mode)}]},
                ]
                p_strs.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            enc = processor(text=p_strs, images=imgs, padding=True, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}

            z3d, u_env_3ds, u_mod_3ds = None, [None] * len(batch), [None] * len(batch)
            if args.mode == "qg3dgc_lora":
                f8s, obs, qs, opts_l, rois = [], [], [], [], []
                for x in batch:
                    f8, ob, _, _ = vox_cache.get(x)
                    f8s.append(f8); obs.append(ob)
                    opt_str = " ".join(f"{k}: {x['options'][k]}" for k in LETTERS)
                    qs.append(torch.from_numpy(deterministic_text_embedding(f"[{x['task_subtype']}] {x['question']} {opt_str}", 512)))
                    opts_l.append(torch.from_numpy(np.stack([deterministic_text_embedding(f"{x['question']} => {x['options'][k]}", 512) for k in LETTERS], axis=0)))
                    xc, yc, hw = parse_prompt_xy_ego(x["question"], x["task_subtype"])
                    rois.append(torch.tensor([xc, yc, hw], dtype=torch.float32))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out3d = dual3d(torch.stack(f8s).to(device), torch.stack(obs).to(device), torch.stack(qs).to(device), torch.stack(opts_l).to(device), torch.stack(rois).to(device))
                    z3d = model.token_ln(out3d["llm_tokens_36"].float()) * 0.05
                u_env_3ds = out3d["u_env"].float().cpu().tolist()
                u_mod_3ds = out3d["u_model"].float().cpu().tolist()

            inputs_embeds, full_mask = model._inject_visual_and_3d(
                enc["input_ids"], enc["attention_mask"], enc.get("pixel_values"), enc.get("image_grid_thw"), z3d
            )
            gen_out = qwen.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=full_mask,
                max_new_tokens=48,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=qwen.config.eos_token_id,
            )
            gen_seqs = gen_out.sequences
            lm_ents, lm_inv_confs = extract_choice_token_entropy(gen_seqs, gen_out.scores, letter_ids)
            txts = processor.batch_decode(gen_seqs, skip_special_tokens=True)

            for x, txt, lm_e, lm_ic, ue3, um3 in zip(batch, txts, lm_ents, lm_inv_confs, u_env_3ds, u_mod_3ds):
                parsed = parse_v4_json(txt)
                try:
                    ue_llm = float(parsed.get("env_risk"))
                except (TypeError, ValueError):
                    ue_llm = 0.5
                ue_final = round(0.55 * float(ue3) + 0.45 * ue_llm, 4) if ue3 is not None else round(ue_llm, 4)
                um_final = round(0.65 * lm_e + 0.35 * float(um3), 4) if um3 is not None else round(lm_e, 4)
                preds.append({
                    "sample_id": x["sample_id"],
                    "task_subtype": x["task_subtype"],
                    "choice": parsed["choice"],
                    "u_env": ue_final,
                    "u_env_llm_only": round(ue_llm, 4),
                    "u_env_3d_only": round(float(ue3), 4) if ue3 is not None else None,
                    "u_model": um_final,
                    "lm_choice_entropy": lm_e,
                    "lm_inv_conf": lm_ic,
                    "numeric_estimate": parsed.get("numeric_estimate"),
                    "gt_answer": x["answer"],
                    "gt_y_env": int(x["geometry_gt"]["y_env"]),
                })
            if (b0 + args.eval_bs) % 640 == 0 or (b0 + args.eval_bs) >= len(val_items):
                print(f"  [Eval] {min(b0 + args.eval_bs, len(val_items))}/{len(val_items)} ({time.time()-t_ev:.1f}s)", flush=True)

    Path(args.pred_out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.pred_out).open("w", encoding="utf-8") as fout:
        for p in preds:
            fout.write(json.dumps(p, ensure_ascii=False) + "\n")

    acc_all = np.mean([p["choice"] == p["gt_answer"] for p in preds]) * 100.0
    env_p = [p for p in preds if p["task_subtype"] == "V4-ENV"]
    env_auroc = roc_auc_score([p["gt_y_env"] for p in env_p], [p["u_env"] for p in env_p]) * 100.0
    env_acc = np.mean([p["choice"] == p["gt_answer"] for p in env_p]) * 100.0
    errs = np.array([0 if p["choice"] == p["gt_answer"] else 1 for p in preds], dtype=np.float64)
    mod_auroc = roc_auc_score(errs, [p["u_model"] for p in preds]) * 100.0
    lm_ent_auroc = roc_auc_score(errs, [p["lm_choice_entropy"] for p in preds]) * 100.0
    aurc_mod = compute_aurc(errs, np.array([p["u_model"] for p in preds]))
    aurc_env = compute_aurc(errs, np.array([p["u_env"] for p in preds]))
    print(f"[{args.mode} DONE] ValAcc={acc_all:.2f}% | V4-ENV AUROC={env_auroc:.2f}% (Acc={env_acc:.2f}%) | U_model ErrAUROC={mod_auroc:.2f}% (LM_Ent={lm_ent_auroc:.2f}%) | AURC(mod={aurc_mod:.2f} vs env={aurc_env:.2f})", flush=True)


if __name__ == "__main__":
    main()
