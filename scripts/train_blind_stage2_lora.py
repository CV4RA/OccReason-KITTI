"""
Stage 2 (Zero-Leakage Blind Test) for 32GB RTX 4080:
Supports:
  1. --mode zs_rgb_2d     : Zero-Shot Qwen2.5-VL-7B-Instruct (RGB-2D) on Val 08 & Blind Test (09+10)
  2. --mode rgb_only_lora : SFT RGB-Only Qwen2.5-VL-7B LoRA (trained strictly on Seq 00-07, fixed 1 epoch)
  3. --mode qg3dgc_lora   : QG-3DGC + Qwen2.5-VL-7B LoRA (initialized strictly from Stage 1 from-scratch ckpt,
                            trained on IDENTICAL Seq 00-07 subset, fixed 1 epoch)

32GB VRAM Optimizations:
  - BF16 autocast, micro_bs=1, grad_accum=16 (exact original effective batch size = 16)
  - gradient_checkpointing=True (use_reentrant=False)
  - bitsandbytes PagedAdamW8bit (automatic fallback to AdamW if unavailable)
  - Logs peak GPU VRAM and wall-clock time.
  - Zero-overlap assertions enforce Train={00..07}, Val={08}, Test={09,10}.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.qg_3dgc import QG3DGCModel
from scripts.train_qg_3dgc_lora import OptionContrastiveQG3DGC, deterministic_text_embedding
from scripts.train_v4_dualhead_3d import DualHeadQG3DGCv4, LETTERS, VoxelDiskCache, compute_aurc, parse_prompt_xy_ego
from scripts.train_v4_multimodal_lora import (
    V4_SYSTEM_PROMPT,
    V4MultimodalModel,
    build_v4_target_json,
    extract_choice_token_entropy,
    format_v4_user_prompt,
    parse_v4_json,
)

TRAIN_SEQS = {"00", "01", "02", "03", "04", "05", "06", "07"}
VAL_SEQS = {"08"}
TEST_SEQS = {"09", "10"}


def select_balanced_train_subset(train_all: List[Dict[str, Any]], max_train: int = 14500) -> List[Dict[str, Any]]:
    """Identical deterministic stratified subset from Train (00-07) for BOTH rgb_only_lora and qg3dgc_lora."""
    rng = random.Random(2026)
    by_st: Dict[str, List] = {}
    for x in train_all:
        by_st.setdefault(x["task_subtype"], []).append(x)
    n_env = len(by_st.get("V4-ENV", []))
    other_cap = max(1300, (max_train - n_env) // 5)
    train_items: List[Dict[str, Any]] = []
    for st, lst in sorted(by_st.items()):
        lst_copy = list(lst)
        rng.shuffle(lst_copy)
        cap = len(lst_copy) if st == "V4-ENV" else min(len(lst_copy), other_cap)
        train_items.extend(lst_copy[:cap])
    rng.shuffle(train_items)
    return train_items


@torch.no_grad()
def evaluate_vlm_split(
    model: V4MultimodalModel,
    processor,
    items: List[Dict[str, Any]],
    mode: str,
    device: torch.device,
    eval_bs: int = 12,
    vox_cache: Optional[VoxelDiskCache] = None,
    max_new_tokens: int = 44,
    tag: str = "eval",
) -> List[Dict[str, Any]]:
    model.eval()
    processor.tokenizer.padding_side = "left"
    letter_ids = [processor.tokenizer.encode(ch, add_special_tokens=False)[-1] for ch in LETTERS]
    qwen = model.qwen
    dual3d = model.dual3d
    prompt_mode = "qg3dgc_lora" if mode == "qg3dgc_lora" else "rgb_only_lora"

    preds = []
    t0 = time.time()
    for b0 in range(0, len(items), eval_bs):
        batch = items[b0 : b0 + eval_bs]
        imgs = [Image.open(x["inputs"]["rgb_image_2"]).convert("RGB") for x in batch]
        p_strs = []
        for x, img in zip(batch, imgs):
            msgs = [
                {"role": "system", "content": [{"type": "text", "text": V4_SYSTEM_PROMPT}]},
                {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": format_v4_user_prompt(x, prompt_mode)}]},
            ]
            p_strs.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        enc = processor(text=p_strs, images=imgs, padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}

        z3d = None
        u_env_3ds = [None] * len(batch)
        u_env_3d_logits = [None] * len(batch)
        u_mod_3ds = [None] * len(batch)
        if dual3d is not None and vox_cache is not None:
            z3d_chunks, u_env_3ds, u_env_3d_logits, u_mod_3ds = [], [], [], []
            chunk_3d = 4
            for c0 in range(0, len(batch), chunk_3d):
                sub_b = batch[c0 : c0 + chunk_3d]
                f8s, obs, qs, opts_l, rois = [], [], [], [], []
                for x in sub_b:
                    f8, ob, _, _ = vox_cache.get(x)
                    f8s.append(f8); obs.append(ob)
                    opt_str = " ".join(f"{k}: {x['options'][k]}" for k in LETTERS)
                    qs.append(torch.from_numpy(deterministic_text_embedding(f"[{x['task_subtype']}] {x['question']} {opt_str}", 512)))
                    opts_l.append(torch.from_numpy(np.stack([deterministic_text_embedding(f"{x['question']} => {x['options'][k]}", 512) for k in LETTERS], axis=0)))
                    xc, yc, hw = parse_prompt_xy_ego(x["question"], x["task_subtype"])
                    rois.append(torch.tensor([xc, yc, hw], dtype=torch.float32))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out3d = dual3d(
                        torch.stack(f8s).to(device),
                        torch.stack(obs).to(device),
                        torch.stack(qs).to(device),
                        torch.stack(opts_l).to(device),
                        torch.stack(rois).to(device),
                    )
                    z3d_chunks.append(model.token_ln(out3d["llm_tokens_36"].float()) * 0.05)
                u_env_3ds.extend(out3d["u_env"].float().cpu().tolist())
                u_env_3d_logits.extend(out3d["u_env_logit"].float().cpu().tolist())
                u_mod_3ds.extend(out3d["u_model"].float().cpu().tolist())
            z3d = torch.cat(z3d_chunks, dim=0)

        if dual3d is not None:
            inputs_embeds, full_mask = model._inject_visual_and_3d(
                enc["input_ids"], enc["attention_mask"], enc.get("pixel_values"), enc.get("image_grid_thw"), z3d
            )
            gen_out = qwen.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=full_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=qwen.config.eos_token_id,
            )
            new_ids = gen_out.sequences
        else:
            gen_out = qwen.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=qwen.config.eos_token_id,
            )
            new_ids = gen_out.sequences[:, enc["input_ids"].shape[1] :]

        lm_ents, lm_inv_confs = extract_choice_token_entropy(new_ids, gen_out.scores, letter_ids)
        txts = processor.batch_decode(new_ids, skip_special_tokens=True)

        for x, txt, lm_e, lm_ic, ue3, ue3l, um3 in zip(batch, txts, lm_ents, lm_inv_confs, u_env_3ds, u_env_3d_logits, u_mod_3ds):
            parsed = parse_v4_json(txt)
            try:
                ue_llm = float(parsed.get("env_risk"))
                if not (0.0 <= ue_llm <= 1.0):
                    ue_llm = 0.5
            except (TypeError, ValueError):
                ue_llm = 0.5
            ue_preset = round(0.55 * float(ue3) + 0.45 * ue_llm, 5) if ue3 is not None else round(ue_llm, 5)
            um_preset = round(0.65 * lm_e + 0.35 * float(um3), 5) if um3 is not None else round(lm_e, 5)
            preds.append({
                "sample_id": x["sample_id"],
                "sequence_id": x["sequence_id"],
                "frame_id": x["frame_id"],
                "task_subtype": x["task_subtype"],
                "choice": parsed["choice"],
                "u_env": ue_preset,
                "u_env_llm_only": round(ue_llm, 5),
                "u_env_3d_only": round(float(ue3), 5) if ue3 is not None else None,
                "u_env_3d_logit": round(float(ue3l), 5) if ue3l is not None else None,
                "u_model": um_preset,
                "lm_choice_entropy": lm_e,
                "lm_inv_conf": lm_ic,
                "numeric_estimate": parsed.get("numeric_estimate"),
                "gt_answer": x["answer"],
                "gt_y_env": int(x["geometry_gt"]["y_env"]),
                "sub_cls": x["geometry_gt"].get("sub_cls"),
            })
        if (b0 + eval_bs) % 480 < eval_bs or (b0 + eval_bs) >= len(items):
            print(f"  [{mode}:{tag}] {min(b0 + eval_bs, len(items))}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)
    return preds


@torch.no_grad()
def evaluate_dual3d_fast_natprev(
    dual3d: DualHeadQG3DGCv4,
    items: List[Dict[str, Any]],
    vox_cache: VoxelDiskCache,
    device: torch.device,
    eval_bs: int = 8,
) -> List[Dict[str, Any]]:
    """Fast 3D RoI-Only scoring on 100% of natural-prevalence ENV candidates (~10s total)."""
    dual3d.eval()
    preds = []
    for b0 in range(0, len(items), eval_bs):
        batch = items[b0 : b0 + eval_bs]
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
            out3d = dual3d(
                torch.stack(f8s).to(device),
                torch.stack(obs).to(device),
                torch.stack(qs).to(device),
                torch.stack(opts_l).to(device),
                torch.stack(rois).to(device),
            )
        ues = out3d["u_env"].float().cpu().tolist()
        uels = out3d["u_env_logit"].float().cpu().tolist()
        for x, ue, uel in zip(batch, ues, uels):
            preds.append({
                "sample_id": x["sample_id"],
                "sequence_id": x["sequence_id"],
                "frame_id": x["frame_id"],
                "u_env": round(float(ue), 5),
                "u_env_logit": round(float(uel), 5),
                "gt_y_env": int(x["geometry_gt"]["y_env"]),
                "sub_cls": x["geometry_gt"].get("sub_cls"),
            })
    return preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=["zs_rgb_2d", "rgb_only_lora", "qg3dgc_lora"], required=True)
    parser.add_argument("--data-dir", type=str, default="outputs/blind_test_seq09_10")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/blind_seq09_10")
    parser.add_argument("--stage1-ckpt", type=str, default="checkpoints/blind_seq09_10/stage1_3d_scratch/stage1_3d_best.pt")
    parser.add_argument("--qwen-path", type=str, default="artifacts/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--max-train", type=int, default=14500)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--micro-bs", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--eval-bs", type=int, default=24)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--use-adamw", action="store_true")
    parser.add_argument("--probe-steps", type=int, default=0)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--recorded-train-wall-s", type=float, default=0.0)
    args = parser.parse_args()

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    out_dir = Path(args.data_dir)
    ckpt_dir = Path(args.ckpt_dir) / args.mode
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(42)
    np.random.seed(42)
    rng = random.Random(2026)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    t_total = time.time()

    all_items = [json.loads(l) for l in (out_dir / "occreason_clean_blind.jsonl").open("r", encoding="utf-8") if l.strip()]
    train_all = [x for x in all_items if x["split"] == "train" and Path(x["inputs"]["rgb_image_2"]).exists()]
    val_items = [x for x in all_items if x["split"] == "val"]
    test_items = [x for x in all_items if x["split"] == "test"]

    # STRICT ZERO-OVERLAP ASSERTIONS
    assert {x["sequence_id"] for x in train_all} <= TRAIN_SEQS
    assert {x["sequence_id"] for x in val_items} <= VAL_SEQS
    assert {x["sequence_id"] for x in test_items} <= TEST_SEQS
    assert TRAIN_SEQS.isdisjoint(VAL_SEQS) and TRAIN_SEQS.isdisjoint(TEST_SEQS) and VAL_SEQS.isdisjoint(TEST_SEQS)

    train_items = select_balanced_train_subset(train_all, max_train=args.max_train)
    assert {x["sequence_id"] for x in train_items} <= TRAIN_SEQS
    print(f"[Stage2 {args.mode}] Train(00-07)={len(train_items)} | Val(08)={len(val_items)} | BlindTest(09-10)={len(test_items)}", flush=True)

    dual3d = None
    vox_cache = None
    if args.mode == "qg3dgc_lora":
        stage1_ckpt = Path(args.stage1_ckpt)
        assert stage1_ckpt.exists(), f"Missing Stage 1 from-scratch ckpt: {stage1_ckpt}"
        base_3d = QG3DGCModel(in_channels=8, mid_channels=96, q_dim=512, num_classes=20, num_3d_tokens=32, llm_hidden_dim=3584)
        qg_wrapped = OptionContrastiveQG3DGC(base_3d, q_dim=512, d_bridge=256)
        dual3d = DualHeadQG3DGCv4(qg_wrapped, c_mid=96, q_dim=512, llm_dim=3584)
        ck = torch.load(stage1_ckpt, map_location="cpu", weights_only=True)
        dual3d.load_state_dict(ck["model_state_dict"])
        dual3d = dual3d.to(device)
        vox_cache = VoxelDiskCache(grid_shape=(128, 128, 16), load_gt=False, max_items=6000)
        if args.probe_steps > 0:
            vox_cache.preload_all((train_items[:64] + val_items[:64]), workers=8)
        elif args.eval_only:
            vox_cache.preload_all(val_items + test_items, workers=16)
        else:
            vox_cache.preload_all(train_items + val_items + test_items, workers=16)
        print(f"  Loaded Stage 1 from-scratch 3D ckpt (Ep {ck.get('epoch')}) from {stage1_ckpt}", flush=True)

    processor = AutoProcessor.from_pretrained(args.qwen_path, min_pixels=256 * 28 * 28, max_pixels=448 * 28 * 28)
    qwen = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.qwen_path, torch_dtype=torch.bfloat16, device_map={"": 0}
    )

    if args.mode != "zs_rgb_2d":
        if args.eval_only:
            lora_path = ckpt_dir / "lora_adapter"
            assert lora_path.exists(), f"Missing trained LoRA adapter: {lora_path}"
            qwen = PeftModel.from_pretrained(qwen, str(lora_path))
            print(f"  [EvalOnly] Loaded saved LoRA adapter from {lora_path}", flush=True)
        else:
            if not args.no_grad_ckpt:
                qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            lora_cfg = LoraConfig(
                r=32, lora_alpha=64, lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                bias="none", task_type="CAUSAL_LM",
            )
            qwen = get_peft_model(qwen, lora_cfg)
            qwen.enable_input_require_grads()

    model = V4MultimodalModel(qwen, dual3d=dual3d).to(device)

    train_wall_s = float(args.recorded_train_wall_s) if args.eval_only else 0.0
    if args.eval_only and dual3d is not None:
        bridge_path = ckpt_dir / "bridge_blind.pt"
        assert bridge_path.exists(), f"Missing trained bridge ckpt: {bridge_path}"
        br = torch.load(bridge_path, map_location="cpu", weights_only=True)
        dual3d.load_state_dict(br["dual3d"])
        model.token_ln.load_state_dict(br["token_ln"])
        model = model.to(device)
        print(f"  [EvalOnly] Loaded bridge+dual3d weights from {bridge_path}", flush=True)

    if args.mode != "zs_rgb_2d" and not args.eval_only:
        trainable = [p for p in model.parameters() if p.requires_grad]
        if args.use_adamw:
            optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
            opt_name = "AdamW"
        else:
            try:
                import bitsandbytes as bnb
                optimizer = bnb.optim.PagedAdamW8bit(trainable, lr=args.lr, weight_decay=0.01)
                opt_name = "PagedAdamW8bit"
            except Exception:
                optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
                opt_name = "AdamW"

        num_micro = math.ceil(len(train_items) / args.micro_bs)
        total_steps = max(1, math.ceil((num_micro * args.epochs) / args.grad_accum))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
        print(f"  [Train] optimizer={opt_name} | micro_bs={args.micro_bs} x grad_accum={args.grad_accum} | total_steps={total_steps}", flush=True)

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

        t_tr = time.time()
        step = 0
        micro_i = 0
        model.train()
        optimizer.zero_grad(set_to_none=True)

        for epoch in range(1, args.epochs + 1):
            rng.shuffle(train_items)
            if args.probe_steps > 0:
                # Test the LONGEST prompts in train_items so worst-case VRAM is guaranteed safe!
                ranked = sorted(train_items, key=lambda s: len(s["question"]) + sum(len(v) for v in s["options"].values()), reverse=True)
                iter_items = ranked[: args.micro_bs * args.probe_steps]
            else:
                iter_items = train_items
            run_l, run_n = 0.0, 0
            for b0 in range(0, len(iter_items), args.micro_bs):
                batch = iter_items[b0 : b0 + args.micro_bs]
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
                done = min(b0 + args.micro_bs, len(iter_items))
                if micro_i % args.grad_accum == 0 or done == len(iter_items):
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    if step % 25 == 0 or done == len(iter_items):
                        vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                        print(
                            f"  [{args.mode} Ep {epoch}/{args.epochs} | {done}/{len(iter_items)} | step {step}/{total_steps}] "
                            f"loss={run_l/max(1,run_n):.4f} | peak_vram={vram_gb:.2f}GB | {time.time()-t_tr:.0f}s",
                            flush=True,
                        )
                        run_l, run_n = 0.0, 0

        if args.probe_steps > 0:
            peak_tr = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)
            print(f"[STAGE2 PROBE TRAIN] mode={args.mode} micro_bs={args.micro_bs} no_grad_ckpt={args.no_grad_ckpt} adamw={args.use_adamw} -> Peak VRAM={peak_tr:.2f} GB", flush=True)
            return

        train_wall_s = round(time.time() - t_tr, 1)
        qwen.save_pretrained(str(ckpt_dir / "lora_adapter"))
        if dual3d is not None:
            torch.save({"dual3d": dual3d.state_dict(), "token_ln": model.token_ln.state_dict()}, ckpt_dir / "bridge_blind.pt")
        # Disable gradient checkpointing before generation so KV cache works at full speed
        if not args.no_grad_ckpt:
            qwen.gradient_checkpointing_disable()
        torch.cuda.empty_cache()

    if args.probe_steps > 0:
        _ = evaluate_vlm_split(model, processor, val_items[: args.eval_bs * 2], args.mode, device, eval_bs=args.eval_bs, vox_cache=vox_cache, tag="probe_eval")
        peak_ev = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)
        print(f"[STAGE2 PROBE EVAL] mode={args.mode} eval_bs={args.eval_bs} -> Peak VRAM={peak_ev:.2f} GB", flush=True)
        return

    # Evaluate on Val Seq 08 (for frozen 4-quadrant medians & calibration parameters)
    val_preds = evaluate_vlm_split(model, processor, val_items, args.mode, device, eval_bs=args.eval_bs, vox_cache=vox_cache, tag="val08")
    with (out_dir / f"pred_val08_{args.mode}.jsonl").open("w", encoding="utf-8") as fout:
        for p in val_preds:
            fout.write(json.dumps(p, ensure_ascii=False) + "\n")

    # SINGLE-PASS FROZEN EVALUATION ON BLIND TEST (SEQ 09 + 10)
    test_preds = evaluate_vlm_split(model, processor, test_items, args.mode, device, eval_bs=args.eval_bs, vox_cache=vox_cache, tag="test09_10")
    with (out_dir / f"pred_test09_10_{args.mode}.jsonl").open("w", encoding="utf-8") as fout:
        for p in test_preds:
            fout.write(json.dumps(p, ensure_ascii=False) + "\n")

    # Natural-Prevalence ENV Evaluation
    nat_val = [json.loads(l) for l in (out_dir / "env_natural_prevalence_val08.jsonl").open("r", encoding="utf-8") if l.strip()]
    nat_test = [json.loads(l) for l in (out_dir / "env_natural_prevalence_test09_10.jsonl").open("r", encoding="utf-8") if l.strip()]
    if args.mode == "qg3dgc_lora":
        # Fast 3D RoI-Only scoring on 100% of natural-prevalence candidates (~10s)
        nv_p = evaluate_dual3d_fast_natprev(dual3d, nat_val, vox_cache, device, eval_bs=8)
        nt_p = evaluate_dual3d_fast_natprev(dual3d, nat_test, vox_cache, device, eval_bs=8)
        with (out_dir / f"pred_natprev_val08_{args.mode}_roi3d.jsonl").open("w", encoding="utf-8") as f:
            for p in nv_p:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        with (out_dir / f"pred_natprev_test09_10_{args.mode}_roi3d.jsonl").open("w", encoding="utf-8") as f:
            for p in nt_p:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
    elif args.mode == "rgb_only_lora":
        # Full RGB-Only LoRA scoring on natural-prevalence Val 08 & Blind Test 09+10
        nv_p = evaluate_vlm_split(model, processor, nat_val, args.mode, device, eval_bs=args.eval_bs, vox_cache=None, max_new_tokens=32, tag="natprev_val08")
        nt_p = evaluate_vlm_split(model, processor, nat_test, args.mode, device, eval_bs=args.eval_bs, vox_cache=None, max_new_tokens=32, tag="natprev_test09_10")
        with (out_dir / f"pred_natprev_val08_{args.mode}.jsonl").open("w", encoding="utf-8") as f:
            for p in nv_p:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        with (out_dir / f"pred_natprev_test09_10_{args.mode}.jsonl").open("w", encoding="utf-8") as f:
            for p in nt_p:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

    te_acc = float(np.mean([p["choice"] == p["gt_answer"] for p in test_preds]) * 100.0)
    te_env = [p for p in test_preds if p["task_subtype"] == "V4-ENV"]
    te_env_auc = float(roc_auc_score([p["gt_y_env"] for p in te_env], [p["u_env"] for p in te_env]) * 100.0)
    te_env_roi = float(roc_auc_score([p["gt_y_env"] for p in te_env], [p["u_env_3d_only"] for p in te_env]) * 100.0) if args.mode == "qg3dgc_lora" else None
    te_errs = np.array([0 if p["choice"] == p["gt_answer"] else 1 for p in test_preds], dtype=np.float64)
    te_mod_auc = float(roc_auc_score(te_errs, [p["u_model"] for p in test_preds]) * 100.0)
    te_hlm_auc = float(roc_auc_score(te_errs, [p["lm_choice_entropy"] for p in test_preds]) * 100.0)
    peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)

    log = {
        "mode": args.mode,
        "train_samples": len(train_items) if args.mode != "zs_rgb_2d" else 0,
        "train_wall_time_s": train_wall_s,
        "total_wall_time_s": round((time.time() - t_total) + (train_wall_s if args.eval_only else 0.0), 1),
        "peak_vram_gb": peak_gb,
        "blind_test_quick_summary": {
            "all6_acc": round(te_acc, 2),
            "env_auroc_preset": round(te_env_auc, 2),
            "env_auroc_3d_roi_only": round(te_env_roi, 2) if te_env_roi is not None else None,
            "u_model_err_auroc_preset": round(te_mod_auc, 2),
            "h_lm_err_auroc": round(te_hlm_auc, 2),
        },
    }
    (out_dir / f"stage2_{args.mode}_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"[Stage2 {args.mode} DONE] {json.dumps(log['blind_test_quick_summary'])} | Peak VRAM={peak_gb}GB | Total={log['total_wall_time_s']}s", flush=True)


if __name__ == "__main__":
    main()
