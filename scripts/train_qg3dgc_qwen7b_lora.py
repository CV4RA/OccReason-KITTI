"""
Stage 2B: End-to-End Latent 3D Gestalt Token + Qwen2.5-VL-7B-Instruct LoRA Multimodal Joint Training
===================================================================================================
Architectural Innovation (Flagship Method `QG-3DGC-VLM`):
  - Loads our trained High-Res 128x128x16 QG-3DGC 3D Gestalt Completion & Ray-Epistemic backbone
    (taking ONLY single-scan sparse 3D voxels `voxels/*.bin` — ZERO GT leakage!).
  - Extracts 32 continuous Latent 3D Gestalt & Ray-Epistemic Tokens Z_3d in R^{32 x 3584}
    directly aligned with Qwen2.5-VL-7B's hidden dimension (3584).
  - Prepends Z_3d directly into Qwen2.5-VL-7B's `inputs_embeds` alongside the real front-view
    RGB image (`image_2/*.png`) and question prompt, with a Zero-Initialized Residual Gate.
  - Jointly trains LoRA adapters (r=32, alpha=64 on attention + MLP projections) + QG-3DGC
    token bridge & epistemic head in BF16 on NVIDIA A800 80GB.
  - Evaluates end-to-end on ALL 6,514 Official SemanticKITTI Val Seq 08 samples and saves
    `pred_qg_3dgc_qwen7b_lora.jsonl` for direct Plan B Table 1 comparison!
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
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.qg_3dgc import QG3DGCModel
from prompts import VLM_EVAL_SYSTEM_PROMPT, VLM_EVAL_USER_TEMPLATE
from scripts.semantickitti_voxel_adapter import VOXEL_SHAPE, load_voxel_labels, unpack_bit_voxels
from scripts.train_qg_3dgc_lora import (
    EPI_TO_IDX,
    IDX_TO_EPI,
    LETTER_TO_IDX,
    OptionContrastiveQG3DGC,
    deterministic_text_embedding,
    downsample_voxel_grid,
)


def parse_json_output(text: str) -> Dict[str, Any]:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    raw = fence.group(1) if fence else text
    s, e = raw.find("{"), raw.rfind("}")
    if s != -1 and e != -1 and e > s:
        try:
            obj = json.loads(raw[s : e + 1])
            ch = str(obj.get("choice", "")).strip().upper()
            m = re.search(r"([A-D])", ch)
            obj["choice"] = m.group(1) if m else "A"
            return obj
        except Exception:
            pass
    m = re.search(r"\b([A-D])\b", text.upper())
    return {
        "choice": m.group(1) if m else "A",
        "numeric_estimate": None,
        "epistemic_uncertainty": 0.5,
        "epistemic_state": "gestalt_recoverable",
        "brief_reason": text[:140],
    }


def build_target_json_str(sample: Dict[str, Any]) -> str:
    """Construct compact, structured JSON supervision target (~35 tokens for fast 6,514-sample eval)."""
    geo = sample["geometry_gt"]
    num_gt = sample.get("numeric_gt") or {}
    val = num_gt.get("value") if num_gt.get("unit") in {"m", "m3", "deg", "prob"} else None
    epi_state = geo["epistemic_state"]
    u_val = 0.90 if epi_state == "epistemic_blind_spot" else (0.42 if epi_state == "gestalt_recoverable" else 0.12)
    target = {
        "choice": sample["answer"],
        "numeric_estimate": round(float(val), 2) if val is not None else None,
        "epistemic_uncertainty": u_val,
        "epistemic_state": epi_state,
    }
    return json.dumps(target, ensure_ascii=False)


class Latent3DMultimodalWrapper(nn.Module):
    """
    Fuses continuous 32x3584 Latent 3D Gestalt Tokens from QG-3DGC directly into Qwen2.5-VL-7B
    via `inputs_embeds` prefix injection + LoRA adapters.
    """

    def __init__(
        self,
        qwen_model: nn.Module,
        qg3dgc_wrapped: OptionContrastiveQG3DGC,
        freeze_3d_cnn: bool = True,
    ):
        super().__init__()
        self.qwen = qwen_model
        self.qg3dgc = qg3dgc_wrapped

        # Freeze heavy 3D CNN encoder/inpainter (already converged on full 36K 128x128x16 voxels!)
        # Keep the 3D-to-LLM token bridge (injector.to_llm, zero_gate, epistemic_head) trainable!
        if freeze_3d_cnn:
            for p in self.qg3dgc.parameters():
                p.requires_grad = False
            for p in self.qg3dgc.base.injector.to_llm.parameters():
                p.requires_grad = True
            self.qg3dgc.base.injector.zero_gate.requires_grad = True
            for p in self.qg3dgc.base.injector.epistemic_head.parameters():
                p.requires_grad = True

        # LayerNorm to match Qwen2.5-VL token embedding norm cleanly
        self.token_ln = nn.LayerNorm(3584)

    def extract_3d_tokens(
        self,
        voxel_obs: torch.Tensor,
        obs_binary: torch.Tensor,
        q_emb: torch.Tensor,
        opt_embs: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        out = self.qg3dgc(voxel_obs, obs_binary, q_emb, opt_embs)
        # Normalize 3D latent tokens to Qwen embedding scale (~0.02-0.05 std)
        z3d = self.token_ln(out["llm_gestalt_tokens"].float()) * 0.05
        out["z3d_for_llm"] = z3d
        return out

    def forward_train(
        self,
        input_ids: torch.Tensor,            # [B, L]
        attention_mask: torch.Tensor,       # [B, L]
        labels: torch.Tensor,               # [B, L]
        pixel_values: Optional[torch.Tensor],
        image_grid_thw: Optional[torch.Tensor],
        voxel_obs: torch.Tensor,
        obs_binary: torch.Tensor,
        q_emb: torch.Tensor,
        opt_embs: torch.Tensor,
        target_epistemic: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        out3d = self.extract_3d_tokens(voxel_obs, obs_binary, q_emb, opt_embs)
        z3d = out3d["z3d_for_llm"].to(dtype=torch.bfloat16)  # [B, 32, 3584]
        B, N3d, _ = z3d.shape

        # Compute base text + image embeddings via Qwen2.5-VL's embedding table, then prepend 3D tokens
        embed_layer = self.qwen.get_input_embeddings()
        text_embeds = embed_layer(input_ids)  # [B, L, 3584]

        # Note: For Qwen2.5-VL, image placeholder tokens are substituted inside Qwen's forward when
        # pixel_values is passed ONLY if input_ids is passed OR inputs_embeds contains placeholder slots.
        # Cleanest HF Qwen2.5-VL approach: replace 32 reserved pad/placeholder positions OR prepend z3d
        # after image token substitution via Qwen2.5-VL's visual encoder!
        if pixel_values is not None and image_grid_thw is not None:
            # Extract Qwen2.5-VL image embeddings cleanly and scatter into image_token_id positions
            base_m = self.qwen.base_model.model if hasattr(self.qwen, "base_model") else self.qwen
            visual = base_m.visual if hasattr(base_m, "visual") else base_m.model.visual
            img_embeds = visual(pixel_values.to(dtype=torch.bfloat16), grid_thw=image_grid_thw)
            img_token_id = self.qwen.config.image_token_id
            img_mask = (input_ids == img_token_id)
            if img_mask.sum() == img_embeds.shape[0]:
                text_embeds = text_embeds.clone()
                text_embeds[img_mask] = img_embeds.to(text_embeds.dtype)

        inputs_embeds = torch.cat([z3d, text_embeds], dim=1)  # [B, 32+L, 3584]
        prefix_mask = torch.ones((B, N3d), dtype=attention_mask.dtype, device=attention_mask.device)
        full_mask = torch.cat([prefix_mask, attention_mask], dim=1)
        prefix_labels = torch.full((B, N3d), -100, dtype=labels.dtype, device=labels.device)
        full_labels = torch.cat([prefix_labels, labels], dim=1)

        lm_out = self.qwen(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            labels=full_labels,
            use_cache=False,
        )
        l_lm = lm_out.loss
        l_epi = F.cross_entropy(out3d["epistemic_logits"].float(), target_epistemic)
        total = l_lm + 0.35 * l_epi
        return total, {"loss_total": float(total.detach().cpu()), "loss_lm": float(l_lm.detach().cpu()), "loss_epi": float(l_epi.detach().cpu())}

    @torch.no_grad()
    def generate_answer(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: Optional[torch.Tensor],
        image_grid_thw: Optional[torch.Tensor],
        voxel_obs: torch.Tensor,
        obs_binary: torch.Tensor,
        q_emb: torch.Tensor,
        opt_embs: torch.Tensor,
        max_new_tokens: int = 128,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        out3d = self.extract_3d_tokens(voxel_obs, obs_binary, q_emb, opt_embs)
        z3d = out3d["z3d_for_llm"].to(dtype=torch.bfloat16)
        B, N3d, _ = z3d.shape

        embed_layer = self.qwen.get_input_embeddings()
        text_embeds = embed_layer(input_ids)
        if pixel_values is not None and image_grid_thw is not None:
            base_m = self.qwen.base_model.model if hasattr(self.qwen, "base_model") else self.qwen
            visual = base_m.visual if hasattr(base_m, "visual") else base_m.model.visual
            img_embeds = visual(pixel_values.to(dtype=torch.bfloat16), grid_thw=image_grid_thw)
            img_token_id = self.qwen.config.image_token_id
            img_mask = (input_ids == img_token_id)
            if img_mask.sum() == img_embeds.shape[0]:
                text_embeds = text_embeds.clone()
                text_embeds[img_mask] = img_embeds.to(text_embeds.dtype)

        inputs_embeds = torch.cat([z3d, text_embeds], dim=1)
        prefix_mask = torch.ones((B, N3d), dtype=attention_mask.dtype, device=attention_mask.device)
        full_mask = torch.cat([prefix_mask, attention_mask], dim=1)

        gen_ids = self.qwen.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.qwen.config.eos_token_id,
        )
        return gen_ids, out3d


class CachedVoxelBank:
    """Fast on-demand LRU-style RAM cache for downsampled 128x128x16 sparse input voxels."""

    def __init__(self, grid_shape: Tuple[int, int, int] = (128, 128, 16)):
        self.grid_shape = grid_shape
        self._cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

    def get(self, item: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        key = f"{item['sequence_id']}_{item['frame_id']}"
        if key in self._cache:
            return self._cache[key]
        bin_p = Path(item["inputs"]["voxel_input_bin"])
        vox_obs = unpack_bit_voxels(bin_p)
        dummy_zero = np.zeros(VOXEL_SHAPE, dtype=np.uint8)
        f8, ob, _, _ = downsample_voxel_grid(vox_obs, dummy_zero, dummy_zero, target_shape=self.grid_shape)
        res = (torch.from_numpy(f8), torch.from_numpy(ob))
        self._cache[key] = res
        return res


def format_sample_prompt(sample: Dict[str, Any]) -> str:
    ctx = (
        "Input: Front RGB image + 32 prepended Continuous Latent 3D Gestalt & Ray-Epistemic Tokens "
        "(reconstructed from single-scan 64-beam LiDAR via QG-3DGC)."
    )
    return VLM_EVAL_USER_TEMPLATE.format(
        protocol_name="qg_3dgc_latent_fusion",
        sensor_context=ctx,
        question=sample["question"],
        opt_a=sample["options"]["A"],
        opt_b=sample["options"]["B"],
        opt_c=sample["options"]["C"],
        opt_d=sample["options"]["D"],
    )


def prepare_multimodal_sample(
    processor: Any,
    sample: Dict[str, Any],
    include_target: bool = True,
) -> Dict[str, Any]:
    rgb_path = sample["inputs"].get("rgb_image_2")
    pil_img = None
    if rgb_path and Path(rgb_path).exists():
        pil_img = Image.open(rgb_path).convert("RGB")

    user_content: List[Dict[str, Any]] = []
    if pil_img is not None:
        user_content.append({"type": "image", "image": pil_img})
    user_content.append({"type": "text", "text": format_sample_prompt(sample)})

    prompt_msgs = [
        {"role": "system", "content": [{"type": "text", "text": VLM_EVAL_SYSTEM_PROMPT}]},
        {"role": "user", "content": user_content},
    ]
    prompt_str = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)

    if not include_target:
        enc = processor(
            text=[prompt_str],
            images=[pil_img] if pil_img is not None else None,
            return_tensors="pt",
        )
        return dict(enc)

    target_str = build_target_json_str(sample)
    full_msgs = prompt_msgs + [{"role": "assistant", "content": [{"type": "text", "text": target_str}]}]
    full_str = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)

    enc_prompt = processor(text=[prompt_str], images=[pil_img] if pil_img is not None else None, return_tensors="pt")
    enc_full = processor(text=[full_str], images=[pil_img] if pil_img is not None else None, return_tensors="pt")
    prompt_len = enc_prompt["input_ids"].shape[1]

    labels = enc_full["input_ids"].clone()
    labels[:, :prompt_len] = -100
    enc_full["labels"] = labels
    return dict(enc_full)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2B: End-to-End Latent 3D QG-3DGC + Qwen2.5-VL-7B LoRA Joint Training")
    parser.add_argument("--benchmark-jsonl", type=str, default="outputs/occreason_kitti_full37k_v3.jsonl")
    parser.add_argument("--qg3dgc-ckpt", type=str, default="checkpoints/qg_3dgc_full36k/qg_3dgc_best.pt")
    parser.add_argument("--qwen-path", type=str, default="artifacts/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--output-dir", type=str, default="checkpoints/qg3dgc_qwen7b_lora")
    parser.add_argument("--pred-out", type=str, default="outputs/eval_v3_full/pred_qg_3dgc_qwen7b_lora.jsonl")
    parser.add_argument("--max-train-samples", type=int, default=8000, help="Balanced train subset with RGB available (0=all)")
    parser.add_argument("--max-val-samples", type=int, default=0, help="0=ALL 6,514 official Val Seq 08 samples")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    device = torch.device("cuda")
    items: List[Dict[str, Any]] = []
    with Path(args.benchmark_jsonl).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))

    train_items = [x for x in items if x["split"] == "train" and Path(x["inputs"]["rgb_image_2"]).exists()]
    val_items = [x for x in items if x["split"] == "val"]
    rng = random.Random(2026)
    rng.shuffle(train_items)
    if args.max_train_samples > 0:
        train_items = train_items[: args.max_train_samples]
    if args.max_val_samples > 0:
        val_items = val_items[: args.max_val_samples]

    print(f"[Stage 2B] QG-3DGC + Qwen2.5-VL-7B LoRA | train_with_rgb={len(train_items)} | val={len(val_items)}", flush=True)

    # 1. Load pretrained High-Res 128x128x16 QG-3DGC backbone
    base_3d = QG3DGCModel(in_channels=8, mid_channels=96, q_dim=512, num_classes=20, num_3d_tokens=32, llm_hidden_dim=3584)
    qg_wrapped = OptionContrastiveQG3DGC(base_3d, q_dim=512, d_bridge=256)
    ckpt = torch.load(args.qg3dgc_ckpt, map_location="cpu", weights_only=True)
    qg_wrapped.load_state_dict(ckpt["model_state_dict"])
    qg_wrapped = qg_wrapped.to(device)
    print(f"  Loaded pretrained High-Res QG-3DGC from {args.qg3dgc_ckpt} (val_acc={ckpt.get('val_acc', 0):.2f}%)", flush=True)

    # 2. Load Qwen2.5-VL-7B-Instruct in BF16 + LoRA
    processor = AutoProcessor.from_pretrained(args.qwen_path, min_pixels=256 * 28 * 28, max_pixels=448 * 28 * 28)
    qwen = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.qwen_path,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.eval_only and (out_dir / "lora_adapter").exists():
        qwen = PeftModel.from_pretrained(qwen, str(out_dir / "lora_adapter"))
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        qwen = get_peft_model(qwen, lora_cfg)
        qwen.print_trainable_parameters()

    model = Latent3DMultimodalWrapper(qwen, qg_wrapped, freeze_3d_cnn=True).to(device)
    if args.eval_only and (out_dir / "bridge_state.pt").exists():
        b_state = torch.load(out_dir / "bridge_state.pt", map_location=device, weights_only=True)
        model.qg3dgc.base.injector.load_state_dict(b_state["injector"])
        model.token_ln.load_state_dict(b_state["token_ln"])

    vox_bank = CachedVoxelBank(grid_shape=(128, 128, 16))

    if not args.eval_only:
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
        total_steps = max(1, (len(train_items) * args.epochs) // args.grad_accum)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

        model.train()
        qwen.enable_input_require_grads()
        optimizer.zero_grad(set_to_none=True)
        step = 0
        running_loss = 0.0
        t0 = time.time()

        for epoch in range(1, args.epochs + 1):
            rng.shuffle(train_items)
            for idx, item in enumerate(train_items, start=1):
                f8, ob = vox_bank.get(item)
                opt_str = " ".join([f"{k}: {item['options'][k]}" for k in ["A", "B", "C", "D"]])
                q_emb = torch.from_numpy(deterministic_text_embedding(f"[{item['task_subtype']}] {item['question']} {opt_str}", 512)).unsqueeze(0).to(device)
                opt_embs = torch.from_numpy(
                    np.stack([deterministic_text_embedding(f"{item['question']} => {item['options'][k]}", 512) for k in ["A", "B", "C", "D"]], axis=0)
                ).unsqueeze(0).to(device)
                t_epi = torch.tensor([EPI_TO_IDX.get(item["geometry_gt"]["epistemic_state"], 1)], dtype=torch.long, device=device)

                enc = prepare_multimodal_sample(processor, item, include_target=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, logs = model.forward_train(
                        input_ids=enc["input_ids"].to(device),
                        attention_mask=enc["attention_mask"].to(device),
                        labels=enc["labels"].to(device),
                        pixel_values=enc.get("pixel_values").to(device) if "pixel_values" in enc else None,
                        image_grid_thw=enc.get("image_grid_thw").to(device) if "image_grid_thw" in enc else None,
                        voxel_obs=f8.unsqueeze(0).to(device),
                        obs_binary=ob.unsqueeze(0).to(device),
                        q_emb=q_emb,
                        opt_embs=opt_embs,
                        target_epistemic=t_epi,
                    )
                    (loss / args.grad_accum).backward()

                running_loss += logs["loss_total"]
                if idx % args.grad_accum == 0 or idx == len(train_items):
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    if step % 25 == 0 or idx == len(train_items):
                        avg_l = running_loss / min(args.grad_accum * 25, idx)
                        running_loss = 0.0
                        vram = torch.cuda.max_memory_allocated() / (1024**3)
                        print(f"  [Ep {epoch}/{args.epochs} | sample {idx}/{len(train_items)} | step {step}] loss={avg_l:.4f} | VRAM={vram:.1f}GB | {time.time()-t0:.0f}s", flush=True)

            # Save checkpoint after each epoch
            qwen.save_pretrained(str(out_dir / "lora_adapter"))
            torch.save(
                {"injector": model.qg3dgc.base.injector.state_dict(), "token_ln": model.token_ln.state_dict()},
                out_dir / "bridge_state.pt",
            )
            print(f"[Stage 2B] Saved Epoch {epoch} checkpoint -> {out_dir}", flush=True)

    # Fast Batched Evaluation on Official Val Seq 08 (left-padded for A800 throughput!)
    print(f"[Stage 2B Eval] Generating end-to-end predictions on {len(val_items)} official Val Seq 08 samples (eval_bs={args.eval_batch_size})...", flush=True)
    model.eval()
    processor.tokenizer.padding_side = "left"
    pred_path = Path(args.pred_out)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    t_eval = time.time()
    preds: List[Dict[str, Any]] = []

    ebs = max(1, args.eval_batch_size)
    with pred_path.open("w", encoding="utf-8") as fout:
        for b_start in range(0, len(val_items), ebs):
            batch_items = val_items[b_start : b_start + ebs]
            f8_list, ob_list, q_list, opt_list = [], [], [], []
            prompt_strs: List[str] = []
            pil_imgs: List[Image.Image] = []
            all_have_img = True

            for item in batch_items:
                f8, ob = vox_bank.get(item)
                f8_list.append(f8)
                ob_list.append(ob)
                opt_str = " ".join([f"{k}: {item['options'][k]}" for k in ["A", "B", "C", "D"]])
                q_list.append(torch.from_numpy(deterministic_text_embedding(f"[{item['task_subtype']}] {item['question']} {opt_str}", 512)))
                opt_list.append(
                    torch.from_numpy(
                        np.stack([deterministic_text_embedding(f"{item['question']} => {item['options'][k]}", 512) for k in ["A", "B", "C", "D"]], axis=0)
                    )
                )
                rgb_p = item["inputs"].get("rgb_image_2")
                if rgb_p and Path(rgb_p).exists():
                    img = Image.open(rgb_p).convert("RGB")
                    pil_imgs.append(img)
                    user_content = [{"type": "image", "image": img}, {"type": "text", "text": format_sample_prompt(item)}]
                else:
                    all_have_img = False
                    user_content = [{"type": "text", "text": format_sample_prompt(item)}]
                msgs = [
                    {"role": "system", "content": [{"type": "text", "text": VLM_EVAL_SYSTEM_PROMPT}]},
                    {"role": "user", "content": user_content},
                ]
                prompt_strs.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

            enc = processor(
                text=prompt_strs,
                images=pil_imgs if (all_have_img and pil_imgs) else None,
                padding=True,
                return_tensors="pt",
            )
            gen_ids, out3d = model.generate_answer(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
                pixel_values=enc.get("pixel_values").to(device) if "pixel_values" in enc else None,
                image_grid_thw=enc.get("image_grid_thw").to(device) if "image_grid_thw" in enc else None,
                voxel_obs=torch.stack(f8_list, dim=0).to(device),
                obs_binary=torch.stack(ob_list, dim=0).to(device),
                q_emb=torch.stack(q_list, dim=0).to(device),
                opt_embs=torch.stack(opt_list, dim=0).to(device),
                max_new_tokens=64,
            )
            out_txts = processor.batch_decode(gen_ids, skip_special_tokens=True)
            u_3ds = out3d["focused_epistemic_u"].float().cpu().tolist()
            for item, out_txt, u_3d in zip(batch_items, out_txts, u_3ds):
                parsed = parse_json_output(out_txt)
                try:
                    u_llm = float(parsed.get("epistemic_uncertainty"))
                except (TypeError, ValueError):
                    u_llm = float(u_3d)
                parsed["epistemic_uncertainty"] = round(0.6 * float(u_3d) + 0.4 * u_llm, 4)
                parsed["sample_id"] = item["sample_id"]
                parsed["protocol"] = "qg_3dgc_qwen7b_lora"
                preds.append(parsed)
                fout.write(json.dumps(parsed, ensure_ascii=False) + "\n")

            done = min(b_start + ebs, len(val_items))
            if done % 320 == 0 or done == len(val_items):
                print(f"  [Eval] {done}/{len(val_items)} done ({time.time()-t_eval:.1f}s)", flush=True)

    print(f"[Stage 2B] Saved {len(preds)} predictions -> {pred_path}", flush=True)


if __name__ == "__main__":
    main()
