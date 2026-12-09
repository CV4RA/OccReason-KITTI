"""
Fast Batched Zero-Shot VLM Evaluator on OccReason-KITTI-v4-Clean Val Seq 08 (4,716 samples).
Supports:
  - Qwen2.5-VL-7B-Instruct (text_only & rgb_2d) with exact choice-token Softmax Entropy H(p_LM(A,B,C,D))!
  - Qwen2.5-VL-72B-Instruct-AWQ (rgb_2d via vLLM if available, with prompt-level env_risk + choice logprobs)!
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_v4_dualhead_3d import compute_aurc
from scripts.train_v4_multimodal_lora import V4_SYSTEM_PROMPT, extract_choice_token_entropy, parse_v4_json

LETTERS = ["A", "B", "C", "D"]


def format_zs_prompt(sample: Dict[str, Any], mode: str) -> str:
    ctx = "Input: Front RGB camera image only." if mode == "rgb_2d" else "Input: Text description only (no sensor image or 3D scan)."
    opts = sample["options"]
    return (
        f"{ctx}\n"
        f"Question: {sample['question']}\n"
        f"A. {opts['A']}\nB. {opts['B']}\nC. {opts['C']}\nD. {opts['D']}\n"
        'Respond ONLY with valid JSON: {"choice": "A|B|C|D", "env_risk": <0.0-1.0>, "numeric_estimate": <float|null>}'
    )


def eval_hf_7b(args, val_items: List[Dict[str, Any]]) -> None:
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    device = torch.device("cuda")
    processor = AutoProcessor.from_pretrained(args.model_path, min_pixels=256 * 28 * 28, max_pixels=448 * 28 * 28)
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map={"": 0}
    )
    model.eval()
    letter_ids = [processor.tokenizer.encode(ch, add_special_tokens=False)[-1] for ch in LETTERS]

    preds = []
    t0 = time.time()
    with torch.no_grad():
        for b0 in range(0, len(val_items), args.batch_size):
            batch = val_items[b0 : b0 + args.batch_size]
            p_strs = []
            imgs = []
            for x in batch:
                if args.mode == "rgb_2d":
                    img = Image.open(x["inputs"]["rgb_image_2"]).convert("RGB")
                    imgs.append(img)
                    u_content = [{"type": "image", "image": img}, {"type": "text", "text": format_zs_prompt(x, args.mode)}]
                else:
                    u_content = [{"type": "text", "text": format_zs_prompt(x, args.mode)}]
                msgs = [
                    {"role": "system", "content": [{"type": "text", "text": V4_SYSTEM_PROMPT}]},
                    {"role": "user", "content": u_content},
                ]
                p_strs.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

            if args.mode == "rgb_2d":
                enc = processor(text=p_strs, images=imgs, padding=True, return_tensors="pt")
            else:
                enc = processor(text=p_strs, padding=True, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}

            gen_out = model.generate(
                **enc,
                max_new_tokens=48,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=model.config.eos_token_id,
            )
            prompt_len = enc["input_ids"].shape[1]
            new_ids = gen_out.sequences[:, prompt_len:]
            lm_ents, lm_ics = extract_choice_token_entropy(new_ids, gen_out.scores, letter_ids)
            txts = processor.batch_decode(new_ids, skip_special_tokens=True)

            for x, txt, lm_e, lm_ic in zip(batch, txts, lm_ents, lm_ics):
                parsed = parse_v4_json(txt)
                try:
                    ue = float(parsed.get("env_risk"))
                    if not (0.0 <= ue <= 1.0):
                        ue = 0.5
                except (TypeError, ValueError):
                    ue = 0.5
                preds.append({
                    "sample_id": x["sample_id"],
                    "task_subtype": x["task_subtype"],
                    "choice": parsed["choice"],
                    "u_env": round(ue, 4),
                    "u_model": lm_e,
                    "lm_choice_entropy": lm_e,
                    "lm_inv_conf": lm_ic,
                    "numeric_estimate": parsed.get("numeric_estimate"),
                    "gt_answer": x["answer"],
                    "gt_y_env": int(x["geometry_gt"]["y_env"]),
                })
            if (b0 + args.batch_size) % 640 == 0 or (b0 + args.batch_size) >= len(val_items):
                print(f"  [{args.mode}] {min(b0 + args.batch_size, len(val_items))}/{len(val_items)} ({time.time()-t0:.1f}s)", flush=True)

    Path(args.pred_out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.pred_out).open("w", encoding="utf-8") as fout:
        for p in preds:
            fout.write(json.dumps(p, ensure_ascii=False) + "\n")

    acc = np.mean([p["choice"] == p["gt_answer"] for p in preds]) * 100.0
    env_p = [p for p in preds if p["task_subtype"] == "V4-ENV"]
    env_auc = roc_auc_score([p["gt_y_env"] for p in env_p], [p["u_env"] for p in env_p]) * 100.0
    errs = np.array([0 if p["choice"] == p["gt_answer"] else 1 for p in preds], dtype=np.float64)
    mod_auc = roc_auc_score(errs, [p["u_model"] for p in preds]) * 100.0
    print(f"[ZS {args.mode} DONE] ValAcc={acc:.2f}% | V4-ENV AUROC={env_auc:.2f}% | U_model ErrAUROC={mod_auc:.2f}%", flush=True)


def eval_vllm_72b(args, val_items: List[Dict[str, Any]]) -> None:
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    processor = AutoProcessor.from_pretrained(args.model_path)
    llm = LLM(
        model=args.model_path,
        quantization="awq",
        dtype="half",
        enforce_eager=True,
        max_num_seqs=32,
        gpu_memory_utilization=0.90,
        max_model_len=2048,
        limit_mm_per_prompt={"image": 1},
        trust_remote_code=True,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=56, logprobs=6)
    letter_ids = [processor.tokenizer.encode(ch, add_special_tokens=False)[-1] for ch in LETTERS]

    preds = []
    t0 = time.time()
    chunk = 256
    for c0 in range(0, len(val_items), chunk):
        batch = val_items[c0 : c0 + chunk]
        reqs = []
        for x in batch:
            img = Image.open(x["inputs"]["rgb_image_2"]).convert("RGB").resize((620, 188))
            msgs = [
                {"role": "system", "content": [{"type": "text", "text": V4_SYSTEM_PROMPT}]},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": format_zs_prompt(x, "rgb_2d")}]},
            ]
            p_str = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            reqs.append({"prompt": p_str, "multi_modal_data": {"image": img}})
        outs = llm.generate(reqs, sampling_params=sp, use_tqdm=False)
        for x, o in zip(batch, outs):
            out0 = o.outputs[0]
            txt = out0.text
            parsed = parse_v4_json(txt)
            # Extract exact logprob entropy on first A/B/C/D token emitted
            lm_e, lm_ic = 0.5, 0.5
            if out0.logprobs:
                for tok_id, lp_dict in zip(out0.token_ids, out0.logprobs):
                    if tok_id in letter_ids and lp_dict:
                        lps = []
                        for lid in letter_ids:
                            if lid in lp_dict:
                                lps.append(float(lp_dict[lid].logprob))
                            else:
                                lps.append(-12.0)
                        lps_arr = np.array(lps, dtype=np.float64)
                        lps_arr -= np.max(lps_arr)
                        p4 = np.exp(lps_arr)
                        p4 /= np.sum(p4)
                        lm_e = round(float(-np.sum(p4 * np.log(np.clip(p4, 1e-7, 1.0))) / math.log(4.0)), 4)
                        lm_ic = round(float(1.0 - np.max(p4)), 4)
                        break
            try:
                ue = float(parsed.get("env_risk"))
                if not (0.0 <= ue <= 1.0):
                    ue = 0.5
            except (TypeError, ValueError):
                ue = 0.5
            preds.append({
                "sample_id": x["sample_id"],
                "task_subtype": x["task_subtype"],
                "choice": parsed["choice"],
                "u_env": round(ue, 4),
                "u_model": lm_e,
                "lm_choice_entropy": lm_e,
                "lm_inv_conf": lm_ic,
                "numeric_estimate": parsed.get("numeric_estimate"),
                "gt_answer": x["answer"],
                "gt_y_env": int(x["geometry_gt"]["y_env"]),
            })
        print(f"  [72B vLLM] {min(c0 + chunk, len(val_items))}/{len(val_items)} ({time.time()-t0:.1f}s)", flush=True)

    Path(args.pred_out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.pred_out).open("w", encoding="utf-8") as fout:
        for p in preds:
            fout.write(json.dumps(p, ensure_ascii=False) + "\n")

    acc = np.mean([p["choice"] == p["gt_answer"] for p in preds]) * 100.0
    env_p = [p for p in preds if p["task_subtype"] == "V4-ENV"]
    env_auc = roc_auc_score([p["gt_y_env"] for p in env_p], [p["u_env"] for p in env_p]) * 100.0
    errs = np.array([0 if p["choice"] == p["gt_answer"] else 1 for p in preds], dtype=np.float64)
    mod_auc = roc_auc_score(errs, [p["u_model"] for p in preds]) * 100.0
    print(f"[72B vLLM DONE] ValAcc={acc:.2f}% | V4-ENV AUROC={env_auc:.2f}% | U_model ErrAUROC={mod_auc:.2f}%", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v4-jsonl", type=str, default="outputs/v4_clean/occreason_kitti_v4_clean.jsonl")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--mode", type=str, choices=["text_only", "rgb_2d", "vllm_72b_rgb"], required=True)
    parser.add_argument("--pred-out", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    items = [json.loads(l) for l in Path(args.v4_jsonl).open("r", encoding="utf-8") if l.strip()]
    val_items = [x for x in items if x["split"] == "val"]
    print(f"[ZeroShot v4 | mode={args.mode}] Val={len(val_items)} | model={args.model_path}", flush=True)
    if args.mode == "vllm_72b_rgb":
        eval_vllm_72b(args, val_items)
    else:
        eval_hf_7b(args, val_items)


if __name__ == "__main__":
    main()
