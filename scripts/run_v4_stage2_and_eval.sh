#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=python

echo "=== [1/6] Stage 2A: Flagship QG-3DGC-v4 + Qwen2.5-VL-7B LoRA ==="
$PY -u scripts/train_v4_multimodal_lora.py \
  --mode qg3dgc_lora \
  --out-dir checkpoints/v4_qg3dgc_qwen7b_lora \
  --pred-out outputs/v4_clean/pred_v4_qg3dgc_qwen7b_lora.jsonl \
  --max-train 14500 --epochs 1 --micro-bs 4 --grad-accum 4 --lr 1.5e-4 --eval-bs 16

echo "=== [2/6] Stage 2B: Fair Supervised RGB-Only Qwen2.5-VL-7B LoRA ==="
$PY -u scripts/train_v4_multimodal_lora.py \
  --mode rgb_only_lora \
  --out-dir checkpoints/v4_rgb_only_qwen7b_lora \
  --pred-out outputs/v4_clean/pred_v4_rgb_only_qwen7b_lora.jsonl \
  --max-train 14500 --epochs 1 --micro-bs 4 --grad-accum 4 --lr 1.5e-4 --eval-bs 16

echo "=== [3/6] Zero-Shot Qwen2.5-VL-7B (Text-Only) ==="
$PY -u scripts/eval_v4_zeroshot.py \
  --model-path artifacts/Qwen2.5-VL-7B-Instruct \
  --mode text_only \
  --pred-out outputs/v4_clean/pred_v4_zs_qwen7b_text.jsonl \
  --batch-size 48

echo "=== [4/6] Zero-Shot Qwen2.5-VL-7B (RGB-2D) ==="
$PY -u scripts/eval_v4_zeroshot.py \
  --model-path artifacts/Qwen2.5-VL-7B-Instruct \
  --mode rgb_2d \
  --pred-out outputs/v4_clean/pred_v4_zs_qwen7b_rgb.jsonl \
  --batch-size 32

echo "=== [5/6] Zero-Shot Qwen2.5-VL-72B-AWQ (RGB-2D via vLLM) ==="
$PY -u scripts/eval_v4_zeroshot.py \
  --model-path artifacts/Qwen2.5-VL-72B-Instruct-AWQ \
  --mode vllm_72b_rgb \
  --pred-out outputs/v4_clean/pred_v4_zs_qwen72b_rgb.jsonl || echo "WARN: 72B vLLM failed, continuing audit"

echo "=== [6/6] Running Complete v4 Statistical & Scientific Audit ==="
$PY -u scripts/audit_v4_complete.py \
  --v4-jsonl outputs/v4_clean/occreason_kitti_v4_clean.jsonl \
  --pred-dir outputs/v4_clean \
  --out-json outputs/v4_clean/v4_complete_audit.json

echo "=== ALL V4 PIPELINE STAGES COMPLETED ==="
