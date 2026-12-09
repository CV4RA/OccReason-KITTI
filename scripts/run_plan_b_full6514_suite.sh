#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

BENCH="outputs/occreason_kitti_full37k_v3.jsonl"
QG_CTX="outputs/eval_v3_full/qg3dgc_val6514_predicted_context.json"
OUT_T1="outputs/eval_v3_full"
OUT_T2="outputs/eval_v3_ablation"
mkdir -p "$OUT_T1" "$OUT_T2" logs

wait_for_vllm() {
  local port="$1"
  local logf="$2"
  echo "[vLLM] Waiting for server on port $port..."
  for i in $(seq 1 180); do
    if curl -s "http://127.0.0.1:${port}/v1/models" | grep -q '"id"'; then
      echo "[vLLM] Server READY on port $port ($((i*2))s)!"
      return 0
    fi
    sleep 2
  done
  tail -n 40 "$logf"
  return 1
}

stop_vllm() {
  pkill -f "vllm serve" || true
  pkill -f "vllm.entrypoints" || true
  sleep 4
}

# ==============================================================================
# STAGE 2B: End-to-End Latent 3D QG-3DGC + Qwen2.5-VL-7B LoRA Joint Fine-Tuning
# ==============================================================================
echo "=== [Plan B - 1/4] Stage 2B: End-to-End QG-3DGC + Qwen2.5-VL-7B LoRA Joint Training & Full 6,514 Eval ==="
python -u scripts/train_qg3dgc_qwen7b_lora.py \
  --benchmark-jsonl "$BENCH" \
  --qg3dgc-ckpt checkpoints/qg_3dgc_full36k/qg_3dgc_best.pt \
  --qwen-path artifacts/Qwen2.5-VL-7B-Instruct \
  --output-dir checkpoints/qg3dgc_qwen7b_lora \
  --pred-out "$OUT_T1/pred_qg_3dgc_qwen7b_lora.jsonl" \
  --max-train-samples 8000 \
  --max-val-samples 0 \
  --eval-batch-size 32 \
  --epochs 2 \
  --grad-accum 16 \
  --lr 1.5e-4 \
  --lora-r 32

# ==============================================================================
# STAGE 3B: Table 2 Complete 4-Variant Architectural Ablation (Full 6,514 Val)
# ==============================================================================
echo "=== [Plan B - 2/4] Stage 3B: 4-Variant Ablation Study on Full 36K (6,514 Val) ==="
python -u scripts/run_ablation_suite.py \
  --benchmark-jsonl "$BENCH" \
  --output-dir "$OUT_T2" \
  --grid-shape 128,128,16 \
  --mid-channels 64 \
  --epochs 5 \
  --batch-size 32 \
  --lr 3e-4

cp -f "$OUT_T1/pred_qg_3dgc_full36k.jsonl" "$OUT_T2/pred_qg_3dgc_full36k.jsonl" || true
python -u scripts/evaluate_occreason.py \
  --gt "$BENCH" \
  --pred-dir "$OUT_T2" \
  --save-json "$OUT_T2/final_plan_b_ablation_table2_6514.json"

# ==============================================================================
# STAGE 3A-1: Qwen2.5-VL-7B-Instruct Full 6,514 Val Seq 08 (All 5 Protocols)
# ==============================================================================
stop_vllm
echo "=== [Plan B - 3/4] Stage 3A-1: Qwen2.5-VL-7B-Instruct Full 6,514 Evaluation (vLLM util=0.88, 48x) ==="
vllm serve artifacts/Qwen2.5-VL-7B-Instruct \
  --served-model-name Qwen2.5-VL-7B-Instruct \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.88 \
  --max-model-len 4096 \
  --max-num-seqs 64 \
  --limit-mm-per-prompt '{"image": 1}' \
  > logs/vllm_planb_7b.log 2>&1 &

wait_for_vllm 8000 logs/vllm_planb_7b.log

python -u scripts/run_diagnostic_baselines.py \
  --benchmark "$BENCH" \
  --split val \
  --protocols text_only,rgb_2d_only,sparse_surface_only,qg_3dgc_pred,oracle_dense_ssc \
  --vlm-base-url http://127.0.0.1:8000/v1 \
  --vlm-model Qwen2.5-VL-7B-Instruct \
  --qg3dgc-context "$QG_CTX" \
  --concurrency 48 \
  --prefix qwen7b_ \
  --output-dir "$OUT_T1"

stop_vllm

# ==============================================================================
# STAGE 3A-2: Qwen2.5-VL-72B-Instruct-AWQ Full 6,514 Val Seq 08 (All 5 Protocols)
# ==============================================================================
echo "=== [Plan B - 4/4] Stage 3A-2: Qwen2.5-VL-72B-Instruct-AWQ Full 6,514 Evaluation (Marlin util=0.90, 32x) ==="
vllm serve artifacts/Qwen2.5-VL-72B-Instruct-AWQ \
  --served-model-name Qwen2.5-VL-72B-Instruct-AWQ \
  --quantization awq_marlin \
  --host 127.0.0.1 --port 8000 \
  --dtype half \
  --gpu-memory-utilization 0.90 \
  --max-model-len 4096 \
  --max-num-seqs 32 \
  --limit-mm-per-prompt '{"image": 1}' \
  > logs/vllm_planb_72b.log 2>&1 &

wait_for_vllm 8000 logs/vllm_planb_72b.log

python -u scripts/run_diagnostic_baselines.py \
  --benchmark "$BENCH" \
  --split val \
  --protocols text_only,rgb_2d_only,sparse_surface_only,qg_3dgc_pred,oracle_dense_ssc \
  --vlm-base-url http://127.0.0.1:8000/v1 \
  --vlm-model Qwen2.5-VL-72B-Instruct-AWQ \
  --qg3dgc-context "$QG_CTX" \
  --concurrency 32 \
  --prefix qwen72b_ \
  --output-dir "$OUT_T1"

stop_vllm

echo "=== FINAL PLAN B PUBLICATION TABLE 1 (FULL N=6,514 OFFICIAL VAL SEQ 08) ==="
python -u scripts/evaluate_occreason.py \
  --gt "$BENCH" \
  --pred-dir "$OUT_T1" \
  --save-json "$OUT_T1/final_plan_b_table1_6514.json"

echo "=== PLAN_B_ALL_EXPERIMENTS_COMPLETED ==="
