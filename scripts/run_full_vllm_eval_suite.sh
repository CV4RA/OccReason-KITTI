#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
BENCH="outputs/occreason_kitti_v2_hardened.jsonl"
QG_CTX="outputs/eval_v2/qg3dgc_val_predicted_context.json"
OUT_DIR="outputs/eval_v2"
mkdir -p "$OUT_DIR" logs

wait_for_vllm() {
  local port="$1"
  local logf="$2"
  echo "[vLLM] Waiting for server on port $port..."
  for i in $(seq 1 180); do
    if curl -s "http://127.0.0.1:${port}/v1/models" | grep -q '"id"'; then
      echo "[vLLM] Server on port $port is READY! (${i}s)"
      return 0
    fi
    sleep 2
  done
  echo "[vLLM] ERROR: Timed out waiting for port $port. Tail of $logf:"
  tail -n 40 "$logf"
  return 1
}

stop_vllm() {
  pkill -f "vllm serve" || true
  pkill -f "vllm.entrypoints" || true
  sleep 4
}

# ==============================================================================
# 1. Qwen2.5-VL-7B-Instruct (A800 80GB Saturated: util=0.88, max-num-seqs=64)
# ==============================================================================
stop_vllm
echo "=== [Stage 1/2] Launching vLLM for Qwen2.5-VL-7B-Instruct ==="
vllm serve artifacts/Qwen2.5-VL-7B-Instruct \
  --served-model-name Qwen2.5-VL-7B-Instruct \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.88 \
  --max-model-len 4096 \
  --max-num-seqs 64 \
  --limit-mm-per-prompt '{"image": 1}' \
  > logs/vllm_7b.log 2>&1 &

wait_for_vllm 8000 logs/vllm_7b.log

python -u scripts/run_diagnostic_baselines.py \
  --benchmark "$BENCH" \
  --split val \
  --protocols text_only,rgb_2d_only,sparse_surface_only,qg_3dgc_pred,oracle_dense_ssc \
  --vlm-base-url http://127.0.0.1:8000/v1 \
  --vlm-model Qwen2.5-VL-7B-Instruct \
  --qg3dgc-context "$QG_CTX" \
  --concurrency 32 \
  --prefix qwen7b_ \
  --output-dir "$OUT_DIR"

stop_vllm

# ==============================================================================
# 2. Qwen2.5-VL-72B-Instruct-AWQ (A800 80GB Marlin AWQ: util=0.90, max-num-seqs=32)
# ==============================================================================
echo "=== [Stage 2/2] Launching vLLM (awq_marlin) for Qwen2.5-VL-72B-Instruct-AWQ ==="
vllm serve artifacts/Qwen2.5-VL-72B-Instruct-AWQ \
  --served-model-name Qwen2.5-VL-72B-Instruct-AWQ \
  --quantization awq_marlin \
  --host 127.0.0.1 --port 8000 \
  --dtype half \
  --gpu-memory-utilization 0.90 \
  --max-model-len 4096 \
  --max-num-seqs 32 \
  --limit-mm-per-prompt '{"image": 1}' \
  > logs/vllm_72b_awq.log 2>&1 &

wait_for_vllm 8000 logs/vllm_72b_awq.log

python -u scripts/run_diagnostic_baselines.py \
  --benchmark "$BENCH" \
  --split val \
  --protocols text_only,rgb_2d_only,sparse_surface_only,qg_3dgc_pred,oracle_dense_ssc \
  --vlm-base-url http://127.0.0.1:8000/v1 \
  --vlm-model Qwen2.5-VL-72B-Instruct-AWQ \
  --qg3dgc-context "$QG_CTX" \
  --concurrency 24 \
  --prefix qwen72b_ \
  --output-dir "$OUT_DIR"

stop_vllm

echo "=== FINAL PUBLICATION TABLE 1 EVALUATION ==="
python -u scripts/evaluate_occreason.py \
  --gt "$BENCH" \
  --pred-dir "$OUT_DIR" \
  --save-json "$OUT_DIR/final_table1_results.json"

echo "=== FULL_VLLM_EVAL_SUITE_DONE ==="
