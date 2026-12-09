# Reproduction

## Environment

Run from the repository root. Training targets Linux with a CUDA-capable NVIDIA GPU and BF16 support. Install a PyTorch build compatible with your NVIDIA driver. Use a separate `vllm==0.11.0` environment for the 72B AWQ baseline.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/build_occreason_pipeline.py --dry-run --output outputs/diag_smoke.jsonl
~~~

## Build from sensor files

Prepare the [dataset layout](DATA.md). Each Clean builder fits its own train-split thresholds. Use archived annotations when comparing against frozen predictions.

~~~bash
python scripts/build_occreason_v4_clean.py --data-root data/semantickitti
python scripts/build_occreason_clean_blind.py --data-root data/semantickitti
~~~

## Clean Seq 08

Train the dual-head reference with the archived Diag Stage 1 initialization. Use `--v4-jsonl` to point to relocated annotations.

~~~bash
python scripts/train_v4_dualhead_3d.py --epochs 5 \
  --init-ckpt checkpoints/qg_3dgc_full36k/qg_3dgc_best.pt
~~~

The [stage-two runner](../scripts/run_v4_stage2_and_eval.sh) shows the supervised LoRA, zero-shot, and audit commands. Its default 7B model path is `artifacts/Qwen2.5-VL-7B-Instruct`.

## Clean blind test

Stage 1 initializes from scratch with training sequences 00–07. Stage 2 uses the output from that run for its 3D reference. The [split manifest](../results/blind_test_seq09_10/split_manifest.json) identifies all three splits.

~~~bash
python scripts/train_blind_stage1_3d.py \
  --ckpt-dir checkpoints/blind_seq09_10/stage1_3d_scratch

python scripts/train_blind_stage2_lora.py --mode qg3dgc_lora \
  --ckpt-dir checkpoints/blind_seq09_10 \
  --stage1-ckpt checkpoints/blind_seq09_10/stage1_3d_scratch/stage1_3d_best.pt \
  --qwen-path artifacts/Qwen2.5-VL-7B-Instruct
~~~

Pass `--mode rgb_only_lora` for the RGB baseline or `--mode zs_rgb_2d` for zero-shot RGB. Pass `--eval-only` to use the archived LoRA and bridge files. Use `--data-dir outputs/blind_local` if you relocated the archive.

The blind-test audit uses the archived natural-prevalence predictions. Paper analysis and plotting scripts live in `paper/scripts/`. Some plotting scripts also need manuscript figures. Older diagnostic ablation scripts use generated context files.
