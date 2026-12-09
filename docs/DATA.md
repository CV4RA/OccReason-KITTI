# Data and model artifacts

## Sensor inputs

Extract SemanticKITTI scene-completion voxels v1.1 and KITTI odometry color images into the same directory. The builders use sequences 00 through 10.

~~~text
data/semantickitti/
  dataset/sequences/00/
    image_2/000000.png
    voxels/000000.bin
    voxels/000000.label
    voxels/000000.invalid
    voxels/000000.occluded
~~~

The `.bin` file contains single-scan voxel occupancy. SemanticKITTI documents `.occluded` as a mask aggregated across the poses used for scene completion. [SemanticKITTI format and downloads](https://semantic-kitti.org/dataset) · [KITTI odometry downloads](https://www.cvlibs.net/datasets/kitti/eval_odometry.php)

## Data archives

| File | Contents |
| --- | --- |
| `occreason_kitti_full37k_v3.jsonl.gz` | Original 36,134 Diag QA records |
| `plan_b_predictions_and_logs_6514.tar.gz` | Frozen Diag predictions and experiment summaries |
| `occreason-kitti-clean-v4.zip` | Clean annotations and frozen Seq 08 predictions in `outputs/v4_clean/` |
| `occreason-kitti-blind-seq09-10.zip` | Blind annotations, split manifest, natural-prevalence subsets, and frozen predictions in `outputs/blind_test_seq09_10/` |

The [benchmark-data branch](https://github.com/CV4RA/OccReason-KITTI/tree/benchmark-data/data-release/archives) hosts the four data archives. The [manifest](../data-release/release-manifest.json) lists counts, sizes, and SHA-256 digests. The paper analyses read the two Diag archives from `data/archives/`.

For training or inference, point a copy of the annotations at local sensor files. `--require` checks the named files before saving.

~~~bash
python scripts/relocate_annotations.py \
  outputs/v4_clean/occreason_kitti_v4_clean.jsonl \
  outputs/v4_clean/occreason_kitti_local.jsonl \
  --data-root data/semantickitti \
  --require rgb_image_2 voxel_input_bin voxel_label voxel_occluded
~~~

For the blind trainers, save the relocated file as `outputs/blind_local/occreason_clean_blind.jsonl` and pass `--data-dir outputs/blind_local`.

## Weight archives

Extract the project archives at the repository root. The Clean v4 archive contains Stage 1 weights. The two Clean v4 Stage 2 systems have frozen predictions in the data archive.

| File | Contents |
| --- | --- |
| `trained_checkpoints_qg3dgc_and_lora.tar.gz` | Diag 3D checkpoint, multimodal bridge, and LoRA adapter |
| `occreason-kitti-clean-v4-weights.zip` | Clean v4 dual-head 3D checkpoint |
| `occreason-kitti-blind-seq09-10-weights.zip` | Blind Stage 1, fused blind bridge and LoRA, RGB-only blind LoRA |

Obtain upstream base models from their model cards. [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) · [Qwen2.5-VL-72B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-VL-72B-Instruct-AWQ)

## Attribution

The annotations derive QA records and query-region geometry from SemanticKITTI and KITTI. Cite Jens Behley et al., *SemanticKITTI: A Dataset for Semantic Scene Understanding of LiDAR Sequences* (ICCV 2019), and Andreas Geiger, Philip Lenz, and Raquel Urtasun, *Are We Ready for Autonomous Driving? The KITTI Vision Benchmark Suite* (CVPR 2012). SemanticKITTI-derived records use CC BY-NC-SA 4.0. Original KITTI assets retain their upstream terms. [SemanticKITTI license](https://semantic-kitti.org/dataset#license) · [KITTI data terms](https://www.cvlibs.net/datasets/kitti/) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
