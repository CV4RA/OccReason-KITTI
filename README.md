# OccReason-KITTI

**Spatial question answering and occluded-region occupancy on SemanticKITTI**

[Download data](https://github.com/CV4RA/OccReason-KITTI/tree/benchmark-data/data-release/archives) · [Data and licenses](docs/DATA.md) · [Reproduction](docs/REPRODUCE.md) · [Checksums](data-release/SHA256SUMS)

OccReason-KITTI pairs single-sweep LiDAR or front RGB with spatial questions built using SemanticKITTI scene-completion targets. QG-3DGC estimates occupancy in the query region and answer error. The multimodal reference combines a 3D token bridge with Qwen2.5-VL-7B and LoRA.

## Protocols

| Protocol | Train | Validation | Blind test |
| --- | --- | --- | --- |
| Diag (v3) | 00–07, 09–10 · 29,620 questions | 08 · 6,514 | — |
| Clean (v4) | 00–07, 09–10 · 21,049 questions | 08 · 4,716 | — |
| Clean blind | 00–07 · 18,629 questions | 08 · 4,822 | 09–10 · 3,781 |

The two Clean protocols fit separate training bins and produce different validation samples. Blind-test Stage 1 runs from random initialization. The Diag and Clean v4 checkpoints use training data from sequences 09–10.

## Archived results

The LiDAR reference achieves 72.05% ENV AUROC on Clean Seq 08 and 73.02% on the blind Seq 09–10 test. On the blind test, multimodal QG-3DGC LoRA and RGB-only LoRA reach 54.14% and 51.23% overall accuracy, respectively. [Clean results](results/v4_clean/v4_complete_audit.json) · [Blind results](results/blind_test_seq09_10/results_blind_test.json) · [Blind split manifest](results/blind_test_seq09_10/split_manifest.json)

## Audit the frozen predictions

Run from the repository root with Python 3.10 or newer.

~~~bash
python -m pip install "numpy>=1.26" "scipy>=1.11" "scikit-learn>=1.4"
python -m zipfile -e occreason-kitti-clean-v4.zip .
python -m zipfile -e occreason-kitti-blind-seq09-10.zip .
python scripts/audit_v4_complete.py
python scripts/audit_blind_test_complete.py
~~~

For training and new predictions, use the [data guide](docs/DATA.md) and [reproduction guide](docs/REPRODUCE.md).

## License

Project code uses the [MIT License](LICENSE). SemanticKITTI-derived records use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See [data credits and terms](docs/DATA.md).
