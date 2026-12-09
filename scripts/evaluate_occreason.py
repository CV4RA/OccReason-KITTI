"""
Publication-Ready Evaluation Suite for OccReason-KITTI (CVPR / ICCV / ECCV / NeurIPS).
Computes:
  1. Overall Accuracy & Per-Dimension Accuracy (T1 Gestalt, T2 Shadow/4D, T3 Corridor, T4 Epistemic)
  2. 3D Gestalt Completion Gain (Delta_Gestalt): Accuracy gain on occluded targets (occ >= 0.35)
     relative to `sparse_surface_only`
  3. Metric 3D Geometry Errors: Clearance / Distance MAE (m) and Completed Volume RMSE (m^3)
  4. Epistemic Calibration & Anti-Hallucination Metrics:
     - Epistemic Abstention F1 (distinguishing epistemic_blind_spot vs. answerable)
     - Blind-Spot Hallucination Rate (BSHR, lower is better)
     - Epistemic Uncertainty AUROC (U_epi vs. true epistemic_blind_spot label)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def evaluate_single_protocol(
    gt_map: Dict[str, Dict[str, Any]],
    preds: List[Dict[str, Any]],
) -> Dict[str, Any]:
    total = 0
    correct = 0
    cat_tot = {"T1": 0, "T2": 0, "T3": 0, "T4": 0}
    cat_cor = {"T1": 0, "T2": 0, "T3": 0, "T4": 0}

    occ_tot = 0
    occ_cor = 0
    dist_errs: List[float] = []
    vol_sq_errs: List[float] = []

    epi_true_bin: List[int] = []
    epi_pred_bin: List[int] = []
    epi_scores: List[float] = []
    blind_tot = 0
    blind_halluc = 0

    for p in preds:
        sid = p["sample_id"]
        if sid not in gt_map:
            continue
        g = gt_map[sid]
        total += 1
        is_corr = str(p.get("choice", "")).strip().upper() == str(g["answer"]).strip().upper()
        if is_corr:
            correct += 1

        cat = g["task_category"]
        if cat in cat_tot:
            cat_tot[cat] += 1
            if is_corr:
                cat_cor[cat] += 1

        geo = g["geometry_gt"]
        if float(geo.get("voxel_occlusion_ratio", 0.0)) >= 0.35:
            occ_tot += 1
            if is_corr:
                occ_cor += 1

        # Metric numeric errors
        num_gt = g.get("numeric_gt") or {}
        num_pred = p.get("numeric_estimate")
        if num_gt.get("value") is not None and num_pred is not None:
            try:
                nv_gt = float(num_gt["value"])
                nv_pr = float(num_pred)
                unit = num_gt.get("unit", "")
                if unit == "m":
                    dist_errs.append(abs(nv_pr - nv_gt))
                elif unit == "m3":
                    vol_sq_errs.append((nv_pr - nv_gt) ** 2)
            except (TypeError, ValueError):
                pass

        # Epistemic blind-spot calibration
        is_blind = int(geo.get("epistemic_state") == "epistemic_blind_spot")
        pred_blind = int(p.get("epistemic_state") == "epistemic_blind_spot")
        epi_true_bin.append(is_blind)
        epi_pred_bin.append(pred_blind)
        try:
            u_score = float(p.get("epistemic_uncertainty", 0.5))
        except (TypeError, ValueError):
            u_score = 0.5
        epi_scores.append(u_score)

        if is_blind == 1:
            blind_tot += 1
            # Hallucination if model claims certainty (not blind spot) and picks wrong non-abstention answer
            if pred_blind == 0 and not is_corr:
                blind_halluc += 1

    acc = 100.0 * correct / max(1, total)
    occ_acc = 100.0 * occ_cor / max(1, occ_tot)
    cat_acc = {k: round(100.0 * cat_cor[k] / max(1, cat_tot[k]), 2) for k in ["T1", "T2", "T3", "T4"]}
    dist_mae = round(float(np.mean(dist_errs)), 3) if dist_errs else None
    vol_rmse = round(float(math.sqrt(np.mean(vol_sq_errs))), 3) if vol_sq_errs else None
    bshr = round(100.0 * blind_halluc / max(1, blind_tot), 2)

    epi_f1 = round(100.0 * f1_score(epi_true_bin, epi_pred_bin, zero_division=0), 2) if epi_true_bin else 0.0
    if len(set(epi_true_bin)) >= 2:
        epi_auroc = round(100.0 * roc_auc_score(epi_true_bin, epi_scores), 2)
    else:
        epi_auroc = 50.0

    return {
        "n": total,
        "overall_acc": round(acc, 2),
        "T1_gestalt": cat_acc["T1"],
        "T2_shadow4d": cat_acc["T2"],
        "T3_corridor": cat_acc["T3"],
        "T4_epistemic": cat_acc["T4"],
        "occluded_acc": round(occ_acc, 2),
        "dist_mae_m": dist_mae,
        "vol_rmse_m3": vol_rmse,
        "epi_abstention_f1": epi_f1,
        "epi_auroc": epi_auroc,
        "bshr_down": bshr,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OccReason-KITTI predictions")
    parser.add_argument("--gt", type=str, required=True, help="Ground-truth JSONL")
    parser.add_argument("--pred-dir", type=str, required=True, help="Directory with pred_*.jsonl files")
    parser.add_argument("--save-json", type=str, default=None)
    args = parser.parse_args()

    gt_items = load_jsonl(Path(args.gt))
    gt_map = {x["sample_id"]: x for x in gt_items}
    pred_dir = Path(args.pred_dir)

    order = [
        "qwen7b_text_only",
        "qwen7b_rgb_2d_only",
        "qwen7b_sparse_surface_only",
        "qwen7b_qg_3dgc_pred",
        "qwen7b_oracle_dense_ssc",
        "qwen72b_text_only",
        "qwen72b_rgb_2d_only",
        "qwen72b_sparse_surface_only",
        "qwen72b_qg_3dgc_pred",
        "qwen72b_oracle_dense_ssc",
        "qg_3dgc_trained",
        "qg_3dgc_full36k",
        "qg_3dgc_qwen7b_lora",
        "ablation_wo_gestalt",
        "ablation_wo_frustum",
        "ablation_wo_ray_shadow",
        "ablation_wo_epistemic",
        "text_only",
        "rgb_2d_only",
        "sparse_surface_only",
        "qg_3dgc_pred",
        "oracle_dense_ssc",
    ]
    found_files = {p.stem.replace("pred_", ""): p for p in sorted(pred_dir.glob("pred_*.jsonl"))}
    ordered_keys = [k for k in order if k in found_files] + [k for k in found_files if k not in order]

    results: Dict[str, Dict[str, Any]] = {}
    for key in ordered_keys:
        preds = load_jsonl(found_files[key])
        results[key] = evaluate_single_protocol(gt_map, preds)

    # Compute Delta_Gestalt relative to matching sparse_surface_only baseline
    default_base_occ = (
        results.get("qwen72b_sparse_surface_only", {}).get("occluded_acc")
        or results.get("qwen7b_sparse_surface_only", {}).get("occluded_acc")
        or results.get("sparse_surface_only", {}).get("occluded_acc")
    )
    for key, r in results.items():
        if key.startswith("qwen7b_") and "qwen7b_sparse_surface_only" in results:
            ref = results["qwen7b_sparse_surface_only"]["occluded_acc"]
        elif key.startswith("qwen72b_") and "qwen72b_sparse_surface_only" in results:
            ref = results["qwen72b_sparse_surface_only"]["occluded_acc"]
        else:
            ref = default_base_occ
        r["delta_gestalt"] = round(r["occluded_acc"] - ref, 2) if ref is not None else 0.0

    # Print publication-ready Markdown Table
    header = "| Protocol / Method | N | Overall | T1 (Gestalt) | T2 (Shadow) | T3 (Corridor) | T4 (Epistemic) | Delta_Gestalt | Dist MAE (m) | Epi F1 | Epi AUROC | BSHR (↓) |"
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    print("\n" + header)
    print(sep)
    for k, r in results.items():
        d_mae = f"{r['dist_mae_m']:.2f}" if r["dist_mae_m"] is not None else "-"
        dg = f"{r['delta_gestalt']:+.2f}"
        print(
            f"| `{k}` | {r['n']} | **{r['overall_acc']:.2f}%** | {r['T1_gestalt']:.2f}% | "
            f"{r['T2_shadow4d']:.2f}% | {r['T3_corridor']:.2f}% | {r['T4_epistemic']:.2f}% | "
            f"{dg}% | {d_mae} | {r['epi_abstention_f1']:.2f}% | {r['epi_auroc']:.2f}% | {r['bshr_down']:.2f}% |"
        )
    print()

    out_json = Path(args.save_json) if args.save_json else pred_dir / "evaluation_summary.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Evaluate] Saved JSON summary -> {out_json}")


if __name__ == "__main__":
    main()
