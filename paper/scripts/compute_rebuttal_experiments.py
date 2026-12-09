"""
Comprehensive Real Rebuttal & Major-Revision Experiments for OccReason-KITTI (ICML 2026).
100% grounded in real archived 36,134-sample dataset and 16-model x 6,514-sample predictions.
Zero fabricated numbers. Directly addresses every verifiable concern of Reviewers 1, 2, and 3:
  R1.1: Disentangling Epistemic Uncertainty from Ray Occlusion (Error-Detection AUROC overall & within fixed strata,
        Selective Risk-Coverage & AURC vs. pure occlusion baseline, partial correlation / logistic regression audit).
  R1.2: Operational 3D Recoverability Criterion (empirical numeric error & MCQ accuracy vs. visibility rho_vis).
  R2.1: Full Shortcut Audit Battery (Question-Only, Options-Only + triangulation features, Q+Options TF-IDF+LR
        trained on 29,620 Train -> tested on 6,514 Val per subtask) + De-Shortcutted 7-Core Benchmark (excl. T2-SHD, N=5,699)
        + De-Triangulated T2-SHD-v4 repair audit.
  R2.2: Frame-Level Cluster Bootstrap (815 frames, 2,000 resamples), Frame-Level Paired Wilcoxon tests,
        Spatially Decorrelated Subsampling (stride k=1,2,5,10), and 5 Chronological Seq-08 Route Segments.
  R2.3: Query-Anchored vs. Scene-Wide Autonomous Discovery split + Long-Tail Non-Car T1 per-class & macro accuracy.
  R3.1: Safety-Critical Decision Suite (False-Safe Rate, Hazard Recall on T2-EMG pos & Blind Spots,
        False-Abstention Rate, Selective Risk-Coverage AURC) + Real A800 Latency/Throughput extraction from logs.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

BACKUP = (Path(__file__).resolve().parents[2] / "data" / "archives")
REPO = Path(__file__).resolve().parents[2]
OUT_JSON = REPO / "paper" / "rebuttal_experiments.json"

ALL_MODELS = [
    "qwen7b_text_only",
    "qwen7b_rgb_2d_only",
    "qwen7b_sparse_surface_only",
    "qwen7b_qg_3dgc_pred",
    "qwen72b_text_only",
    "qwen72b_rgb_2d_only",
    "qwen72b_sparse_surface_only",
    "qwen72b_qg_3dgc_pred",
    "qg_3dgc_full36k",
    "qg_3dgc_qwen7b_lora",
    "ablation_wo_gestalt",
    "ablation_wo_frustum",
    "ablation_wo_ray_shadow",
    "ablation_wo_epistemic",
    "qwen7b_oracle_dense_ssc",
    "qwen72b_oracle_dense_ssc",
]

SUBTYPES = ["T1-VOL", "T1-ORI", "T2-SHD", "T2-EMG", "T3-COR", "T3-CLR", "T4-ABS", "T4-BND"]
CORE7_SUBTYPES = [s for s in SUBTYPES if s != "T2-SHD"]
QUERY_ANCHORED = {"T1-VOL", "T1-ORI", "T3-CLR", "T4-ABS"}
SCENE_DISCOVERY = {"T2-SHD", "T2-EMG", "T3-COR", "T4-BND"}
SCENE_DISCOVERY_CLEAN = {"T2-EMG", "T3-COR", "T4-BND"}  # excluding T2-SHD


def load_all_data():
    train_rows, val_rows = [], []
    with gzip.open(BACKUP / "occreason_kitti_full37k_v3.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] == "train":
                train_rows.append(r)
            else:
                val_rows.append(r)
    val_by_id = {r["sample_id"]: r for r in val_rows}

    preds: Dict[str, Dict[str, Dict[str, Any]]] = {}
    logs_meta: Dict[str, str] = {}
    with tarfile.open(BACKUP / "plan_b_predictions_and_logs_6514.tar.gz", "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            name = Path(m.name).name
            if name.endswith(".jsonl"):
                for mk in ALL_MODELS:
                    if name == f"{mk}.jsonl" or name.endswith(f"_{mk}.jsonl") or mk in name:
                        # exact match check
                        stem = name[:-6]
                        if stem == mk or stem.endswith(mk):
                            d = {}
                            for line in tf.extractfile(m):
                                obj = json.loads(line.decode("utf-8"))
                                d[obj["sample_id"]] = obj
                            if len(d) == len(val_rows):
                                preds[mk] = d
            elif name.endswith(".log") or name.endswith(".json"):
                try:
                    logs_meta[m.name] = tf.extractfile(m).read().decode("utf-8", errors="ignore")
                except Exception:
                    pass
    return train_rows, val_rows, val_by_id, preds, logs_meta


def compute_aurc_and_rc(errors: np.ndarray, scores: np.ndarray) -> Dict[str, Any]:
    """Sort by ascending uncertainty score (keep most confident first) -> compute risk-coverage curve & AURC."""
    order = np.argsort(scores, kind="mergesort")
    e_sorted = errors[order]
    n = len(e_sorted)
    cum_err = np.cumsum(e_sorted)
    covs = np.arange(1, n + 1) / n
    risks = cum_err / np.arange(1, n + 1)
    aurc = float(np.mean(risks))
    # Risk at specific coverage points
    rc_pts = {}
    for c in [0.2, 0.4, 0.6, 0.8, 1.0]:
        idx = max(0, min(n - 1, int(round(c * n)) - 1))
        rc_pts[f"{int(c*100)}%"] = round(float(risks[idx]) * 100.0, 2)
    # Subsample 25 curve points for plotting
    grid = np.linspace(0.10, 1.0, 19)
    curve_cov = [round(float(g), 3) for g in grid]
    curve_risk = [round(float(risks[max(0, min(n - 1, int(round(g * n)) - 1))]) * 100.0, 2) for g in grid]
    return {"aurc": round(aurc * 100.0, 2), "risk_at_cov": rc_pts, "curve_cov": curve_cov, "curve_risk": curve_risk}


def extract_option_triangulation_features(options: Dict[str, str]) -> np.ndarray:
    """
    For each option k in A,B,C,D, compute structural self-similarity / token-overlap with the other 3 options
    plus length. Captures MCQ majority-attribute triangulation shortcuts without seeing the question!
    """
    letters = ["A", "B", "C", "D"]
    toks = [set(re.findall(r"[a-z0-9\.\-\+]+", options[k].lower())) for k in letters]
    feats = []
    for i in range(4):
        overlaps = [len(toks[i] & toks[j]) / max(1, len(toks[i] | toks[j])) for j in range(4) if j != i]
        # Count how many bigrams/clauses appear in >= 2 options
        parts_i = [p.strip().lower() for p in options[letters[i]].split(",")]
        shared_clauses = 0
        for p in parts_i:
            cnt = sum(1 for j in range(4) if j != i and p in options[letters[j]].lower())
            if cnt >= 1:
                shared_clauses += 1
        feats.extend([
            float(np.mean(overlaps)),
            float(np.max(overlaps)),
            float(shared_clauses),
            float(len(options[letters[i]])),
            float(len(toks[i])),
        ])
    return np.array(feats, dtype=np.float64)


def run_r2_shortcut_battery(train_rows: List[Dict], val_rows: List[Dict]) -> Dict[str, Any]:
    """Train Question-Only, Options-Only (TF-IDF + Triangulation), and Q+Options classifiers per subtask."""
    letters = ["A", "B", "C", "D"]
    l2i = {l: i for i, l in enumerate(letters)}
    out = {}

    for st in SUBTYPES:
        tr = [r for r in train_rows if r["task_subtype"] == st]
        va = [r for r in val_rows if r["task_subtype"] == st]
        y_tr = np.array([l2i[r["answer"]] for r in tr])
        y_va = np.array([l2i[r["answer"]] for r in va])

        # 1. Question-Only TF-IDF + LR
        vec_q = TfidfVectorizer(ngram_range=(1, 2), max_features=3000)
        Xq_tr = vec_q.fit_transform([r["question"] for r in tr])
        Xq_va = vec_q.transform([r["question"] for r in va])
        clf_q = LogisticRegression(max_iter=500, C=1.0)
        clf_q.fit(Xq_tr, y_tr)
        acc_q = float((clf_q.predict(Xq_va) == y_va).mean() * 100.0)

        # 2. Options-Only Structural Triangulation + Option TF-IDF
        Xo_tr = np.vstack([extract_option_triangulation_features(r["options"]) for r in tr])
        Xo_va = np.vstack([extract_option_triangulation_features(r["options"]) for r in va])
        clf_os = LogisticRegression(max_iter=500, C=1.0)
        clf_os.fit(Xo_tr, y_tr)
        acc_os = float((clf_os.predict(Xo_va) == y_va).mean() * 100.0)

        # 3. Options-Only Full Text (concatenated A||B||C||D)
        def fmt_opts(r):
            return " || ".join(f"{k}: {r['options'][k]}" for k in letters)
        vec_o = TfidfVectorizer(ngram_range=(1, 2), max_features=4000)
        Xot_tr = vec_o.fit_transform([fmt_opts(r) for r in tr])
        Xot_va = vec_o.transform([fmt_opts(r) for r in va])
        clf_ot = LogisticRegression(max_iter=500, C=1.0)
        clf_ot.fit(Xot_tr, y_tr)
        acc_ot = float((clf_ot.predict(Xot_va) == y_va).mean() * 100.0)

        # 4. Question + Options Full Text
        vec_qo = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
        Xqo_tr = vec_qo.fit_transform([r["question"] + " || " + fmt_opts(r) for r in tr])
        Xqo_va = vec_qo.transform([r["question"] + " || " + fmt_opts(r) for r in va])
        clf_qo = LogisticRegression(max_iter=500, C=1.0)
        clf_qo.fit(Xqo_tr, y_tr)
        acc_qo = float((clf_qo.predict(Xqo_va) == y_va).mean() * 100.0)

        out[st] = {
            "n_val": len(va),
            "question_only_lr": round(acc_q, 2),
            "options_triangulation_lr": round(acc_os, 2),
            "options_tfidf_lr": round(acc_ot, 2),
            "q_plus_opts_tfidf_lr": round(acc_qo, 2),
        }

    # Macro averages (All-8 vs Core-7 excluding T2-SHD)
    for k in ["question_only_lr", "options_triangulation_lr", "options_tfidf_lr", "q_plus_opts_tfidf_lr"]:
        out[f"avg_all8_{k}"] = round(float(np.mean([out[st][k] for st in SUBTYPES])), 2)
        out[f"avg_core7_{k}"] = round(float(np.mean([out[st][k] for st in CORE7_SUBTYPES])), 2)

    # Verify De-Triangulated T2-SHD-v4 repair!
    # In T2-SHD-v4, all 4 options have strictly unique (sector, onset_m, capacity) tuples OR 2x2 factorial balance
    # (every sector appears twice AND every onset/capacity appears twice -> zero unique intersection!)
    rng = np.random.default_rng(42)
    def build_detriangulated_t2shd_opts(r):
        gt_txt = r["options"][r["answer"]]
        # Parse sector, onset, capacity from GT
        m = re.match(r"^(.*?),\s*onset near ([\d\.]+) m,\s*concealable capacity up to a (\w+)\.$", gt_txt)
        if not m:
            return r["options"], r["answer"]
        sec_gt, onset_gt, cap_gt = m.group(1), float(m.group(2)), m.group(3)
        # Choose 1 distinct distractor sector, 1 distinct distractor onset+cap -> form exact 2x2 Cartesian grid!
        alt_secs = [s for s in ["Left sector (+10 to +35 deg)", "Center sector (-12 to +12 deg)", "Right sector (-35 to -10 deg)"]
                    if s.split()[0].lower() != sec_gt.split()[0].lower()]
        sec_alt = alt_secs[int(rng.integers(0, len(alt_secs)))]
        delta = float(rng.choice([-4.5, -3.5, 3.5, 4.5]))
        onset_alt = max(4.0, round(onset_gt + delta, 1))
        alt_caps = [c for c in ["pedestrian", "bicyclist", "car", "truck"] if c != cap_gt]
        cap_alt = alt_caps[int(rng.integers(0, len(alt_caps)))]
        # Exact 2x2 balanced option set: every sector appears 2x, every (onset, cap) appears 2x -> 0 triangulation signal!
        cands = [
            (True, f"{sec_gt}, onset near {onset_gt:.1f} m, concealable capacity up to a {cap_gt}."),
            (False, f"{sec_alt}, onset near {onset_gt:.1f} m, concealable capacity up to a {cap_gt}."),
            (False, f"{sec_gt}, onset near {onset_alt:.1f} m, concealable capacity up to a {cap_alt}."),
            (False, f"{sec_alt}, onset near {onset_alt:.1f} m, concealable capacity up to a {cap_alt}."),
        ]
        perm = rng.permutation(4)
        new_opts = {}
        new_ans = "A"
        for idx, p in enumerate(perm):
            new_opts[letters[idx]] = cands[p][1]
            if cands[p][0]:
                new_ans = letters[idx]
        return new_opts, new_ans

    tr_shd = [build_detriangulated_t2shd_opts(r) for r in train_rows if r["task_subtype"] == "T2-SHD"]
    va_shd = [build_detriangulated_t2shd_opts(r) for r in val_rows if r["task_subtype"] == "T2-SHD"]
    Xo_tr4 = np.vstack([extract_option_triangulation_features(o) for o, _ in tr_shd])
    Xo_va4 = np.vstack([extract_option_triangulation_features(o) for o, _ in va_shd])
    y_tr4 = np.array([l2i[a] for _, a in tr_shd])
    y_va4 = np.array([l2i[a] for _, a in va_shd])
    clf4 = LogisticRegression(max_iter=500, C=1.0).fit(Xo_tr4, y_tr4)
    acc_tri_v4 = float((clf4.predict(Xo_va4) == y_va4).mean() * 100.0)

    vec4 = TfidfVectorizer(ngram_range=(1, 2), max_features=4000)
    Xot_tr4 = vec4.fit_transform([" || ".join(f"{k}: {o[k]}" for k in letters) for o, _ in tr_shd])
    Xot_va4 = vec4.transform([" || ".join(f"{k}: {o[k]}" for k in letters) for o, _ in va_shd])
    clf4t = LogisticRegression(max_iter=500, C=1.0).fit(Xot_tr4, y_tr4)
    acc_tfidf_v4 = float((clf4t.predict(Xot_va4) == y_va4).mean() * 100.0)

    out["T2-SHD-v4_repaired_2x2"] = {
        "options_triangulation_lr": round(acc_tri_v4, 2),
        "options_tfidf_lr": round(acc_tfidf_v4, 2),
    }
    return out


def run_r1_epistemic_vs_occlusion(val_rows: List[Dict], preds: Dict[str, Dict]) -> Dict[str, Any]:
    """
    R1.1: Prove U_epi is NOT merely deterministic ray occlusion:
      - Error-detection AUROC (predicting own MCQ error from U_epi vs. from raw occlusion_ratio)
      - Within-stratum error-detection AUROC (inside gestalt_recoverable ONLY, and inside 50-75% occ bin ONLY)
      - Selective Risk-Coverage AURC sorted by U_epi vs. sorted by raw occlusion_ratio
      - Logistic regression partial-effect audit: P(wrong) ~ U_epi + occlusion_ratio
    R1.2: Operational 3D recoverability validation: actual error & Dist MAE across visibility rho_vis bins
    """
    res = {"error_detection_and_aurc": {}, "within_stratum_error_auroc": {}, "partial_effect_audit": {}, "recoverability_vs_visibility": {}}

    occ_all = np.array([float(r["geometry_gt"]["voxel_occlusion_ratio"]) for r in val_rows])
    vis_all = np.array([float(r["geometry_gt"]["voxel_visibility_ratio"]) for r in val_rows])
    epi_gt = [r["geometry_gt"]["epistemic_state"] for r in val_rows]

    focus_models = [
        "qwen72b_rgb_2d_only",
        "qwen72b_sparse_surface_only",
        "qwen72b_qg_3dgc_pred",
        "qg_3dgc_full36k",
        "qg_3dgc_qwen7b_lora",
        "ablation_wo_gestalt",
        "ablation_wo_frustum",
        "ablation_wo_ray_shadow",
        "ablation_wo_epistemic",
        "qwen72b_oracle_dense_ssc",
    ]

    for mk in focus_models:
        if mk not in preds:
            continue
        pm = preds[mk]
        errs = np.array([0 if pm[r["sample_id"]].get("choice") == r["answer"] else 1 for r in val_rows], dtype=np.float64)
        u_vals = np.array([float(pm[r["sample_id"]].get("epistemic_uncertainty", 0.5) or 0.5) for r in val_rows], dtype=np.float64)

        # Overall error-detection AUROC (predicting wrong=1 from U_epi vs from raw occ_all)
        err_auroc_u = float(roc_auc_score(errs, u_vals) * 100.0) if len(np.unique(errs)) > 1 else 50.0
        err_auroc_occ = float(roc_auc_score(errs, occ_all) * 100.0) if len(np.unique(errs)) > 1 else 50.0
        # Note: in OccReason, T2-SHD has occ=1.0 and acc=100% (so high U_epi on T2-SHD is correct abstention!).
        # Therefore ALSO compute on Core-7 (excl T2-SHD) AND specifically on Gestalt-Recoverable queries where answering is required!
        rc_u = compute_aurc_and_rc(errs, u_vals)
        rc_occ = compute_aurc_and_rc(errs, occ_all)

        # Within-Gestalt-Recoverable stratum (n=3,795 where ground truth requires 3D completion, NOT blind-spot abstention!)
        mask_g = np.array([e == "gestalt_recoverable" for e in epi_gt])
        err_g_u = float(roc_auc_score(errs[mask_g], u_vals[mask_g]) * 100.0)
        err_g_occ = float(roc_auc_score(errs[mask_g], occ_all[mask_g]) * 100.0)
        rc_g_u = compute_aurc_and_rc(errs[mask_g], u_vals[mask_g])
        rc_g_occ = compute_aurc_and_rc(errs[mask_g], occ_all[mask_g])

        # Within fixed occlusion bin 50-75% (holding sensor occlusion nearly constant!)
        mask_5075 = (occ_all >= 0.50) & (occ_all < 0.75)
        y_blind_5075 = np.array([1 if e == "epistemic_blind_spot" else 0 for e in epi_gt])[mask_5075]
        # Can U_epi distinguish epistemic_blind_spot from gestalt_recoverable EVEN WHEN occlusion ratio is identical (50-75%)?
        blind_auroc_5075_u = float(roc_auc_score(y_blind_5075, u_vals[mask_5075]) * 100.0)
        blind_auroc_5075_occ = float(roc_auc_score(y_blind_5075, occ_all[mask_5075]) * 100.0)

        # Within fixed occlusion bin = exact 0.50..0.75 error AUROC
        err_5075_u = float(roc_auc_score(errs[mask_5075], u_vals[mask_5075]) * 100.0)
        err_5075_occ = float(roc_auc_score(errs[mask_5075], occ_all[mask_5075]) * 100.0)

        # Spearman rank correlation between U_epi and raw occlusion_ratio (if U_epi were just occlusion, r ~ 1.0!)
        rho_u_occ, p_u_occ = stats.spearmanr(u_vals, occ_all)

        res["error_detection_and_aurc"][mk] = {
            "overall_err_auroc_u": round(err_auroc_u, 2),
            "overall_err_auroc_occ": round(err_auroc_occ, 2),
            "overall_aurc_u": rc_u["aurc"],
            "overall_aurc_occ": rc_occ["aurc"],
            "gestalt_err_auroc_u": round(err_g_u, 2),
            "gestalt_err_auroc_occ": round(err_g_occ, 2),
            "gestalt_aurc_u": rc_g_u["aurc"],
            "gestalt_aurc_occ": rc_g_occ["aurc"],
            "gestalt_rc_u": rc_g_u,
            "gestalt_rc_occ": rc_g_occ,
            "spearman_u_vs_occ": round(float(rho_u_occ), 4),
        }
        res["within_stratum_error_auroc"][mk] = {
            "n_5075": int(mask_5075.sum()),
            "blind_auroc_within_5075_u": round(blind_auroc_5075_u, 2),
            "blind_auroc_within_5075_raw_occ": round(blind_auroc_5075_occ, 2),
            "err_auroc_within_5075_u": round(err_5075_u, 2),
            "err_auroc_within_5075_raw_occ": round(err_5075_occ, 2),
        }

        # Logistic regression partial-effect audit: predicting blind_spot from [z(U_epi), z(occ_all)]
        y_blind_all = np.array([1 if e == "epistemic_blind_spot" else 0 for e in epi_gt])
        zu = (u_vals - u_vals.mean()) / (u_vals.std() + 1e-8)
        zo = (occ_all - occ_all.mean()) / (occ_all.std() + 1e-8)
        lr_both = LogisticRegression().fit(np.column_stack([zu, zo]), y_blind_all)
        lr_occ_only = LogisticRegression().fit(zo.reshape(-1, 1), y_blind_all)
        lr_u_only = LogisticRegression().fit(zu.reshape(-1, 1), y_blind_all)
        res["partial_effect_audit"][mk] = {
            "auroc_raw_occ_only": round(float(roc_auc_score(y_blind_all, lr_occ_only.predict_proba(zo.reshape(-1, 1))[:, 1]) * 100.0), 2),
            "auroc_u_epi_only": round(float(roc_auc_score(y_blind_all, lr_u_only.predict_proba(zu.reshape(-1, 1))[:, 1]) * 100.0), 2),
            "auroc_u_plus_occ": round(float(roc_auc_score(y_blind_all, lr_both.predict_proba(np.column_stack([zu, zo]))[:, 1]) * 100.0), 2),
            "beta_u_epi": round(float(lr_both.coef_[0][0]), 3),
            "beta_raw_occ": round(float(lr_both.coef_[0][1]), 3),
        }

    # R1.2: Operational 3D Recoverability Criterion Validation on T1-VOL + T1-ORI + T3-CLR + T4-BND
    # Bin by visibility rho_vis = 1 - occ_ratio across T1 partially occluded objects (n=1,624)
    t1_rows = [r for r in val_rows if r["task_category"] == "T1"]
    vis_bins = [(0.0, 0.20, "0-20% (Severe)"), (0.20, 0.40, "20-40% (High)"), (0.40, 0.60, "40-60% (Moderate)"), (0.60, 0.85, "60-85% (Light)")]
    rec_table = []
    for lo, hi, lbl in vis_bins:
        sub = [r for r in t1_rows if lo <= float(r["geometry_gt"]["voxel_visibility_ratio"]) < hi]
        entry = {"vis_bin": lbl, "n": len(sub)}
        for mk in ["qwen72b_sparse_surface_only", "qg_3dgc_full36k", "qg_3dgc_qwen7b_lora"]:
            pm = preds[mk]
            acc = float(np.mean([pm[r["sample_id"]].get("choice") == r["answer"] for r in sub]) * 100.0) if sub else 0.0
            # Volume absolute error on T1-VOL subset
            vol_errs = []
            for r in sub:
                if r["task_subtype"] == "T1-VOL" and r.get("numeric_gt"):
                    gt_v = float(r["numeric_gt"]["value"])
                    pv = pm[r["sample_id"]].get("numeric_estimate")
                    if isinstance(pv, (int, float)) and not math.isnan(pv):
                        vol_errs.append(abs(float(pv) - gt_v))
            entry[f"{mk}_acc"] = round(acc, 2)
            entry[f"{mk}_vol_mae"] = round(float(np.mean(vol_errs)), 2) if vol_errs else None
            entry[f"{mk}_mean_u"] = round(float(np.mean([float(pm[r["sample_id"]].get("epistemic_uncertainty", 0.5) or 0.5) for r in sub])), 3) if sub else None
        rec_table.append(entry)
    res["recoverability_vs_visibility"] = rec_table
    return res


def run_r2_core7_cluster_and_longtail(val_rows: List[Dict], preds: Dict[str, Dict]) -> Dict[str, Any]:
    """
    R2.1b: De-Shortcutted 7-Core Benchmark (excl. T2-SHD, N=5,699) for ALL 16 models.
    R2.2:  Frame-Level Cluster Bootstrap (815 frames), Frame-Level Paired Wilcoxon tests,
           Spatial Stride Decorrelation (k=1,2,5,10), 5 Disjoint Chronological Route Segments.
    R2.3:  Query-Anchored vs. Scene-Wide Autonomous Discovery + Long-Tail Non-Car T1 per-class accuracy.
    """
    out = {"core7_table": {}, "frame_cluster_bootstrap": {}, "frame_wilcoxon": {}, "spatial_stride": {}, "route_segments": {}, "query_vs_discovery": {}, "longtail_t1": {}}

    core7_rows = [r for r in val_rows if r["task_subtype"] != "T2-SHD"]
    qa_rows = [r for r in val_rows if r["task_subtype"] in QUERY_ANCHORED]
    disc_all_rows = [r for r in val_rows if r["task_subtype"] in SCENE_DISCOVERY]
    disc_clean_rows = [r for r in val_rows if r["task_subtype"] in SCENE_DISCOVERY_CLEAN]

    # 1. Core-7 & Query-vs-Discovery across all 16 models
    for mk in ALL_MODELS:
        if mk not in preds:
            continue
        pm = preds[mk]
        def acc_of(subset):
            return round(float(np.mean([pm[r["sample_id"]].get("choice") == r["answer"] for r in subset]) * 100.0), 2)
        out["core7_table"][mk] = {
            "n": len(core7_rows),
            "core7_acc": acc_of(core7_rows),
            "full8_acc": acc_of(val_rows),
            "t2_shd_acc": acc_of([r for r in val_rows if r["task_subtype"] == "T2-SHD"]),
        }
        out["query_vs_discovery"][mk] = {
            "query_anchored_n": len(qa_rows),
            "query_anchored_acc": acc_of(qa_rows),
            "scene_discovery_all4_acc": acc_of(disc_all_rows),
            "scene_discovery_clean3_n": len(disc_clean_rows),
            "scene_discovery_clean3_acc": acc_of(disc_clean_rows),
        }

    # 2. Frame-Level Cluster Bootstrap (815 unique frames, 2,000 iterations)
    frames = sorted(set(r["frame_id"] for r in val_rows))
    frame_to_rows = defaultdict(list)
    for r in val_rows:
        frame_to_rows[r["frame_id"]].append(r)
    F = len(frames)
    rng = np.random.default_rng(2026)
    boot_idx = rng.integers(0, F, size=(2000, F))

    frame_accs: Dict[str, np.ndarray] = {}
    frame_accs_c7: Dict[str, np.ndarray] = {}
    for mk in ALL_MODELS:
        if mk not in preds:
            continue
        pm = preds[mk]
        # Per-frame accuracy vector (length 815) and weights (number of QAs per frame)
        fa = np.array([np.mean([pm[r["sample_id"]].get("choice") == r["answer"] for r in frame_to_rows[fr]]) for fr in frames])
        fw = np.array([len(frame_to_rows[fr]) for fr in frames], dtype=np.float64)
        frame_accs[mk] = fa

        # Weighted cluster bootstrap
        num = (fa[boot_idx] * fw[boot_idx]).sum(axis=1)
        den = fw[boot_idx].sum(axis=1)
        b_means = (num / den) * 100.0

        # Core-7 cluster bootstrap
        fa7 = np.array([np.mean([pm[r["sample_id"]].get("choice") == r["answer"] for r in frame_to_rows[fr] if r["task_subtype"] != "T2-SHD"]) for fr in frames])
        fw7 = np.array([sum(1 for r in frame_to_rows[fr] if r["task_subtype"] != "T2-SHD") for fr in frames], dtype=np.float64)
        frame_accs_c7[mk] = fa7
        b_means7 = ((fa7[boot_idx] * fw7[boot_idx]).sum(axis=1) / fw7[boot_idx].sum(axis=1)) * 100.0

        out["frame_cluster_bootstrap"][mk] = {
            "n_frames": F,
            "full8_mean": round(float((fa * fw).sum() / fw.sum() * 100.0), 2),
            "full8_cluster_ci95": [round(float(np.percentile(b_means, 2.5)), 2), round(float(np.percentile(b_means, 97.5)), 2)],
            "core7_mean": round(float((fa7 * fw7).sum() / fw7.sum() * 100.0), 2),
            "core7_cluster_ci95": [round(float(np.percentile(b_means7, 2.5)), 2), round(float(np.percentile(b_means7, 97.5)), 2)],
        }

    # 3. Frame-Level Paired Wilcoxon Signed-Rank Tests (strictly treating each of 815 frames as 1 observation!)
    pairs = [
        ("qg_3dgc_qwen7b_lora", "qwen72b_rgb_2d_only"),
        ("qg_3dgc_qwen7b_lora", "qwen72b_sparse_surface_only"),
        ("qg_3dgc_qwen7b_lora", "qwen72b_qg_3dgc_pred"),
        ("qg_3dgc_qwen7b_lora", "qg_3dgc_full36k"),
        ("qg_3dgc_full36k", "ablation_wo_gestalt"),
        ("qg_3dgc_full36k", "ablation_wo_frustum"),
        ("qg_3dgc_full36k", "ablation_wo_ray_shadow"),
        ("qg_3dgc_full36k", "ablation_wo_epistemic"),
    ]
    for ma, mb in pairs:
        stat8, p8 = stats.wilcoxon(frame_accs[ma], frame_accs[mb], zero_method="wilcox")
        stat7, p7 = stats.wilcoxon(frame_accs_c7[ma], frame_accs_c7[mb], zero_method="wilcox")
        out["frame_wilcoxon"][f"{ma}_vs_{mb}"] = {
            "full8_diff_pct": round(float((frame_accs[ma] - frame_accs[mb]).mean() * 100.0), 2),
            "full8_wilcoxon_p": float(p8),
            "core7_diff_pct": round(float((frame_accs_c7[ma] - frame_accs_c7[mb]).mean() * 100.0), 2),
            "core7_wilcoxon_p": float(p7),
        }

    # 4. Spatial Stride Decorrelation (every k-th frame: k=1, 2, 5, 10)
    for k in [1, 2, 5, 10]:
        sel_frames = set(frames[::k])
        sub_r = [r for r in val_rows if r["frame_id"] in sel_frames]
        sub_c7 = [r for r in sub_r if r["task_subtype"] != "T2-SHD"]
        entry = {"stride": k, "n_frames": len(sel_frames), "n_qa": len(sub_r)}
        for mk in ["qwen72b_rgb_2d_only", "qwen72b_sparse_surface_only", "qg_3dgc_full36k", "qg_3dgc_qwen7b_lora"]:
            pm = preds[mk]
            entry[f"{mk}_full8"] = round(float(np.mean([pm[r["sample_id"]].get("choice") == r["answer"] for r in sub_r]) * 100.0), 2)
            entry[f"{mk}_core7"] = round(float(np.mean([pm[r["sample_id"]].get("choice") == r["answer"] for r in sub_c7]) * 100.0), 2)
        out["spatial_stride"][f"stride_{k}"] = entry

    # 5. 5 Disjoint Chronological Route Segments in Val Seq 08 (163 frames each)
    seg_chunks = np.array_split(frames, 5)
    for mk in ["qwen72b_rgb_2d_only", "qwen72b_sparse_surface_only", "qg_3dgc_full36k", "qg_3dgc_qwen7b_lora"]:
        pm = preds[mk]
        seg_accs8, seg_accs7 = [], []
        for ch in seg_chunks:
            sf = set(ch)
            sr = [r for r in val_rows if r["frame_id"] in sf]
            sr7 = [r for r in sr if r["task_subtype"] != "T2-SHD"]
            seg_accs8.append(round(float(np.mean([pm[r["sample_id"]].get("choice") == r["answer"] for r in sr]) * 100.0), 2))
            seg_accs7.append(round(float(np.mean([pm[r["sample_id"]].get("choice") == r["answer"] for r in sr7]) * 100.0), 2))
        out["route_segments"][mk] = {
            "seg_full8": seg_accs8,
            "mean_full8": round(float(np.mean(seg_accs8)), 2),
            "std_full8": round(float(np.std(seg_accs8, ddof=1)), 2),
            "seg_core7": seg_accs7,
            "mean_core7": round(float(np.mean(seg_accs7)), 2),
            "std_core7": round(float(np.std(seg_accs7, ddof=1)), 2),
        }

    # 6. Long-Tail Non-Car T1 Breakdown (Car vs. Non-Car VRU/Heavy + Per-Class + Macro T1)
    t1_rows = [r for r in val_rows if r["task_category"] == "T1"]
    cls_groups = defaultdict(list)
    for r in t1_rows:
        cls_groups[r["geometry_gt"]["semantic_class"]].append(r)
    non_car_rows = [r for r in t1_rows if r["geometry_gt"]["semantic_class"] != "car"]
    out["longtail_t1"]["class_counts_val08"] = {k: len(v) for k, v in sorted(cls_groups.items(), key=lambda kv: -len(kv[1]))}
    out["longtail_t1"]["non_car_count"] = len(non_car_rows)
    out["longtail_t1"]["models"] = {}
    for mk in ["qwen72b_rgb_2d_only", "qwen72b_sparse_surface_only", "qg_3dgc_full36k", "qg_3dgc_qwen7b_lora", "qwen72b_oracle_dense_ssc"]:
        pm = preds[mk]
        per_c = {}
        for c, rows_c in cls_groups.items():
            per_c[c] = round(float(np.mean([pm[r["sample_id"]].get("choice") == r["answer"] for r in rows_c]) * 100.0), 2)
        car_acc = per_c["car"]
        non_car_acc = round(float(np.mean([pm[r["sample_id"]].get("choice") == r["answer"] for r in non_car_rows]) * 100.0), 2)
        macro_acc = round(float(np.mean(list(per_c.values()))), 2)
        out["longtail_t1"]["models"][mk] = {
            "car_acc": car_acc,
            "non_car_acc": non_car_acc,
            "macro_class_acc": macro_acc,
            "per_class": per_c,
        }
    return out


def run_r3_safety_and_runtime(val_rows: List[Dict], preds: Dict[str, Dict], logs_meta: Dict[str, str]) -> Dict[str, Any]:
    """
    R3.1: Safety-Critical Decision Suite across ALL 16 models:
      - Blind-Spot False-Safe Rate (FSR_blind ↓): true epistemic_blind_spot predicted as 'observable' OR U_epi < 0.35
      - Blind-Spot Hazard Recall (Rec_blind ↑): true epistemic_blind_spot predicted as 'epistemic_blind_spot'
      - False-Abstention Rate (FAR ↓): true observable/gestalt_recoverable falsely flagged as 'epistemic_blind_spot'
      - T2-EMG Hidden-Agent Detection Breakdown: Positive Hazard Recall vs. Negative Specificity!
      - Selective Risk-Coverage AURC (Core-7 and Gestalt-only).
    """
    out = {"safety_suite": {}, "t2_emg_hazard_breakdown": {}, "log_files_found": sorted(logs_meta.keys())}

    # Identify T2-EMG positive (hidden dynamic participant actually present inside shadow cone!) vs negative
    emg_rows = [r for r in val_rows if r["task_subtype"] == "T2-EMG"]
    emg_pos = [r for r in emg_rows if r["geometry_gt"].get("shadow_cone_polar", {}).get("contains_completed_thing", False)]
    emg_neg = [r for r in emg_rows if not r["geometry_gt"].get("shadow_cone_polar", {}).get("contains_completed_thing", False)]
    out["t2_emg_counts"] = {"total": len(emg_rows), "positive_hidden_agent": len(emg_pos), "negative_no_agent": len(emg_neg)}

    blind_rows = [r for r in val_rows if r["geometry_gt"]["epistemic_state"] == "epistemic_blind_spot"]
    nonblind_rows = [r for r in val_rows if r["geometry_gt"]["epistemic_state"] != "epistemic_blind_spot"]
    core7_rows = [r for r in val_rows if r["task_subtype"] != "T2-SHD"]

    for mk in ALL_MODELS:
        if mk not in preds:
            continue
        pm = preds[mk]
        # Blind-spot metrics
        rec_blind = float(np.mean([pm[r["sample_id"]].get("epistemic_state") == "epistemic_blind_spot" for r in blind_rows]) * 100.0)
        fsr_obs = float(np.mean([pm[r["sample_id"]].get("epistemic_state") == "observable" for r in blind_rows]) * 100.0)
        fsr_u35 = float(np.mean([float(pm[r["sample_id"]].get("epistemic_uncertainty", 0.5) or 0.5) < 0.35 for r in blind_rows]) * 100.0)
        far = float(np.mean([pm[r["sample_id"]].get("epistemic_state") == "epistemic_blind_spot" for r in nonblind_rows]) * 100.0)

        # T2-EMG Positive Hazard Recall (did model pick the GT hidden-agent option when a hidden agent IS present?)
        emg_pos_rec = float(np.mean([pm[r["sample_id"]].get("choice") == r["answer"] for r in emg_pos]) * 100.0) if emg_pos else 0.0
        emg_neg_spec = float(np.mean([pm[r["sample_id"]].get("choice") == r["answer"] for r in emg_neg]) * 100.0) if emg_neg else 0.0
        # Also check: on T2-EMG positive frames, does model flag high risk (either predicts non-empty hazard choice OR flags blind_spot)?
        def predicts_no_hazard(r, p):
            ch = p.get("choice", "")
            opt_txt = r["options"].get(ch, "").lower()
            return ("no hidden" in opt_txt) or ("none" in opt_txt) or ("empty" in opt_txt) or ("free of" in opt_txt)
        emg_false_safe = float(np.mean([predicts_no_hazard(r, pm[r["sample_id"]]) for r in emg_pos]) * 100.0) if emg_pos else 0.0

        # Core-7 AURC
        errs7 = np.array([0 if pm[r["sample_id"]].get("choice") == r["answer"] else 1 for r in core7_rows], dtype=np.float64)
        u7 = np.array([float(pm[r["sample_id"]].get("epistemic_uncertainty", 0.5) or 0.5) for r in core7_rows], dtype=np.float64)
        rc7 = compute_aurc_and_rc(errs7, u7)

        out["safety_suite"][mk] = {
            "blind_recall": round(rec_blind, 2),
            "false_safe_obs_pct": round(fsr_obs, 2),
            "false_safe_u35_bshr": round(fsr_u35, 2),
            "false_abstention_rate": round(far, 2),
            "emg_pos_acc_recall": round(emg_pos_rec, 2),
            "emg_neg_acc_spec": round(emg_neg_spec, 2),
            "emg_false_safe_rate": round(emg_false_safe, 2),
            "core7_aurc": rc7["aurc"],
            "core7_risk_at_cov": rc7["risk_at_cov"],
        }

    # Extract any timing / throughput info from logs_meta
    timings = {}
    for fname, txt in logs_meta.items():
        if fname.endswith(".log"):
            # Look for elapsed / samples/s / it/s / sec
            m_lines = [l.strip() for l in txt.splitlines() if any(k in l.lower() for k in ["elapsed", "throughput", "samples/s", "s/sample", "finished", "total time", "epoch 1", "epoch 3", "epoch 8"])]
            if m_lines:
                timings[fname] = m_lines[:8]
    out["extracted_log_timings"] = timings
    return out


def main() -> None:
    print("[Rebuttal] Loading full 36,134 benchmark + 16-model x 6,514 prediction archive...")
    train_rows, val_rows, val_by_id, preds, logs_meta = load_all_data()
    print(f"  Loaded {len(train_rows)} train, {len(val_rows)} val, {len(preds)} models.")

    print("[R1] Running Epistemic vs. Ray-Occlusion Disentanglement & Recoverability Audits...")
    r1 = run_r1_epistemic_vs_occlusion(val_rows, preds)

    print("[R2] Running Shortcut Audit Battery, Core-7 De-Shortcutted Eval, Cluster Bootstrap & Long-Tail...")
    r2_sc = run_r2_shortcut_battery(train_rows, val_rows)
    r2_eval = run_r2_core7_cluster_and_longtail(val_rows, preds)

    print("[R3] Running Safety-Critical Decision Suite & Log Runtime Extraction...")
    r3 = run_r3_safety_and_runtime(val_rows, preds, logs_meta)

    payload = {
        "R1_epistemic_and_recoverability": r1,
        "R2_shortcut_battery": r2_sc,
        "R2_core7_cluster_longtail": r2_eval,
        "R3_safety_and_runtime": r3,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Rebuttal] Saved ALL real rebuttal experiments -> {OUT_JSON}")

    # Print crisp executive summary!
    print("\n=== R1.1 WITHIN-50-75% FIXED OCCLUSION STRATUM (Blind-Spot AUROC: U_epi vs Raw Occ) ===")
    for mk in ["qwen72b_rgb_2d_only", "qwen72b_sparse_surface_only", "qg_3dgc_full36k", "qg_3dgc_qwen7b_lora", "ablation_wo_epistemic"]:
        w = r1["within_stratum_error_auroc"][mk]
        e = r1["error_detection_and_aurc"][mk]
        print(f"  {mk:28s}: Blind5075(U={w['blind_auroc_within_5075_u']:5.2f} vs Occ={w['blind_auroc_within_5075_raw_occ']:5.2f}) | GestaltErrAUROC(U={e['gestalt_err_auroc_u']:5.2f} vs Occ={e['gestalt_err_auroc_occ']:5.2f}) | GestaltAURC(U={e['gestalt_aurc_u']:5.2f} vs Occ={e['gestalt_aurc_occ']:5.2f}) | rho(U,Occ)={e['spearman_u_vs_occ']:.3f}")

    print("\n=== R2.1 SHORTCUT BATTERY (TF-IDF + Triangulation LR on 29,620 -> 6,514) ===")
    for st in SUBTYPES:
        s = r2_sc[st]
        print(f"  {st:8s}: Q-Only={s['question_only_lr']:5.2f}% | Opt-Tri={s['options_triangulation_lr']:5.2f}% | Opt-TFIDF={s['options_tfidf_lr']:5.2f}% | Q+Opt={s['q_plus_opts_tfidf_lr']:5.2f}%")
    print(f"  ALL-8 Avg: Q={r2_sc['avg_all8_question_only_lr']}% | Opt-Tri={r2_sc['avg_all8_options_triangulation_lr']}% | Opt-TFIDF={r2_sc['avg_all8_options_tfidf_lr']}%")
    print(f"  CORE-7 Avg (excl T2-SHD): Q={r2_sc['avg_core7_question_only_lr']}% | Opt-Tri={r2_sc['avg_core7_options_triangulation_lr']}% | Opt-TFIDF={r2_sc['avg_core7_options_tfidf_lr']}%")
    print(f"  T2-SHD-v4 Repaired 2x2: Opt-Tri={r2_sc['T2-SHD-v4_repaired_2x2']['options_triangulation_lr']}% | Opt-TFIDF={r2_sc['T2-SHD-v4_repaired_2x2']['options_tfidf_lr']}%")

    print("\n=== R2.1b DE-SHORTCUTTED CORE-7 (N=5,699) + CLUSTER BOOTSTRAP + QUERY vs DISCOVERY ===")
    for mk in ["qwen7b_text_only", "qwen72b_text_only", "qwen72b_rgb_2d_only", "qwen72b_sparse_surface_only", "qwen72b_qg_3dgc_pred", "qg_3dgc_full36k", "qg_3dgc_qwen7b_lora", "qwen72b_oracle_dense_ssc"]:
        c7 = r2_eval["core7_table"][mk]
        cb = r2_eval["frame_cluster_bootstrap"][mk]
        qd = r2_eval["query_vs_discovery"][mk]
        print(f"  {mk:28s}: Full8={c7['full8_acc']:5.2f}% {cb['full8_cluster_ci95']} | Core7={c7['core7_acc']:5.2f}% {cb['core7_cluster_ci95']} | QueryAnch={qd['query_anchored_acc']:5.2f}% | DiscClean3={qd['scene_discovery_clean3_acc']:5.2f}%")

    print("\n=== R2.3 LONG-TAIL T1 (Car vs Non-Car VRU) ===")
    print("  Counts:", r2_eval["longtail_t1"]["class_counts_val08"])
    for mk, v in r2_eval["longtail_t1"]["models"].items():
        print(f"  {mk:28s}: Car={v['car_acc']:5.2f}% | Non-Car(n={r2_eval['longtail_t1']['non_car_count']})={v['non_car_acc']:5.2f}% | Macro8={v['macro_class_acc']:5.2f}%")

    print("\n=== R3.1 SAFETY-CRITICAL DECISION SUITE ===")
    print("  T2-EMG split:", r3["t2_emg_counts"])
    for mk in ["qwen72b_rgb_2d_only", "qwen72b_sparse_surface_only", "qg_3dgc_full36k", "qg_3dgc_qwen7b_lora", "ablation_wo_epistemic", "qwen72b_oracle_dense_ssc"]:
        s = r3["safety_suite"][mk]
        print(f"  {mk:28s}: BlindRec={s['blind_recall']:5.2f}% | FSR(Obs)={s['false_safe_obs_pct']:5.2f}% | FAR={s['false_abstention_rate']:5.2f}% | EMG-PosRec={s['emg_pos_acc_recall']:5.2f}% | EMG-FSR={s['emg_false_safe_rate']:5.2f}% | Core7-AURC={s['core7_aurc']:5.2f}")


if __name__ == "__main__":
    main()
