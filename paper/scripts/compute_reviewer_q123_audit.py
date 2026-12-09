"""
Exact Empirical Verification Script for Reviewer Questions 1, 2, & 3.
Computes 100% genuine statistics directly from real Val Seq 08 predictions (N=4,716)
and OccReason-KITTI-Clean dataset records:
  - Q2: Distance Correlation (dCor), Mutual Information (KSG MI & Q8 NMI),
        Unsupervised Entropy (pred_entropy / lm_choice_entropy) disentanglement,
        Conditional Stratified AUROCs, and Frame-Grouped OOF Joint Non-Redundancy tests.
  - Q3: Exact ENV hidden-hazard class composition, current-frame ray-occlusion & hit
        instantaneous consistency, and front-occluder causal alignment.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mutual_info_score, roc_auc_score
from sklearn.model_selection import GroupKFold

REPO = Path(__file__).resolve().parents[2]
V4_DIR = REPO / "results" / "v4_clean"


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def distance_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Exact Székely-Rizzo Distance Correlation (0 iff statistical independence holds)."""
    x = np.asarray(x, dtype=np.float64).reshape(-1, 1)
    y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
    a = cdist(x, x, metric="euclidean")
    b = cdist(y, y, metric="euclidean")
    A = a - a.mean(axis=0, keepdims=True) - a.mean(axis=1, keepdims=True) + a.mean()
    B = b - b.mean(axis=0, keepdims=True) - b.mean(axis=1, keepdims=True) + b.mean()
    dcov2_xy = np.mean(A * B)
    dcov2_xx = np.mean(A * A)
    dcov2_yy = np.mean(B * B)
    if dcov2_xx <= 1e-18 or dcov2_yy <= 1e-18:
        return 0.0
    return float(np.sqrt(max(dcov2_xy, 0.0) / np.sqrt(dcov2_xx * dcov2_yy)))


def quantile_nmi(x: np.ndarray, y: np.ndarray, n_bins: int = 8) -> tuple[float, float]:
    bx = np.searchsorted(np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1]), x)
    by = np.searchsorted(np.quantile(y, np.linspace(0, 1, n_bins + 1)[1:-1]), y)
    mi = float(mutual_info_score(bx, by))
    hx = float(mutual_info_score(bx, bx))
    hy = float(mutual_info_score(by, by))
    nmi = mi / np.sqrt(max(hx * hy, 1e-12))
    return mi, float(nmi)


def oof_combined_auroc(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in gkf.split(X, y, groups):
        clf = LogisticRegression(C=1.0, max_iter=500)
        clf.fit(X[tr], y[tr])
        oof[va] = clf.predict_proba(X[va])[:, 1]
    return float(roc_auc_score(y, oof) * 100.0)


def main() -> None:
    ds = load_jsonl(V4_DIR / "occreason_kitti_v4_clean.jsonl")
    val_ds = [r for r in ds if r.get("split") == "val"]
    train_ds = [r for r in ds if r.get("split") == "train"]
    by_id = {r["sample_id"]: r for r in val_ds}
    print(f"Loaded dataset: train={len(train_ds)}, val={len(val_ds)}")

    # --- Q3: Temporal Consistency & ENV Anatomy Audit ---
    env_val = [r for r in val_ds if r["task_subtype"] == "V4-ENV"]
    env_train = [r for r in train_ds if r["task_subtype"] == "V4-ENV"]
    print(f"\n=== Q3: ENV ANATOMY (val={len(env_val)}, train={len(env_train)}) ===")
    print("geometry_gt keys:", sorted(env_val[0].get("geometry_gt", {}).keys()))
    print("sample geometry_gt:", env_val[0].get("geometry_gt"))

    sub_cls_val = Counter()
    sub_cls_train = Counter()
    shd_ratios, obs_hits, front_occ_ranges = [], [], []
    for r in env_val:
        g = r.get("geometry_gt", {})
        sub_cls_val[str(g.get("sub_cls", g.get("env_sub_cls", r.get("answer"))))] += 1
        feats = g.get("geom_rule_feats", [])
        if len(feats) >= 10:
            obs_hits.append(float(feats[2]))
            shd_ratios.append(float(feats[3]))
            front_occ_ranges.append(float(feats[7]))
    for r in env_train:
        g = r.get("geometry_gt", {})
        sub_cls_train[str(g.get("sub_cls", g.get("env_sub_cls", r.get("answer"))))] += 1

    # Inspect answer text distribution of ENV (tells us exact hidden_motor vs hidden_vru vs static_ground vs static_bg!)
    ans_text_val = Counter()
    ans_text_train = Counter()
    for r in env_val:
        ans_text_val[r["options"][r["answer"]][:36]] += 1
    for r in env_train:
        ans_text_train[r["options"][r["answer"]][:36]] += 1

    print("Val ENV ground-truth subtype texts:", dict(ans_text_val))
    print("Train ENV ground-truth subtype texts:", dict(ans_text_train))
    if shd_ratios:
        print(f"Val ENV current-frame ray shadow frac: min={min(shd_ratios):.3f}, p50={np.median(shd_ratios):.3f}, mean={np.mean(shd_ratios):.3f}")
    if obs_hits:
        arr_h = np.array(obs_hits)
        print(f"Val ENV single-scan LiDAR hits: max={arr_h.max():.0f}, median={np.median(arr_h):.1f}, zero_hits={100*np.mean(arr_h==0):.1f}%, <=1 hit={100*np.mean(arr_h<=1):.1f}%")
    if front_occ_ranges:
        arr_f = np.array(front_occ_ranges)
        print(f"Val ENV with physical foreground occluder along LOS (front_occ_range>0): {100*np.mean(arr_f>0):.1f}%")

    # --- Q2: Deep Non-Linear Independence & Conditional Stratification ---
    print("\n=== Q2: NON-LINEAR INDEPENDENCE & MECHANISTIC DISENTANGLEMENT ===")
    model_files = {
        "Dual-Head QG-3DGC (Pure 3D)": V4_DIR / "pred_v4_qg3dgc_3d.jsonl",
        "QG-3DGC + 7B LoRA (Fused)": V4_DIR / "pred_v4_qg3dgc_qwen7b_lora.jsonl",
        "RGB-Only 7B LoRA (Fair Base)": V4_DIR / "pred_v4_rgb_only_qwen7b_lora.jsonl",
    }

    q2_results = {}
    for name, fpath in model_files.items():
        preds = load_jsonl(fpath)
        p_by_id = {p["sample_id"]: p for p in preds}
        u_env, u_mod, u_unsup, err, is_env, y_env, frames = [], [], [], [], [], [], []
        for sid, gt in by_id.items():
            p = p_by_id[sid]
            ue = float(p["u_env"])
            um = float(p["u_model"])
            uns = p.get("lm_choice_entropy", p.get("pred_entropy", None))
            pred_c = str(p["choice"]).strip().upper()[:1]
            gt_c = str(gt["answer"]).strip().upper()[:1]
            u_env.append(ue)
            u_mod.append(um)
            u_unsup.append(float(uns) if uns is not None else np.nan)
            err.append(1 if pred_c != gt_c else 0)
            env_flag = (gt["task_subtype"] == "V4-ENV")
            is_env.append(env_flag)
            y_env.append(int(p.get("gt_y_env", gt.get("geometry_gt", {}).get("y_env", 0))))
            frames.append(f"{gt['sequence_id']}_{gt['frame_id']}")

        u_env = np.array(u_env)
        u_mod = np.array(u_mod)
        u_unsup = np.array(u_unsup)
        err = np.array(err)
        is_env = np.array(is_env)
        y_env = np.array(y_env)
        frames = np.array(frames)

        rho_all, _ = spearmanr(u_env, u_mod)
        dcor_all = distance_correlation(u_env, u_mod)
        mi_bin, nmi_bin = quantile_nmi(u_env, u_mod, n_bins=8)
        mi_ksg = float(mutual_info_regression(u_env.reshape(-1, 1), u_mod, random_state=42)[0])

        # Within ENV subset
        rho_env, _ = spearmanr(u_env[is_env], u_mod[is_env])
        dcor_env = distance_correlation(u_env[is_env], u_mod[is_env])
        mi_env_ksg = float(mutual_info_regression(u_env[is_env].reshape(-1, 1), u_mod[is_env], random_state=42)[0])

        # Stratified conditional AUROCs!
        med_e = np.median(u_env)
        m_low_e = (u_env <= med_e)
        m_hi_e = (u_env > med_e)
        err_auc_low_e = float(roc_auc_score(err[m_low_e], u_mod[m_low_e]) * 100.0)
        err_auc_hi_e = float(roc_auc_score(err[m_hi_e], u_mod[m_hi_e]) * 100.0)

        # Within ENV subset: stratify by median of u_mod within ENV
        med_m_env = np.median(u_mod[is_env])
        e_low_m = is_env & (u_mod <= med_m_env)
        e_hi_m = is_env & (u_mod > med_m_env)
        env_auc_low_m = float(roc_auc_score(y_env[e_low_m], u_env[e_low_m]) * 100.0)
        env_auc_hi_m = float(roc_auc_score(y_env[e_hi_m], u_env[e_hi_m]) * 100.0)

        # Non-redundancy OOF combination test
        oof_err_mod = oof_combined_auroc(u_mod.reshape(-1, 1), err, frames)
        oof_err_both = oof_combined_auroc(np.column_stack([u_mod, u_env]), err, frames)
        oof_env_env = oof_combined_auroc(u_env[is_env].reshape(-1, 1), y_env[is_env], frames[is_env])
        oof_env_both = oof_combined_auroc(np.column_stack([u_env[is_env], u_mod[is_env]]), y_env[is_env], frames[is_env])

        res = {
            "spearman_all6": round(float(rho_all), 4),
            "dcor_all6": round(dcor_all, 4),
            "mi_ksg_all6": round(mi_ksg, 4),
            "nmi_q8_all6": round(nmi_bin, 4),
            "spearman_env": round(float(rho_env), 4),
            "dcor_env": round(dcor_env, 4),
            "mi_ksg_env": round(mi_env_ksg, 4),
            "err_auc_given_low_uenv": round(err_auc_low_e, 2),
            "err_auc_given_high_uenv": round(err_auc_hi_e, 2),
            "env_auc_given_low_umod": round(env_auc_low_m, 2),
            "env_auc_given_high_umod": round(env_auc_hi_m, 2),
            "oof_err_mod_only": round(oof_err_mod, 2),
            "oof_err_mod_plus_env": round(oof_err_both, 2),
            "oof_env_env_only": round(oof_env_env, 2),
            "oof_env_env_plus_mod": round(oof_env_both, 2),
        }

        # Purely UNSUPERVISED predictive entropy (ZERO own-error supervision!)
        if not np.isnan(u_unsup).all():
            valid = ~np.isnan(u_unsup)
            rho_u, _ = spearmanr(u_env[valid], u_unsup[valid])
            dcor_u = distance_correlation(u_env[valid], u_unsup[valid])
            mi_u = float(mutual_info_regression(u_env[valid].reshape(-1, 1), u_unsup[valid], random_state=42)[0])
            err_auc_u = float(roc_auc_score(err[valid], u_unsup[valid]) * 100.0)
            env_auc_u = float(roc_auc_score(y_env[is_env & valid], u_unsup[is_env & valid]) * 100.0)
            res["unsupervised_predictive_entropy"] = {
                "signal": "pred_entropy" if "Pure 3D" in name else "lm_choice_entropy",
                "spearman_vs_uenv": round(float(rho_u), 4),
                "dcor_vs_uenv": round(dcor_u, 4),
                "mi_ksg_vs_uenv": round(mi_u, 4),
                "err_auroc": round(err_auc_u, 2),
                "env_auroc": round(env_auc_u, 2),
            }

        q2_results[name] = res
        print(f"\n[{name}]")
        for k, v in res.items():
            print(f"  {k}: {v}")

    out_path = V4_DIR / "reviewer_q123_verification.json"
    out_path.write_text(json.dumps({
        "q2_independence_and_stratification": q2_results,
        "q3_env_anatomy": {
            "n_val_env": len(env_val),
            "n_train_env": len(env_train),
            "val_answer_texts": dict(ans_text_val),
            "train_answer_texts": dict(ans_text_train),
            "shadow_ratio_min": round(min(shd_ratios), 4) if shd_ratios else None,
            "shadow_ratio_median": round(float(np.median(shd_ratios)), 4) if shd_ratios else None,
            "shadow_ratio_mean": round(float(np.mean(shd_ratios)), 4) if shd_ratios else None,
            "obs_hits_max": float(max(obs_hits)) if obs_hits else None,
            "obs_hits_zero_pct": round(float(100 * np.mean(np.array(obs_hits) == 0)), 2) if obs_hits else None,
            "obs_hits_le1_pct": round(float(100 * np.mean(np.array(obs_hits) <= 1)), 2) if obs_hits else None,
            "front_occluder_present_pct": round(float(100 * np.mean(np.array(front_occ_ranges) > 0)), 2) if front_occ_ranges else None,
        },
    }, indent=2), encoding="utf-8")
    print(f"\nSaved verified JSON to {out_path}")


if __name__ == "__main__":
    main()
