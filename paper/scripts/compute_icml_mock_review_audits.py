"""
Comprehensive Local Empirical Verification Script for ALL Mock ICML 2027 Reviewer Points.
Computes 100% genuine statistics directly from real Val Seq 08 records & predictions:
  1. Exact 4-quadrant denominator breakdown (All-6 N=4,716 vs ENV-only n=682 vs BND-SYM n=815)
     and exact SAME-SAMPLE 2x2 double-dissociation strictly on ENV (n=682) with paired
     bootstrap CIs + unsupervised choice-entropy control + ENV-only 4-quadrant Wilson CIs.
  2. Exact Semantic-Option-Value Majority Prior audit across ALL 6 subtasks (exposing CLR-SYM
     83.07% tied-bin prior) + Core-4-NoTie & All-5-NoTie unconfounded accuracies + Core-5 paired CI.
  3. Matched-pair reuse distribution, Equal-Region-Weighted concordance, 1:1 Bipartite Matching
     concordance, Contiguous Road-Segment Block Bootstrap (16 blocks, rebuilding pairs inside
     each resample), and Off-Axis (|phi|>15 deg) vs On-Axis (|phi|<=15 deg) ENV AUROC!
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
V4_DIR = REPO / "results" / "v4_clean"


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def wilson_ci(k: int, n: int, z: float = 1.95996) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)


def matched_pair_stats(scores: np.ndarray, y: np.ndarray, r: np.ndarray, phi: np.ndarray):
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    abs_phi = np.abs(phi)

    # All matched pairs (|dr|<=1.5, |d|phi||<=6.0)
    pair_wins = 0.0
    n_pairs = 0
    deg = np.zeros(len(y), dtype=np.int32)
    pos_wins = np.zeros(len(y), dtype=np.float64)
    pos_deg = np.zeros(len(y), dtype=np.int32)

    # Also build cost matrix for 1:1 bipartite matching
    INF = 1e6
    cost = np.full((len(pos_idx), len(neg_idx)), INF, dtype=np.float64)
    for ii, pi in enumerate(pos_idx):
        for jj, nj in enumerate(neg_idx):
            dr = abs(r[pi] - r[nj])
            dp = abs(abs_phi[pi] - abs_phi[nj])
            if dr <= 1.5 and dp <= 6.0:
                w = 1.0 if scores[pi] > scores[nj] else (0.5 if scores[pi] == scores[nj] else 0.0)
                pair_wins += w
                n_pairs += 1
                deg[pi] += 1
                deg[nj] += 1
                pos_wins[pi] += w
                pos_deg[pi] += 1
                cost[ii, jj] = dr / 1.5 + dp / 6.0

    raw_conc = (pair_wins / n_pairs * 100.0) if n_pairs > 0 else 50.0
    # Equal-region-weighted concordance (average per positive region with >=1 match)
    valid_p = pos_deg > 0
    eq_w_conc = float(np.mean(pos_wins[valid_p] / pos_deg[valid_p]) * 100.0) if valid_p.any() else 50.0

    # 1:1 greedy/optimal bipartite matching (each region used at most once!)
    row_ind, col_ind = linear_sum_assignment(cost)
    b_wins, b_n = 0.0, 0
    for ri, ci in zip(row_ind, col_ind):
        if cost[ri, ci] < INF * 0.5:
            pi, nj = pos_idx[ri], neg_idx[ci]
            b_wins += 1.0 if scores[pi] > scores[nj] else (0.5 if scores[pi] == scores[nj] else 0.0)
            b_n += 1
    bip_conc = (b_wins / b_n * 100.0) if b_n > 0 else 50.0

    return {
        "n_pairs": int(n_pairs),
        "raw_concordance": round(raw_conc, 2),
        "equal_region_weighted_concordance": round(eq_w_conc, 2),
        "bipartite_1to1_n_pairs": int(b_n),
        "bipartite_1to1_concordance": round(bip_conc, 2),
        "deg_stats": {
            "min": int(deg.min()),
            "p25": round(float(np.percentile(deg, 25)), 1),
            "median": round(float(np.median(deg)), 1),
            "mean": round(float(deg.mean()), 2),
            "p75": round(float(np.percentile(deg, 75)), 1),
            "max": int(deg.max()),
            "n_unmatched": int((deg == 0).sum()),
        },
    }


def main() -> None:
    ds = load_jsonl(V4_DIR / "occreason_kitti_v4_clean.jsonl")
    train_ds = [r for r in ds if r["split"] == "train"]
    val_ds = [r for r in ds if r["split"] == "val"]
    by_id = {r["sample_id"]: r for r in val_ds}

    # =========================================================================
    # 1. AUDIT y_env ACROSS ALL 6 SUBTASKS (WHY FIG 4C HAD ~1,156 POSITIVES!)
    # =========================================================================
    print("=== 1. EXACT y_env DISTRIBUTION BY SUBTASK (VAL N=4,716) ===")
    yenv_by_st = {}
    for st in sorted({r["task_subtype"] for r in val_ds}):
        sub = [r for r in val_ds if r["task_subtype"] == st]
        n_pos = sum(1 for r in sub if r["geometry_gt"]["y_env"] == 1)
        yenv_by_st[st] = {"n": len(sub), "y_env_1": n_pos, "y_env_0": len(sub) - n_pos}
        print(f"  {st:12s}: n={len(sub):4d}, y_env=1: {n_pos:4d}, y_env=0: {len(sub)-n_pos:4d}")

    # =========================================================================
    # 2. SEMANTIC-OPTION-VALUE MAJORITY PRIOR AUDIT (ALL 6 SUBTASKS, EXPOSING CLR-SYM 83.07%)
    # =========================================================================
    print("\n=== 2. SEMANTIC-OPTION-VALUE MAJORITY PRIOR AUDIT ===")
    sem_prior = {}
    for st in sorted({r["task_subtype"] for r in val_ds}):
        tr_sub = [r for r in train_ds if r["task_subtype"] == st]
        va_sub = [r for r in val_ds if r["task_subtype"] == st]
        tr_vals = Counter(r["options"][r["answer"]] for r in tr_sub)
        va_vals = Counter(r["options"][r["answer"]] for r in va_sub)
        top_val, top_tr_cnt = tr_vals.most_common(1)[0]
        va_hit = sum(1 for r in va_sub if r["options"][r["answer"]] == top_val)
        va_acc = va_hit / len(va_sub) * 100.0
        sem_prior[st] = {
            "top_train_option_text": top_val[:70],
            "train_top_pct": round(top_tr_cnt / len(tr_sub) * 100.0, 2),
            "val_majority_prior_acc": round(va_acc, 2),
            "val_bin_counts": {k[:38]: v for k, v in va_vals.most_common()},
        }
        print(f"  {st:12s}: train_top={top_tr_cnt/len(tr_sub)*100:5.2f}%, val_sem_prior={va_acc:5.2f}% | top='{top_val[:48]}'")

    # =========================================================================
    # 3. SAME-SAMPLE ENV (n=682) 2x2 DOUBLE-DISSOCIATION + ALL-6 QUADRANT DENOMINATORS
    #    + CORE-4-NOTIE / ALL-5-NOTIE + CORE-5 PAIRED CI + ON/OFF-AXIS + BLOCK BOOTSTRAP
    # =========================================================================
    model_files = {
        "RGB-Only 7B LoRA": V4_DIR / "pred_v4_rgb_only_qwen7b_lora.jsonl",
        "Dual-Head QG-3DGC (Pure 3D)": V4_DIR / "pred_v4_qg3dgc_3d.jsonl",
        "QG-3DGC + 7B LoRA": V4_DIR / "pred_v4_qg3dgc_qwen7b_lora.jsonl",
    }

    # Load all val frames sorted chronologically for contiguous block bootstrap (16 blocks)
    sorted_frames = sorted({r["frame_id"] for r in val_ds})
    frame_to_idx = {f: i for i, f in enumerate(sorted_frames)}
    n_blocks = 16
    block_size = math.ceil(len(sorted_frames) / n_blocks)
    frame_to_block = {f: min(n_blocks - 1, frame_to_idx[f] // block_size) for f in sorted_frames}

    # Prepare ENV arrays
    env_recs = [r for r in val_ds if r["task_subtype"] == "V4-ENV"]
    env_ids = [r["sample_id"] for r in env_recs]
    env_y = np.array([int(r["geometry_gt"]["y_env"]) for r in env_recs])
    env_r = np.array([float(r["geometry_gt"]["range_m"]) for r in env_recs])
    env_phi = np.array([float(r["geometry_gt"]["azimuth_deg"]) for r in env_recs])
    env_blocks = np.array([frame_to_block[r["frame_id"]] for r in env_recs])

    all_ids = [r["sample_id"] for r in val_ds]
    all_st = np.array([r["task_subtype"] for r in val_ds])
    all_frames = np.array([r["frame_id"] for r in val_ds])
    all_y_env = np.array([int(r["geometry_gt"]["y_env"]) for r in val_ds])

    model_audits = {}
    core5_frame_accs = {}

    for mname, fpath in model_files.items():
        preds = {p["sample_id"]: p for p in load_jsonl(fpath)}
        u_env_all = np.array([float(preds[sid]["u_env"]) for sid in all_ids])
        u_mod_all = np.array([float(preds[sid]["u_model"]) for sid in all_ids])
        err_all = np.array([1 if str(preds[sid]["choice"]).strip().upper()[:1] != str(by_id[sid]["answer"]).strip().upper()[:1] else 0 for sid in all_ids])
        unsup_all = np.array([float(preds[sid].get("lm_choice_entropy", preds[sid].get("pred_entropy", np.nan))) for sid in all_ids])

        # Core-4-NoTie (excl CLR-SYM & ENV) and All-5-NoTie (excl CLR-SYM)
        m_c4 = (~np.isin(all_st, ["V4-CLR-SYM", "V4-ENV"]))
        m_a5 = (all_st != "V4-CLR-SYM")
        m_c5 = (all_st != "V4-ENV")
        c4_acc = float((1 - err_all[m_c4]).mean() * 100.0)
        a5_acc = float((1 - err_all[m_a5]).mean() * 100.0)

        # Store per-frame Core-5 accuracy for paired CI between LoRA & RGB-Only
        f_acc = []
        for fr in sorted_frames:
            idx = (all_frames == fr) & m_c5
            f_acc.append(float((1 - err_all[idx]).mean() * 100.0))
        core5_frame_accs[mname] = np.array(f_acc)

        # --- Exact All-6 4-Quadrant Denominator Decomposition ---
        med_e_all = float(np.median(u_env_all))
        med_m_all = float(np.median(u_mod_all))
        quad_all_detail = {}
        for qn, mask in [
            ("L/L", (u_env_all <= med_e_all) & (u_mod_all <= med_m_all)),
            ("H/L", (u_env_all > med_e_all) & (u_mod_all <= med_m_all)),
            ("L/H", (u_env_all <= med_e_all) & (u_mod_all > med_m_all)),
            ("H/H", (u_env_all > med_e_all) & (u_mod_all > med_m_all)),
        ]:
            n_tot = int(mask.sum())
            n_err = int(err_all[mask].sum())
            n_env_q = int((mask & (all_st == "V4-ENV")).sum())
            n_env_pos = int((mask & (all_st == "V4-ENV") & (all_y_env == 1)).sum())
            n_bnd_q = int((mask & (all_st == "V4-BND-SYM")).sum())
            n_y1_all = int((mask & (all_y_env == 1)).sum())
            quad_all_detail[qn] = {
                "n_total": n_tot,
                "n_errors": n_err,
                "acc_pct": round((1 - n_err / max(1, n_tot)) * 100.0, 2),
                "n_y_env_1_all6": n_y1_all,
                "y_env_1_all6_pct": round(n_y1_all / max(1, n_tot) * 100.0, 2),
                "n_env_queries": n_env_q,
                "n_env_pos": n_env_pos,
                "env_pos_rate_among_env": round(n_env_pos / max(1, n_env_q) * 100.0, 2) if n_env_q > 0 else None,
                "n_bnd_queries": n_bnd_q,
            }

        # --- SAME-SAMPLE 2x2 DOUBLE-DISSOCIATION STRICTLY ON ENV (n=682) ---
        u_env_e = np.array([float(preds[sid]["u_env"]) for sid in env_ids])
        u_mod_e = np.array([float(preds[sid]["u_model"]) for sid in env_ids])
        err_e = np.array([1 if str(preds[sid]["choice"]).strip().upper()[:1] != str(by_id[sid]["answer"]).strip().upper()[:1] else 0 for sid in env_ids])
        unsup_e = np.array([float(preds[sid].get("lm_choice_entropy", preds[sid].get("pred_entropy", np.nan))) for sid in env_ids])

        auc_ue_env = float(roc_auc_score(env_y, u_env_e) * 100.0)
        auc_um_env = float(roc_auc_score(env_y, u_mod_e) * 100.0)
        auc_ue_err = float(roc_auc_score(err_e, u_env_e) * 100.0)
        auc_um_err = float(roc_auc_score(err_e, u_mod_e) * 100.0)
        auc_uns_env = float(roc_auc_score(env_y, unsup_e) * 100.0)
        auc_uns_err = float(roc_auc_score(err_e, unsup_e) * 100.0)

        # Paired block-bootstrap 95% CIs on the SAME-SAMPLE ENV (n=682) differences + ENV AUROC + Matched-Pair
        rng = np.random.default_rng(2027)
        d_env_list, d_err_list, blk_auc_list, blk_mp_list = [], [], [], []
        for _ in range(1000):
            drawn_blks = rng.integers(0, n_blocks, size=n_blocks)
            idx_list = []
            for b in drawn_blks:
                idx_list.append(np.where(env_blocks == b)[0])
            idx = np.concatenate(idx_list)
            if len(np.unique(env_y[idx])) < 2 or len(np.unique(err_e[idx])) < 2:
                continue
            a1 = roc_auc_score(env_y[idx], u_env_e[idx]) * 100.0
            a2 = roc_auc_score(env_y[idx], u_mod_e[idx]) * 100.0
            b1 = roc_auc_score(err_e[idx], u_mod_e[idx]) * 100.0
            b2 = roc_auc_score(err_e[idx], u_env_e[idx]) * 100.0
            d_env_list.append(a1 - a2)
            d_err_list.append(b1 - b2)
            blk_auc_list.append(a1)
            # Rebuild matched pairs strictly inside block resample (vectorized!)
            p_i = idx[env_y[idx] == 1]
            n_i = idx[env_y[idx] == 0]
            dr_m = np.abs(env_r[p_i][:, None] - env_r[n_i][None, :])
            dp_m = np.abs(np.abs(env_phi[p_i])[:, None] - np.abs(env_phi[n_i])[None, :])
            valid_m = (dr_m <= 1.5) & (dp_m <= 6.0)
            if valid_m.any():
                sc_p = u_env_e[p_i][:, None]
                sc_n = u_env_e[n_i][None, :]
                wins = ((sc_p > sc_n).astype(np.float64) + 0.5 * (sc_p == sc_n).astype(np.float64)) * valid_m
                blk_mp_list.append(float(wins.sum() / valid_m.sum() * 100.0))

        # ENV-only (n=682) 4-quadrant split with Wilson 95% CIs!
        med_e_env = float(np.median(u_env_e))
        med_m_env = float(np.median(u_mod_e))
        quad_env_only = {}
        for qn, mask in [
            ("L/L", (u_env_e <= med_e_env) & (u_mod_e <= med_m_env)),
            ("H/L", (u_env_e > med_e_env) & (u_mod_e <= med_m_env)),
            ("L/H", (u_env_e <= med_e_env) & (u_mod_e > med_m_env)),
            ("H/H", (u_env_e > med_e_env) & (u_mod_e > med_m_env)),
        ]:
            nq = int(mask.sum())
            kp = int(env_y[mask].sum())
            ke = int(err_e[mask].sum())
            quad_env_only[qn] = {
                "n": nq,
                "n_pos": kp,
                "pos_rate_pct": round(kp / max(1, nq) * 100.0, 2),
                "pos_wilson_ci": list(wilson_ci(kp, nq)),
                "n_err": ke,
                "acc_pct": round((1 - ke / max(1, nq)) * 100.0, 2),
            }

        # On-axis (|phi|<=15 deg) vs Off-axis (|phi|>15 deg) ENV AUROC (for Cartesian paraxial check!)
        on_ax = np.abs(env_phi) <= 15.0
        off_ax = np.abs(env_phi) > 15.0
        auc_on = float(roc_auc_score(env_y[on_ax], u_env_e[on_ax]) * 100.0)
        auc_off = float(roc_auc_score(env_y[off_ax], u_env_e[off_ax]) * 100.0)

        # Matched-pair reuse, equal-region-weighted, and 1:1 bipartite matching
        mp = matched_pair_stats(u_env_e, env_y, env_r, env_phi)

        # Per-quarter road-segment ENV AUROC across Seq 08 (4 contiguous quarters)
        q_aucs = []
        for qid in range(4):
            qm = (env_blocks >= qid * 4) & (env_blocks < (qid + 1) * 4)
            q_aucs.append(round(float(roc_auc_score(env_y[qm], u_env_e[qm]) * 100.0), 2))

        model_audits[mname] = {
            "core4_notie_acc": round(c4_acc, 2),
            "all5_notie_acc": round(a5_acc, 2),
            "quad_all6_denominator_audit": quad_all_detail,
            "same_sample_env682_2x2": {
                "u_env_to_env": round(auc_ue_env, 2),
                "u_mod_to_env": round(auc_um_env, 2),
                "delta_env_uenv_minus_umod": round(auc_ue_env - auc_um_env, 2),
                "delta_env_block_ci95": [round(float(np.percentile(d_env_list, 2.5)), 2), round(float(np.percentile(d_env_list, 97.5)), 2)],
                "u_mod_to_err": round(auc_um_err, 2),
                "u_env_to_err": round(auc_ue_err, 2),
                "delta_err_umod_minus_uenv": round(auc_um_err - auc_ue_err, 2),
                "delta_err_block_ci95": [round(float(np.percentile(d_err_list, 2.5)), 2), round(float(np.percentile(d_err_list, 97.5)), 2)],
                "unsup_entropy_to_env": round(auc_uns_env, 2),
                "unsup_entropy_to_err": round(auc_uns_err, 2),
            },
            "quad_env682_only": quad_env_only,
            "matched_pair_sensitivity": mp,
            "block16_env_auroc_ci95": [round(float(np.percentile(blk_auc_list, 2.5)), 2), round(float(np.percentile(blk_auc_list, 97.5)), 2)],
            "block16_matched_pair_ci95": [round(float(np.percentile(blk_mp_list, 2.5)), 2), round(float(np.percentile(blk_mp_list, 97.5)), 2)],
            "on_axis_le15_auroc": round(auc_on, 2),
            "on_axis_n": int(on_ax.sum()),
            "off_axis_gt15_auroc": round(auc_off, 2),
            "off_axis_n": int(off_ax.sum()),
            "seq08_4quarter_env_auroc": q_aucs,
        }

        print(f"\n=== MODEL: {mname} ===")
        print(f"  Core-4-NoTie={c4_acc:.2f}%, All-5-NoTie={a5_acc:.2f}%")
        print(f"  Same-Sample ENV (n=682) 2x2: {model_audits[mname]['same_sample_env682_2x2']}")
        print(f"  ENV-Only 4-Quad (n=682): {quad_env_only}")
        print(f"  Matched-Pair Sens: raw={mp['raw_concordance']}%, eq_reg={mp['equal_region_weighted_concordance']}%, 1:1_bip={mp['bipartite_1to1_concordance']}% (n={mp['bipartite_1to1_n_pairs']})")
        print(f"  16-Block CIs: ENV AUROC={model_audits[mname]['block16_env_auroc_ci95']}, Match-Pair={model_audits[mname]['block16_matched_pair_ci95']}")
        print(f"  On-Axis (|phi|<=15, n={int(on_ax.sum())})={auc_on:.2f}% | Off-Axis (|phi|>15, n={int(off_ax.sum())})={auc_off:.2f}% | 4-Quarters={q_aucs}")

    # Core-5 paired frame difference CI: QG-3DGC+LoRA vs RGB-Only LoRA
    diff_c5 = core5_frame_accs["QG-3DGC + 7B LoRA"] - core5_frame_accs["RGB-Only 7B LoRA"]
    rng = np.random.default_rng(42)
    boot_c5 = [float(rng.choice(diff_c5, size=len(diff_c5), replace=True).mean()) for _ in range(2000)]
    c5_pair_stats = {
        "mean_frame_diff": round(float(diff_c5.mean()), 2),
        "ci95": [round(float(np.percentile(boot_c5, 2.5)), 2), round(float(np.percentile(boot_c5, 97.5)), 2)],
        "wilcoxon_p": round(float(wilcoxon(diff_c5).pvalue), 4),
    }
    print(f"\n=== Core-5 Paired Frame Diff (QG-3DGC+LoRA minus RGB-Only LoRA): {c5_pair_stats} ===")

    out = V4_DIR / "icml_mock_review_audits.json"
    out.write_text(json.dumps({
        "y_env_by_subtask": yenv_by_st,
        "semantic_option_majority_prior": sem_prior,
        "core5_lora_vs_rgb_paired": c5_pair_stats,
        "models": model_audits,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved full verified JSON to {out}")


if __name__ == "__main__":
    main()
