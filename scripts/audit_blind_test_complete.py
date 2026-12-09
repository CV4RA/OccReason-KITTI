"""
Comprehensive Zero-Leakage Blind-Test Audit & LaTeX Table Generator (Seq 09 + 10).

Evaluates strictly on frozen predictions:
  1. Coord-Only / Ray-Mask / Full-10 Geom-Rule GBDTs (fit strictly on Train 00-07)
  2. ZS Qwen2.5-VL-7B (RGB-2D)
  3. SFT RGB-Only 7B LoRA (trained on 00-07)
  4. Dual-Head QG-3DGC Pure 3D (trained from scratch on 00-07, selected on Val 08)
  5. QG-3DGC + 7B LoRA (trained on 00-07, fixed 1 ep; BOTH preset 0.55/0.45 AND Val-08-frozen 3D RoI-Only + H(p_LM))

Outputs to outputs/blind_test_seq09_10/:
  - results_blind_test.json
  - table_blind_test.tex
  - results_vru_and_natural_prevalence.json
  - table_vru_natprev.tex
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize_scalar
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, spearmanr, wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

TRAIN_SEQS = {"00", "01", "02", "03", "04", "05", "06", "07"}
VAL_SEQS = {"08"}
TEST_SEQS = {"09", "10"}


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.open("r", encoding="utf-8") if l.strip()]


def fast_auroc(y: np.ndarray, s: np.ndarray) -> float:
    n1 = int(np.sum(y == 1))
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0) * 100.0)


def compute_ece(y: np.ndarray, s: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y, float)
    s = np.clip(np.asarray(s, float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        m = (s >= bins[i]) & (s <= bins[i + 1] if i == n_bins - 1 else s < bins[i + 1])
        c = int(m.sum())
        if c > 0:
            ece += (c / n) * abs(float(y[m].mean()) - float(s[m].mean()))
    return float(ece)


def compute_aurc(err: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(score, kind="mergesort")
    e = np.asarray(err, float)[order]
    return float(np.mean(np.cumsum(e) / np.arange(1, len(e) + 1)) * 100.0)


def distance_correlation(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, float).reshape(-1, 1)
    y = np.asarray(y, float).reshape(-1, 1)
    a = cdist(x, x, "euclidean")
    b = cdist(y, y, "euclidean")
    A = a - a.mean(axis=0, keepdims=True) - a.mean(axis=1, keepdims=True) + a.mean()
    B = b - b.mean(axis=0, keepdims=True) - b.mean(axis=1, keepdims=True) + b.mean()
    dcov2_xy = float(np.mean(A * B))
    dcov2_xx = float(np.mean(A * A))
    dcov2_yy = float(np.mean(B * B))
    if dcov2_xx <= 1e-12 or dcov2_yy <= 1e-12:
        return 0.0
    return float(math.sqrt(max(0.0, dcov2_xy) / math.sqrt(dcov2_xx * dcov2_yy)))


def quantile_nmi(x: np.ndarray, y: np.ndarray, q: int = 8) -> float:
    bx = np.minimum(q - 1, np.floor(rankdata(x) / (len(x) + 1e-9) * q).astype(int))
    by = np.minimum(q - 1, np.floor(rankdata(y) / (len(y) + 1e-9) * q).astype(int))
    joint = np.zeros((q, q), dtype=np.float64)
    for i, j in zip(bx, by):
        joint[i, j] += 1.0
    joint /= joint.sum()
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    mi = float(np.sum(joint[nz] * np.log(joint[nz] / (px @ py)[nz])))
    hx = float(-np.sum(px[px > 0] * np.log(px[px > 0])))
    hy = float(-np.sum(py[py > 0] * np.log(py[py > 0])))
    return float(mi / max(1e-12, math.sqrt(hx * hy)))


def matched_pair_concordance(y: np.ndarray, s: np.ndarray, r: np.ndarray, phi: np.ndarray) -> Tuple[float, int]:
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    wins, total = 0.0, 0
    for i in pos:
        m = (np.abs(r[neg] - r[i]) <= 1.5) & (np.abs(np.abs(phi[neg]) - abs(phi[i])) <= 6.0)
        if m.any():
            sn = s[neg[m]]
            wins += float(np.sum(s[i] > sn) + 0.5 * np.sum(s[i] == sn))
            total += int(m.sum())
    return (round(wins / total * 100.0, 2) if total > 0 else float("nan")), total


def bipartite_match_concordance(y: np.ndarray, s: np.ndarray, r: np.ndarray, phi: np.ndarray) -> Tuple[float, int]:
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), 0
    BIG = 1e6
    cost = np.full((len(pos), len(neg)), BIG)
    for ii, i in enumerate(pos):
        dr = np.abs(r[neg] - r[i])
        dphi = np.abs(np.abs(phi[neg]) - abs(phi[i]))
        ok = (dr <= 1.5) & (dphi <= 6.0)
        cost[ii, ok] = dr[ok] / 1.5 + dphi[ok] / 6.0
    ri, ci = linear_sum_assignment(cost)
    valid = cost[ri, ci] < BIG / 2
    ri, ci = ri[valid], ci[valid]
    if len(ri) == 0:
        return float("nan"), 0
    wins = sum(1.0 if s[pos[ii]] > s[neg[jj]] else (0.5 if s[pos[ii]] == s[neg[jj]] else 0.0) for ii, jj in zip(ri, ci))
    return round(float(wins / len(ri) * 100.0), 2), int(len(ri))


def logit_clip(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def fit_val08_temp_and_prior(y_val: np.ndarray, p_val: np.ndarray, logits_val: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Fit 1-param temperature scaling AND Bayesian prior-shift log-odds offset STRICTLY on Val 08."""
    z = np.asarray(logits_val, float) if logits_val is not None else logit_clip(p_val)
    y = np.asarray(y_val, float)

    def nll_temp(T: float) -> float:
        q = sigmoid(z / T)
        q = np.clip(q, 1e-6, 1.0 - 1e-6)
        return float(-np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))

    res_t = minimize_scalar(nll_temp, bounds=(0.2, 8.0), method="bounded")
    T_star = float(res_t.x)

    # Prior shift from balanced training base rate (0.5) to Val 08 natural base rate pi_val
    pi_val = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
    delta_prior = float(math.log(pi_val / (1.0 - pi_val)))

    # Joint NLL-optimal bias + temperature on Val 08 (still zero test peeking!)
    def nll_temp_after_prior(T: float) -> float:
        q = sigmoid(z / T + delta_prior)
        q = np.clip(q, 1e-6, 1.0 - 1e-6)
        return float(-np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))

    res_tp = minimize_scalar(nll_temp_after_prior, bounds=(0.2, 8.0), method="bounded")
    return {
        "T_star_val08": round(T_star, 4),
        "val08_nat_pos_rate": round(pi_val, 4),
        "delta_prior_val08": round(delta_prior, 4),
        "T_with_prior_val08": round(float(res_tp.x), 4),
    }


def recall_at_fpr(y: np.ndarray, s: np.ndarray, target_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    idx = np.where(fpr <= target_fpr)[0]
    if len(idx) == 0:
        return 0.0
    return round(float(tpr[idx[-1]] * 100.0), 2)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Audit the Seq 09+10 frozen predictions.")
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/blind_test_seq09_10"))
    out_dir = parser.parse_args().data_dir
    all_items = load_jsonl(out_dir / "occreason_clean_blind.jsonl")
    train_items = [x for x in all_items if x["split"] == "train"]
    val_items = [x for x in all_items if x["split"] == "val"]
    test_items = [x for x in all_items if x["split"] == "test"]
    meta_test = {x["sample_id"]: x for x in test_items}
    meta_val = {x["sample_id"]: x for x in val_items}

    assert {x["sequence_id"] for x in train_items} <= TRAIN_SEQS
    assert {x["sequence_id"] for x in val_items} <= VAL_SEQS
    assert {x["sequence_id"] for x in test_items} <= TEST_SEQS

    # 1. Fit deterministic geometric-rule GBDTs STRICTLY on Train (00-07)
    tr_env = [x for x in train_items if x["task_subtype"] == "V4-ENV"]
    te_env_items = [x for x in test_items if x["task_subtype"] == "V4-ENV"]
    y_tr_e = np.array([int(x["geometry_gt"]["y_env"]) for x in tr_env])
    y_te_e = np.array([int(x["geometry_gt"]["y_env"]) for x in te_env_items])
    r_te_e = np.array([float(x["geometry_gt"]["range_m"]) for x in te_env_items])
    phi_te_e = np.array([float(x["geometry_gt"]["azimuth_deg"]) for x in te_env_items])
    seq_te_e = np.array([x["sequence_id"] for x in te_env_items])

    def _fit_eval_rule(feat_fn, nat_val_items=None, nat_test_items=None):
        Xtr = np.array([feat_fn(x) for x in tr_env], float)
        Xte = np.array([feat_fn(x) for x in te_env_items], float)
        clf = HistGradientBoostingClassifier(max_depth=4, max_iter=150, random_state=42).fit(Xtr, y_tr_e)
        pte = clf.predict_proba(Xte)[:, 1]
        res = {
            "env_auroc": round(fast_auroc(y_te_e, pte), 2),
            "env_match_pair": matched_pair_concordance(y_te_e, pte, r_te_e, phi_te_e)[0],
            "env_bipartite": bipartite_match_concordance(y_te_e, pte, r_te_e, phi_te_e)[0],
            "env_ece": round(compute_ece(y_te_e, pte), 4),
            "env_brier": round(float(brier_score_loss(y_te_e, pte)), 4),
            "seq09_env_auroc": round(fast_auroc(y_te_e[seq_te_e == "09"], pte[seq_te_e == "09"]), 2),
            "seq10_env_auroc": round(fast_auroc(y_te_e[seq_te_e == "10"], pte[seq_te_e == "10"]), 2),
            "_scores_env": pte,
        }
        if nat_val_items is not None and nat_test_items is not None:
            res["_nat_val_p"] = clf.predict_proba(np.array([feat_fn(x) for x in nat_val_items], float))[:, 1]
            res["_nat_test_p"] = clf.predict_proba(np.array([feat_fn(x) for x in nat_test_items], float))[:, 1]
        return res

    nat_val_items = load_jsonl(out_dir / "env_natural_prevalence_val08.jsonl")
    nat_test_items = load_jsonl(out_dir / "env_natural_prevalence_test09_10.jsonl")

    rule_coord = _fit_eval_rule(lambda x: [x["geometry_gt"]["range_m"], x["geometry_gt"]["azimuth_deg"], abs(x["geometry_gt"]["azimuth_deg"])])
    rule_ray = _fit_eval_rule(lambda x: x["geometry_gt"]["geom_rule_feats"][2:4])
    rule_f10 = _fit_eval_rule(lambda x: x["geometry_gt"]["geom_rule_feats"], nat_val_items, nat_test_items)

    # Full-10 4-way accuracy on Blind Test ENV
    cls_map = {"hidden_motor": 0, "hidden_vru": 1, "static_ground": 2, "static_bg": 3}
    clf_f10_4 = HistGradientBoostingClassifier(max_depth=4, max_iter=150, random_state=42).fit(
        np.array([x["geometry_gt"]["geom_rule_feats"] for x in tr_env], float),
        np.array([cls_map[x["geometry_gt"]["sub_cls"]] for x in tr_env]),
    )
    rule_f10["env_acc"] = round(float((clf_f10_4.predict(np.array([x["geometry_gt"]["geom_rule_feats"] for x in te_env_items], float)) == np.array([cls_map[x["geometry_gt"]["sub_cls"]] for x in te_env_items])).mean() * 100.0), 2)

    # 2. Load neural model predictions on Val 08 & Blind Test (09+10)
    pred_files = {
        "ZS_Qwen7B_RGB": ("pred_val08_zs_rgb_2d.jsonl", "pred_test09_10_zs_rgb_2d.jsonl"),
        "SFT_RGB_Only_7B_LoRA": ("pred_val08_rgb_only_lora.jsonl", "pred_test09_10_rgb_only_lora.jsonl"),
        "DualHead_QG3DGC_Pure3D": ("pred_val08_stage1_3d.jsonl", "pred_test09_10_stage1_3d.jsonl"),
        "QG3DGC_7B_LoRA_Preset5545": ("pred_val08_qg3dgc_lora.jsonl", "pred_test09_10_qg3dgc_lora.jsonl"),
        "QG3DGC_7B_LoRA_RecRoI_HLM": ("pred_val08_qg3dgc_lora.jsonl", "pred_test09_10_qg3dgc_lora.jsonl"),
    }

    # Build 560-frame cluster bootstrap indices ONCE for paired CIs across all models
    test_frames = [(x["sequence_id"], x["frame_id"]) for x in test_items]
    uniq_frames = sorted(set(test_frames))
    fr_to_idx: Dict[Any, List[int]] = {f: [] for f in uniq_frames}
    for idx, f in enumerate(test_frames):
        fr_to_idx[f].append(idx)

    rng = np.random.default_rng(42)
    B = 2000
    boot_fr = rng.integers(0, len(uniq_frames), size=(B, len(uniq_frames)))
    boot_indices = [np.concatenate([fr_to_idx[uniq_frames[fi]] for fi in boot_fr[b]]) for b in range(B)]

    env_mask_all = np.array([x["task_subtype"] == "V4-ENV" for x in test_items])
    env_pos_in_all = np.where(env_mask_all)[0]

    def get_scores(mname: str, rows: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
        if mname == "QG3DGC_7B_LoRA_RecRoI_HLM":
            ue = np.array([float(p["u_env_3d_only"]) for p in rows], float)
            um = np.array([float(p["lm_choice_entropy"]) for p in rows], float)
        else:
            ue = np.array([float(p["u_env"]) for p in rows], float)
            um = np.array([float(p["u_model"]) for p in rows], float)
        return ue, um

    def eval_neural_model(mname: str) -> Dict[str, Any]:
        vf, tf = pred_files[mname]
        val_rows = load_jsonl(out_dir / vf)
        te_rows = load_jsonl(out_dir / tf)
        assert [p["sample_id"] for p in te_rows] == [x["sample_id"] for x in test_items], f"ID mismatch for {mname}"

        # FREEZE 4-quadrant (U_env, U_model) medians STRICTLY on Val 08 ENV!
        val_env_rows = [p for p in val_rows if p["task_subtype"] == "V4-ENV"]
        v_ue, v_um = get_scores(mname, val_env_rows)
        med_ue_val08 = float(np.median(v_ue))
        med_um_val08 = float(np.median(v_um))

        ue_all, um_all = get_scores(mname, te_rows)
        correct_all = np.array([1.0 if p["choice"] == p["gt_answer"] else 0.0 for p in te_rows], float)
        err_all = 1.0 - correct_all
        sts = np.array([p["task_subtype"] for p in te_rows])
        seqs = np.array([p["sequence_id"] for p in te_rows])

        sub_acc = {}
        for st in ["V4-VIS-VOL", "V4-VIS-ORI", "V4-CLR-SYM", "V4-BND-SYM", "V4-COR", "V4-ENV"]:
            m = sts == st
            sub_acc[st] = round(float(correct_all[m].mean() * 100.0), 2)

        core5_m = sts != "V4-ENV"
        core4_m = (sts != "V4-ENV") & (sts != "V4-CLR-SYM")
        all6_acc = round(float(correct_all.mean() * 100.0), 2)
        core5_acc = round(float(correct_all[core5_m].mean() * 100.0), 2)
        core4_acc = round(float(correct_all[core4_m].mean() * 100.0), 2)

        # Continuous MAE for BND-SYM & VIS-VOL
        def _mae(st_name: str) -> Optional[float]:
            errs_m = []
            for p, x in zip(te_rows, test_items):
                if x["task_subtype"] != st_name:
                    continue
                try:
                    pred_v = float(p.get("numeric_estimate"))
                    gt_v = float(x["numeric_gt"]["value"])
                    if math.isfinite(pred_v):
                        errs_m.append(abs(pred_v - gt_v))
                except (TypeError, ValueError):
                    pass
            return round(float(np.mean(errs_m)), 2) if errs_m else None

        # ENV metrics
        ue_env = ue_all[env_mask_all]
        um_env = um_all[env_mask_all]
        y_env = np.array([int(p["gt_y_env"]) for p in te_rows])[env_mask_all]
        acc_env = correct_all[env_mask_all]
        env_auroc = round(fast_auroc(y_env, ue_env), 2)
        env_mp, n_mp = matched_pair_concordance(y_env, ue_env, r_te_e, phi_te_e)
        env_bp, n_bp = bipartite_match_concordance(y_env, ue_env, r_te_e, phi_te_e)
        env_ece = round(compute_ece(y_env, ue_env), 4)
        env_brier = round(float(brier_score_loss(y_env, np.clip(ue_env, 0.0, 1.0))), 4)

        # Dual-uncertainty dissociation
        u_env_to_err = round(fast_auroc(err_all, ue_all), 2)
        u_mod_to_env = round(fast_auroc(y_env, um_env), 2)
        u_mod_to_err = round(fast_auroc(err_all, um_all), 2)
        aurc_rnd = round(float(err_all.mean() * 100.0), 2)
        aurc_env = round(compute_aurc(err_all, ue_all), 2)
        aurc_mod = round(compute_aurc(err_all, um_all), 2)
        rho = round(float(spearmanr(ue_all, um_all).statistic), 4)
        dcor = round(distance_correlation(ue_all, um_all), 4)
        nmi = round(quantile_nmi(ue_all, um_all, q=8), 4)

        # Val-08-FROZEN 4-quadrant split on Blind Test ENV
        quads = {}
        for qn, m_q in [
            ("L/L", (ue_env <= med_ue_val08) & (um_env <= med_um_val08)),
            ("H/L", (ue_env > med_ue_val08) & (um_env <= med_um_val08)),
            ("L/H", (ue_env <= med_ue_val08) & (um_env > med_um_val08)),
            ("H/H", (ue_env > med_ue_val08) & (um_env > med_um_val08)),
        ]:
            n_q = int(m_q.sum())
            quads[qn] = {
                "n": n_q,
                "acc_pct": round(float(acc_env[m_q].mean() * 100.0), 1) if n_q > 0 else None,
                "occ_pct": round(float(y_env[m_q].mean() * 100.0), 1) if n_q > 0 else None,
            }

        # 560-frame Cluster Bootstrap 95% CIs
        b_all6, b_env_auc, b_d_f10, b_mod_auc = [], [], [], []
        f10_all_env = rule_f10["_scores_env"]
        # Map global index -> env sub-index
        glob_to_env = {g: j for j, g in enumerate(env_pos_in_all)}
        for idx in boot_indices:
            b_all6.append(float(correct_all[idx].mean() * 100.0))
            eb = err_all[idx]
            if 0 < eb.sum() < len(eb):
                b_mod_auc.append(fast_auroc(eb, um_all[idx]))
            e_sub = np.array([glob_to_env[g] for g in idx if g in glob_to_env], int)
            if len(e_sub) > 0:
                yb = y_env[e_sub]
                if 0 < yb.sum() < len(yb):
                    a_m = fast_auroc(yb, ue_env[e_sub])
                    a_f = fast_auroc(yb, f10_all_env[e_sub])
                    b_env_auc.append(a_m)
                    b_d_f10.append(a_m - a_f)

        d_f10_arr = np.array(b_d_f10)
        p_vs_f10 = float(min(1.0, 2.0 * min((d_f10_arr <= 0).mean(), (d_f10_arr >= 0).mean())))

        # Per-sequence breakdown (Seq 09 vs Seq 10)
        per_seq = {}
        for sq in ["09", "10"]:
            ms = seqs == sq
            mse = seq_te_e == sq
            per_seq[f"seq_{sq}"] = {
                "n_all": int(ms.sum()),
                "n_env": int(mse.sum()),
                "all6_acc": round(float(correct_all[ms].mean() * 100.0), 2),
                "core5_acc": round(float(correct_all[ms & core5_m].mean() * 100.0), 2),
                "bnd_sym_acc": round(float(correct_all[ms & (sts == "V4-BND-SYM")].mean() * 100.0), 2),
                "env_acc": round(float(acc_env[mse].mean() * 100.0), 2),
                "env_auroc": round(fast_auroc(y_env[mse], ue_env[mse]), 2),
                "env_ece": round(compute_ece(y_env[mse], ue_env[mse]), 4),
                "u_model_err_auroc": round(fast_auroc(err_all[ms], um_all[ms]), 2),
                "aurc_u_model": round(compute_aurc(err_all[ms], um_all[ms]), 2),
            }

        # Frame-level mean accuracy vector for paired Wilcoxon
        fr_acc = np.array([float(correct_all[fr_to_idx[f]].mean()) for f in uniq_frames])

        return {
            "all6_acc": all6_acc,
            "all6_ci95": [round(float(x), 2) for x in np.percentile(b_all6, [2.5, 97.5])],
            "core5_acc": core5_acc,
            "core4_notie_acc": core4_acc,
            "subtask_acc": sub_acc,
            "horizon_mae_m": _mae("V4-BND-SYM"),
            "volume_mae_m3": _mae("V4-VIS-VOL"),
            "env_auroc": env_auroc,
            "env_auroc_ci95": [round(float(x), 2) for x in np.percentile(b_env_auc, [2.5, 97.5])],
            "delta_env_vs_full10": round(env_auroc - rule_f10["env_auroc"], 2),
            "delta_env_vs_full10_ci95": [round(float(x), 2) for x in np.percentile(d_f10_arr, [2.5, 97.5])],
            "p_env_vs_full10": round(p_vs_f10, 5),
            "env_match_pair": env_mp,
            "env_n_match_pairs": n_mp,
            "env_bipartite": env_bp,
            "env_n_bipartite": n_bp,
            "env_ece": env_ece,
            "env_brier": env_brier,
            "u_env_to_err": u_env_to_err,
            "u_mod_to_env": u_mod_to_env,
            "u_model_err_auroc": u_mod_to_err,
            "u_model_err_ci95": [round(float(x), 2) for x in np.percentile(b_mod_auc, [2.5, 97.5])],
            "aurc_rnd": aurc_rnd,
            "aurc_u_env": aurc_env,
            "aurc_u_model": aurc_mod,
            "spearman_rho": rho,
            "dcor": dcor,
            "nmi_q8": nmi,
            "val08_frozen_medians": {"u_env": round(med_ue_val08, 4), "u_model": round(med_um_val08, 4)},
            "val08_frozen_4quad_env": quads,
            "per_sequence": per_seq,
            "_fr_acc": fr_acc,
            "_ue_env": ue_env,
        }

    model_results: Dict[str, Any] = {}
    for mname in pred_files:
        model_results[mname] = eval_neural_model(mname)

    # Frame-level paired Wilcoxon tests on All-6 across 560 unseen test frames
    wilcoxon_tests = {}
    pairs = [
        ("QG3DGC_7B_LoRA_RecRoI_HLM", "ZS_Qwen7B_RGB"),
        ("QG3DGC_7B_LoRA_RecRoI_HLM", "DualHead_QG3DGC_Pure3D"),
        ("QG3DGC_7B_LoRA_RecRoI_HLM", "SFT_RGB_Only_7B_LoRA"),
        ("DualHead_QG3DGC_Pure3D", "ZS_Qwen7B_RGB"),
    ]
    for a, b in pairs:
        diff = model_results[a]["_fr_acc"] - model_results[b]["_fr_acc"]
        nz = diff[np.abs(diff) > 1e-12]
        pval = float(wilcoxon(nz).pvalue) if len(nz) > 5 else 1.0
        wilcoxon_tests[f"{a}_vs_{b}"] = {
            "mean_frame_diff_pct": round(float(diff.mean() * 100.0), 2),
            "wilcoxon_p": pval,
        }

    # =========================================================================
    # BONUS P2-#6: Vehicle vs. VRU Breakdown on Blind Test (09+10) ENV
    # =========================================================================
    sub_cls_env = np.array([x["geometry_gt"]["sub_cls"] for x in te_env_items])
    motor_mask = (sub_cls_env == "hidden_motor") | (y_te_e == 0)
    vru_mask = (sub_cls_env == "hidden_vru") | (y_te_e == 0)
    n_motor = int((sub_cls_env == "hidden_motor").sum())
    n_vru = int((sub_cls_env == "hidden_vru").sum())
    n_neg = int((y_te_e == 0).sum())

    vru_breakdown = {"counts": {"hidden_motor": n_motor, "hidden_vru": n_vru, "static_neg": n_neg}, "models": {}}
    all_env_scores = {
        "Full10_GeomRule_GBDT": rule_f10["_scores_env"],
        "ZS_Qwen7B_RGB": model_results["ZS_Qwen7B_RGB"]["_ue_env"],
        "SFT_RGB_Only_7B_LoRA": model_results["SFT_RGB_Only_7B_LoRA"]["_ue_env"],
        "DualHead_QG3DGC_Pure3D": model_results["DualHead_QG3DGC_Pure3D"]["_ue_env"],
        "QG3DGC_7B_LoRA_Preset5545": model_results["QG3DGC_7B_LoRA_Preset5545"]["_ue_env"],
        "QG3DGC_7B_LoRA_RecRoI": model_results["QG3DGC_7B_LoRA_RecRoI_HLM"]["_ue_env"],
    }
    for mname, sc in all_env_scores.items():
        ym, sm = (sub_cls_env[motor_mask] == "hidden_motor").astype(int), sc[motor_mask]
        yv, sv = (sub_cls_env[vru_mask] == "hidden_vru").astype(int), sc[vru_mask]
        vru_breakdown["models"][mname] = {
            "motor_auroc": round(fast_auroc(ym, sm), 2),
            "motor_rec_at_10fpr": recall_at_fpr(ym, sm, 0.10),
            "motor_rec_at_20fpr": recall_at_fpr(ym, sm, 0.20),
            "motor_ece": round(compute_ece(ym, sm), 4),
            "vru_auroc": round(fast_auroc(yv, sv), 2),
            "vru_rec_at_10fpr": recall_at_fpr(yv, sv, 0.10),
            "vru_rec_at_20fpr": recall_at_fpr(yv, sv, 0.20),
            "vru_ece": round(compute_ece(yv, sv), 4),
        }

    # =========================================================================
    # BONUS P2-#7: Natural-Prevalence ENV Evaluation (Val-08-Calibrated vs Raw)
    # =========================================================================
    y_nat_val = np.array([int(x["geometry_gt"]["y_env"]) for x in nat_val_items], int)
    y_nat_test = np.array([int(x["geometry_gt"]["y_env"]) for x in nat_test_items], int)

    def _eval_natprev(p_val: np.ndarray, p_test: np.ndarray, z_val: Optional[np.ndarray] = None, z_test: Optional[np.ndarray] = None) -> Dict[str, Any]:
        cal = fit_val08_temp_and_prior(y_nat_val, p_val, z_val)
        zt = np.asarray(z_test, float) if z_test is not None else logit_clip(p_test)
        p_temp = sigmoid(zt / cal["T_star_val08"])
        p_prior = sigmoid(zt + cal["delta_prior_val08"])
        p_temp_prior = sigmoid(zt / cal["T_with_prior_val08"] + cal["delta_prior_val08"])
        return {
            "auroc": round(fast_auroc(y_nat_test, p_test), 2),
            "pr_auc": round(float(average_precision_score(y_nat_test, p_test) * 100.0), 2),
            "raw_ece": round(compute_ece(y_nat_test, p_test), 4),
            "raw_brier": round(float(brier_score_loss(y_nat_test, np.clip(p_test, 0.0, 1.0))), 4),
            "val08_temp_ece": round(compute_ece(y_nat_test, p_temp), 4),
            "val08_temp_brier": round(float(brier_score_loss(y_nat_test, p_temp)), 4),
            "val08_prior_ece": round(compute_ece(y_nat_test, p_prior), 4),
            "val08_prior_brier": round(float(brier_score_loss(y_nat_test, p_prior)), 4),
            "val08_temp_prior_ece": round(compute_ece(y_nat_test, p_temp_prior), 4),
            "val08_temp_prior_brier": round(float(brier_score_loss(y_nat_test, p_temp_prior)), 4),
            "val08_calibration_params": cal,
        }

    natprev_res: Dict[str, Any] = {
        "val08_n": len(y_nat_val),
        "val08_pos_rate_pct": round(float(y_nat_val.mean() * 100.0), 2),
        "test09_10_n": len(y_nat_test),
        "test09_10_pos": int(y_nat_test.sum()),
        "test09_10_pos_rate_pct": round(float(y_nat_test.mean() * 100.0), 2),
        "models": {},
    }
    natprev_res["models"]["Full10_GeomRule_GBDT"] = _eval_natprev(rule_f10["_nat_val_p"], rule_f10["_nat_test_p"])

    for mlabel, f_val, f_te in [
        ("SFT_RGB_Only_7B_LoRA", "pred_natprev_val08_rgb_only_lora.jsonl", "pred_natprev_test09_10_rgb_only_lora.jsonl"),
        ("DualHead_QG3DGC_Pure3D", "pred_natprev_val08_stage1_3d.jsonl", "pred_natprev_test09_10_stage1_3d.jsonl"),
        ("QG3DGC_7B_LoRA_RecRoI", "pred_natprev_val08_qg3dgc_lora_roi3d.jsonl", "pred_natprev_test09_10_qg3dgc_lora_roi3d.jsonl"),
    ]:
        pv_p, pt_p = out_dir / f_val, out_dir / f_te
        if pv_p.exists() and pt_p.exists():
            rv, rt = load_jsonl(pv_p), load_jsonl(pt_p)
            pv = np.array([float(x["u_env"]) for x in rv], float)
            pt = np.array([float(x["u_env"]) for x in rt], float)
            zv = np.array([float(x["u_env_logit"]) for x in rv], float) if "u_env_logit" in rv[0] and rv[0]["u_env_logit"] is not None else None
            zt = np.array([float(x["u_env_logit"]) for x in rt], float) if "u_env_logit" in rt[0] and rt[0]["u_env_logit"] is not None else None
            natprev_res["models"][mlabel] = _eval_natprev(pv, pt, zv, zt)

    # Strip private arrays before JSON dump
    def clean_dict(d):
        if isinstance(d, dict):
            return {k: clean_dict(v) for k, v in d.items() if not k.startswith("_")}
        return d

    full_blind = {
        "protocol": "Strict Zero-Leakage Independent Blind Test (Train 00-07 / Val 08 / Blind Test 09+10, Single-Pass)",
        "test_n_total": len(test_items),
        "test_n_keyframes": len(uniq_frames),
        "test_n_env": int(env_mask_all.sum()),
        "geometric_rules": {
            "Coord_Only_GBDT": clean_dict(rule_coord),
            "Ray_Mask_Only_GBDT": clean_dict(rule_ray),
            "Full10_GeomRule_GBDT": clean_dict(rule_f10),
        },
        "models": clean_dict(model_results),
        "paired_wilcoxon_all6": wilcoxon_tests,
    }
    (out_dir / "results_blind_test.json").write_text(json.dumps(full_blind, indent=2), encoding="utf-8")

    bonus_out = {"vru_vs_motor_breakdown": vru_breakdown, "natural_prevalence_env": natprev_res}
    (out_dir / "results_vru_and_natural_prevalence.json").write_text(json.dumps(bonus_out, indent=2), encoding="utf-8")

    # Generate publication-ready LaTeX tables
    def _row_tex(label: str, m: Dict[str, Any]) -> str:
        s = m["subtask_acc"]
        return (
            f"{label} & {m['all6_acc']:.2f} & {m['core5_acc']:.2f} & {m['core4_notie_acc']:.2f} & "
            f"{s['V4-BND-SYM']:.2f} ({m['horizon_mae_m'] if m['horizon_mae_m'] is not None else '--'}) & "
            f"{s['V4-ENV']:.2f} & {m['env_auroc']:.2f} & {m['env_bipartite']:.2f} & {m['env_ece']:.3f} & "
            f"{m['u_model_err_auroc']:.2f} & {m['aurc_u_model']:.2f} & {m['spearman_rho']:+.3f} / {m['dcor']:.3f} \\\\"
        )

    tex_main = "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Strictly Zero-Leakage Independent Blind Test on Unseen SemanticKITTI Seq~09+10} ($N=" + f"{len(test_items):,}" + r"$ queries, 560 keyframes; Train Seq~00--07, Val Seq~08, Stage~1 trained from scratch, single-pass frozen eval).}",
        r"\label{tab:blind_test_09_10}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccccccc}",
        r"\toprule",
        r"\textbf{Model / Protocol (Trained 00--07, Eval 09+10)} & \textbf{All-6} & \textbf{Core-5} & \textbf{Core-4} & \textbf{BND-SYM} & \textbf{ENV} & \textbf{ENV} & \textbf{1:1 Bip.} & \textbf{ENV} & \textbf{$U_{\text{mod}}$} & \textbf{AURC} & \textbf{Spearman $\rho$} \\",
        r" & \textbf{(\%)} & \textbf{(\%)} & \textbf{NoTie} & \textbf{Acc (MAE)} & \textbf{Acc} & \textbf{AUROC} & \textbf{Match} & \textbf{ECE $\downarrow$} & \textbf{ErrAUC} & \textbf{(\%) $\downarrow$} & \textbf{/ \texttt{dCor}} \\",
        r"\midrule",
        f"Coord-Only GBDT & -- & -- & -- & -- & -- & {rule_coord['env_auroc']:.2f} & {rule_coord['env_bipartite']:.2f} & {rule_coord['env_ece']:.3f} & -- & -- & -- \\\\",
        f"Ray-Mask-Only GBDT & -- & -- & -- & -- & -- & {rule_ray['env_auroc']:.2f} & {rule_ray['env_bipartite']:.2f} & {rule_ray['env_ece']:.3f} & -- & -- & -- \\\\",
        f"Full-10 Geom-Rule GBDT & -- & -- & -- & -- & {rule_f10['env_acc']:.2f} & {rule_f10['env_auroc']:.2f} & {rule_f10['env_bipartite']:.2f} & {rule_f10['env_ece']:.3f} & -- & -- & -- \\\\",
        r"\midrule",
        _row_tex(r"ZS \texttt{Qwen2.5-VL-7B} (RGB-2D)", model_results["ZS_Qwen7B_RGB"]),
        _row_tex(r"SFT \texttt{RGB-Only 7B LoRA}", model_results["SFT_RGB_Only_7B_LoRA"]),
        _row_tex(r"\textbf{Dual-Head \textsc{QG-3DGC} (Pure 3D, Scratch)}", model_results["DualHead_QG3DGC_Pure3D"]),
        _row_tex(r"\textsc{QG-3DGC + 7B LoRA} (Preset 0.55/0.45)", model_results["QG3DGC_7B_LoRA_Preset5545"]),
        _row_tex(r"\textbf{\textsc{QG-3DGC + 7B LoRA} (3D RoI + $H_{\text{LM}}$, Rec.)}", model_results["QG3DGC_7B_LoRA_RecRoI_HLM"]),
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (out_dir / "table_blind_test.tex").write_text(tex_main, encoding="utf-8")

    # Generate Bonus VRU + Natural-Prevalence LaTeX table
    v_rows = []
    for k, disp in [
        ("Full10_GeomRule_GBDT", r"Full-10 Geom-Rule GBDT"),
        ("SFT_RGB_Only_7B_LoRA", r"SFT \texttt{RGB-Only 7B LoRA}"),
        ("DualHead_QG3DGC_Pure3D", r"\textbf{Dual-Head \textsc{QG-3DGC} (Pure 3D)}"),
        ("QG3DGC_7B_LoRA_RecRoI", r"\textbf{\textsc{QG-3DGC + 7B LoRA} (3D RoI)}"),
    ]:
        vm = vru_breakdown["models"][k]
        nm = natprev_res["models"].get(k)
        if nm:
            v_rows.append(
                f"{disp} & {vm['motor_auroc']:.2f} & {vm['motor_rec_at_20fpr']:.1f} & {vm['vru_auroc']:.2f} & {vm['vru_rec_at_20fpr']:.1f} & "
                f"{nm['auroc']:.2f} & {nm['pr_auc']:.2f} & {nm['raw_ece']:.3f} / {nm['val08_temp_prior_ece']:.3f} & {nm['raw_brier']:.3f} / {nm['val08_temp_prior_brier']:.3f} \\\\"
            )
    tex_bonus = "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Blind Test (Seq~09+10) Vehicle vs.\ VRU Breakdown ($n_{\text{veh}}=" + str(n_motor) + r", n_{\text{vru}}=" + str(n_vru) + r"$) \& Natural-Prevalence \texttt{ENV} Calibration ($n=" + f"{len(y_nat_test):,}" + r"$, base rate " + f"{natprev_res['test09_10_pos_rate_pct']:.2f}" + r"\%).}}",
        r"\label{tab:blind_vru_natprev}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"\textbf{Model (Blind Test Seq~09+10)} & \textbf{Motor} & \textbf{Motor} & \textbf{VRU} & \textbf{VRU} & \textbf{NatPrev} & \textbf{NatPrev} & \textbf{NatPrev ECE $\downarrow$} & \textbf{NatPrev Brier $\downarrow$} \\",
        r" & \textbf{AUROC} & \textbf{Rec@20\%FPR} & \textbf{AUROC} & \textbf{Rec@20\%FPR} & \textbf{AUROC} & \textbf{PR-AUC} & \textbf{Raw / Val08-Cal} & \textbf{Raw / Val08-Cal} \\",
        r"\midrule",
        *v_rows,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    (out_dir / "table_vru_natprev.tex").write_text(tex_bonus, encoding="utf-8")

    print("=== BLIND TEST AUDIT COMPLETE ===", flush=True)
    print(json.dumps(full_blind, indent=2), flush=True)
    print("\n=== VRU & NATURAL PREVALENCE ===", flush=True)
    print(json.dumps(bonus_out, indent=2), flush=True)


if __name__ == "__main__":
    main()
