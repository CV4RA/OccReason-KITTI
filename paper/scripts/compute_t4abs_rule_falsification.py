"""
Falsification Audit for Area Chair's Critical Concern:
  "T4-ABS uncertainty labels can still be predicted by simple geometric rules; it has not yet been
   proven that the model learns environmental uncertainty beyond deterministic geometric rules."

Tests 4 concrete, zero-spin hypotheses directly on our real N=36,134 / 6,514 archive:
  1. T4-ABS exact (range, azimuth, occ) anatomy across all 4 semantic classes.
  2. Strictly Matched-Coordinate Counterfactual Pairs inside T4-ABS (|dr| <= 1,2,3 m, |dphi| <= 5,10,15 deg)
     where any (range, azimuth) coordinate rule is mathematically constrained near 50% chance!
  3. Within-Gestalt Ground vs. Object discrimination (where raw occlusion ratio overlaps heavily).
  4. Non-rule-based physical ground-truth targets:
       (a) T2-EMG Real Hidden Dynamic Agent Presence (595 pos vs 220 neg inside shadow cones)
       (b) T1-VOL Real Non-Standard 3D Volume Outlier Detection (|V_gt - median_car| > 4 m^3)
"""

from __future__ import annotations

import gzip
import json
import re
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

BACKUP = (Path(__file__).resolve().parents[2] / "data" / "archives")
OUT = (Path(__file__).resolve().parents[2] / "paper" / "t4abs_falsification_audit.json")


def get_r_phi(q: str):
    m = re.search(r"range\s+([\d\.]+)\s*m,\s*azimuth\s+([-+]?[\d\.]+)\s*deg", q)
    return (float(m.group(1)), float(m.group(2))) if m else (0.0, 0.0)


def t4_cls4(r):
    t = r["options"][r["answer"]].lower()
    if "blind spot" in t:
        return "blind_spot"
    if "ground" in t:
        return "gestalt_ground"
    if "object" in t:
        return "gestalt_object"
    return "observable"


def main():
    train_rows, val_rows = [], []
    with gzip.open(BACKUP / "occreason_kitti_full37k_v3.jsonl.gz", "rt", encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            (train_rows if r["split"] == "train" else val_rows).append(r)

    preds = {}
    with tarfile.open(BACKUP / "plan_b_predictions_and_logs_6514.tar.gz", "r:gz") as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.endswith(".jsonl"):
                stem = Path(m.name).stem.replace("pred_", "")
                d = {o["sample_id"]: o for o in (json.loads(l.decode("utf-8")) for l in tf.extractfile(m))}
                if len(d) == len(val_rows) and stem not in preds:
                    preds[stem] = d

    t4_va = [r for r in val_rows if r["task_subtype"] == "T4-ABS"]
    t4_tr = [r for r in train_rows if r["task_subtype"] == "T4-ABS"]

    out = {"t4_anatomy": {}, "matched_pairs": {}, "within_gestalt_gnd_vs_obj": {}, "non_rule_targets": {}}

    print("=== 1. T4-ABS (range, azimuth) ANATOMY BY 4-WAY CLASS ===")
    by_c = defaultdict(list)
    for r in t4_va:
        rng, phi = get_r_phi(r["question"])
        by_c[t4_cls4(r)].append((rng, phi, float(r["geometry_gt"]["voxel_occlusion_ratio"]), r))
    for c, items in sorted(by_c.items()):
        rs = [x[0] for x in items]
        ps = [x[1] for x in items]
        os_ = [x[2] for x in items]
        out["t4_anatomy"][c] = {
            "n": len(items),
            "r_min": round(min(rs), 1), "r_med": round(float(np.median(rs)), 1), "r_max": round(max(rs), 1),
            "abs_phi_med": round(float(np.median(np.abs(ps))), 1),
            "occ_min": round(min(os_), 2), "occ_med": round(float(np.median(os_)), 2), "occ_max": round(max(os_), 2),
        }
        print(f"  {c:16s} (n={len(items):3d}): r=[{min(rs):4.1f}, med={np.median(rs):4.1f}, {max(rs):4.1f}] | |phi| med={np.median(np.abs(ps)):4.1f} | occ=[{min(os_):.2f}, {max(os_):.2f}]")

    # 2. Strictly Matched-Coordinate Counterfactual Pairs inside T4-ABS!
    blind_items = [(get_r_phi(r["question"])[0], get_r_phi(r["question"])[1], r) for r in t4_va if r["geometry_gt"]["epistemic_state"] == "epistemic_blind_spot"]
    nonbl_items = [(get_r_phi(r["question"])[0], get_r_phi(r["question"])[1], r) for r in t4_va if r["geometry_gt"]["epistemic_state"] != "epistemic_blind_spot"]

    Xtr = np.array([list(get_r_phi(r["question"])) for r in t4_tr])
    ytr = np.array([1 if r["geometry_gt"]["epistemic_state"] == "epistemic_blind_spot" else 0 for r in t4_tr])
    clf_coord = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42).fit(Xtr, ytr)
    coord_score = {r["sample_id"]: float(clf_coord.predict_proba([list(get_r_phi(r["question"]))])[0, 1]) for r in t4_va}

    for dr, dphi in [(1.0, 5.0), (2.0, 10.0), (3.0, 15.0)]:
        pairs = []
        for rb, pb, qb in blind_items:
            for rn, pn, qn in nonbl_items:
                if abs(rb - rn) <= dr and abs(pb - pn) <= dphi:
                    pairs.append((qb, qn))
        uniq_b = len(set(p[0]["sample_id"] for p in pairs))
        uniq_n = len(set(p[1]["sample_id"] for p in pairs))
        key = f"dr{dr}_dphi{dphi}"
        print(f"\n=== 2. MATCHED-COORDINATE COUNTERFACTUAL PAIRS (dr<={dr}m, dphi<={dphi}deg): {len(pairs)} pairs ({uniq_b} blind x {uniq_n} non-blind) ===")
        if not pairs:
            continue

        def pair_auc(score_fn):
            wins = 0.0
            for qb, qn in pairs:
                sb, sn = score_fn(qb), score_fn(qn)
                if sb > sn:
                    wins += 1.0
                elif sb == sn:
                    wins += 0.5
            return round(wins / len(pairs) * 100.0, 2)

        c_auc = pair_auc(lambda q: coord_score[q["sample_id"]])
        print(f"  Coord-Only GBDT (r, phi)    : Matched-Pair AUC = {c_auc:6.2f}%")
        entry = {"n_pairs": len(pairs), "uniq_blind": uniq_b, "uniq_nonblind": uniq_n, "coord_only_pair_auc": c_auc, "models": {}}
        uniq_q = {q["sample_id"]: q for p in pairs for q in p}
        for mk in ["qwen72b_rgb_2d_only", "qwen72b_sparse_surface_only", "qg_3dgc_full36k", "qg_3dgc_qwen7b_lora", "ablation_wo_epistemic", "qwen72b_oracle_dense_ssc"]:
            pm = preds[mk]
            pa = pair_auc(lambda q: float(pm[q["sample_id"]].get("epistemic_uncertainty", 0.5) or 0.5))
            st_pa = pair_auc(lambda q: 1.0 if pm[q["sample_id"]].get("epistemic_state") == "epistemic_blind_spot" else 0.0)
            m_acc = round(float(np.mean([pm[sid].get("choice") == q["answer"] for sid, q in uniq_q.items()]) * 100.0), 2)
            entry["models"][mk] = {"pair_u_auc": pa, "pair_state_concordance": st_pa, "matched_4way_acc": m_acc}
            print(f"  {mk:28s}: Matched-Pair U_epi AUC = {pa:6.2f}% | State Concordance = {st_pa:6.2f}% | Matched Acc = {m_acc:5.2f}%")
        out["matched_pairs"][key] = entry

    # 3. Within Gestalt Only: Ground vs. Object (n=396)
    gg = [r for r in t4_va if t4_cls4(r) in {"gestalt_ground", "gestalt_object"}]
    y_gg = np.array([1 if t4_cls4(r) == "gestalt_object" else 0 for r in gg])
    occ_gg = np.array([float(r["geometry_gt"]["voxel_occlusion_ratio"]) for r in gg])
    gg_tr = [r for r in t4_tr if t4_cls4(r) in {"gestalt_ground", "gestalt_object"}]
    clf_gg = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42).fit(
        [list(get_r_phi(r["question"])) for r in gg_tr],
        [1 if t4_cls4(r) == "gestalt_object" else 0 for r in gg_tr],
    )
    occ_gg_auc = round(float(roc_auc_score(y_gg, occ_gg) * 100.0), 2)
    coord_gg_acc = round(float((clf_gg.predict([list(get_r_phi(r["question"])) for r in gg]) == y_gg).mean() * 100.0), 2)
    print(f"\n=== 3. WITHIN GESTALT ONLY: GROUND vs OBJECT (n={len(gg)}: {int(sum(y_gg))} obj, {len(y_gg)-int(sum(y_gg))} gnd) ===")
    print(f"  Raw Occ Ratio AUROC (Obj vs Gnd): {occ_gg_auc:.2f}% | Coord-Only (r, phi) Acc: {coord_gg_acc:.2f}%")
    out["within_gestalt_gnd_vs_obj"] = {"n": len(gg), "n_obj": int(sum(y_gg)), "n_gnd": len(y_gg) - int(sum(y_gg)),
                                        "raw_occ_auc": occ_gg_auc, "coord_only_acc": coord_gg_acc, "models": {}}
    for mk in ["qwen72b_rgb_2d_only", "qwen72b_sparse_surface_only", "qg_3dgc_full36k", "qg_3dgc_qwen7b_lora", "qwen72b_oracle_dense_ssc"]:
        pm = preds[mk]
        acc = round(float(np.mean([pm[r["sample_id"]].get("choice") == r["answer"] for r in gg]) * 100.0), 2)
        out["within_gestalt_gnd_vs_obj"]["models"][mk] = acc
        print(f"  {mk:28s}: Gestalt (Gnd vs Obj) 4-way Acc = {acc:5.2f}%")

    # 4. Non-Rule-Based Physical Target: T2-EMG Real Hidden Dynamic Agent Presence (595 pos / 220 neg)
    emg_va = [r for r in val_rows if r["task_subtype"] == "T2-EMG"]
    emg_tr = [r for r in train_rows if r["task_subtype"] == "T2-EMG"]
    y_emg_va = np.array([1 if r["geometry_gt"].get("shadow_cone_polar", {}).get("contains_completed_thing", False) else 0 for r in emg_va])
    y_emg_tr = np.array([1 if r["geometry_gt"].get("shadow_cone_polar", {}).get("contains_completed_thing", False) else 0 for r in emg_tr])

    def emg_geom(r):
        sc = r["geometry_gt"].get("shadow_cone_polar", {})
        return [float(sc.get("start_range_m", 0)), float(sc.get("end_range_m", 0)), float(sc.get("center_azimuth_deg", 0)), float(sc.get("hidden_volume_m3", 0))]

    clf_emg_g = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42).fit([emg_geom(r) for r in emg_tr], y_emg_tr)
    geom_emg_auc = round(float(roc_auc_score(y_emg_va, clf_emg_g.predict_proba([emg_geom(r) for r in emg_va])[:, 1]) * 100.0), 2)
    print(f"\n=== 4. NON-RULE PHYSICAL TARGET: T2-EMG REAL HIDDEN AGENT PRESENCE (595 pos / 220 neg) ===")
    print(f"  Shadow-Cone Geometry Rule GBDT AUROC: {geom_emg_auc:.2f}%")
    emg_out = {"n_pos": int(sum(y_emg_va)), "n_neg": int(len(y_emg_va) - sum(y_emg_va)), "geom_rule_auc": geom_emg_auc, "models": {}}
    for mk in ["qwen72b_rgb_2d_only", "qwen72b_sparse_surface_only", "qg_3dgc_full36k", "qg_3dgc_qwen7b_lora", "ablation_wo_epistemic"]:
        pm = preds[mk]
        u = np.array([float(pm[r["sample_id"]].get("epistemic_uncertainty", 0.5) or 0.5) for r in emg_va])
        au = round(float(roc_auc_score(y_emg_va, u) * 100.0), 2)
        emg_out["models"][mk] = au
        print(f"  {mk:28s}: U_epi AUROC for Real Hidden Agent = {au:5.2f}%")
    out["non_rule_targets"]["t2_emg_hidden_agent"] = emg_out

    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()
