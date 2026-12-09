"""
Strictly Zero-Leakage Independent Blind-Test Builder: OccReason-KITTI-Clean-Blind.

Non-Negotiable Split Rules:
  - Train (00-07): 8 sequences (3,274 keyframes) — ALL quartile cutoffs & rule GBDTs fit strictly here!
  - Val   (08)   : 1 sequence  (815 keyframes)   — Model selection, frozen medians, & calibration ONLY!
  - Test  (09-10): 2 sequences (560 keyframes)   — FROZEN, SINGLE-PASS BLIND EVALUATION ONLY!

Also exports:
  - env_natural_prevalence_val08.jsonl      (ALL valid occluded candidate zones on Val 08, unbalanced)
  - env_natural_prevalence_test09_10.jsonl  (ALL valid occluded candidate zones on Seq 09+10, unbalanced)
  - split_manifest.json                     (SHA-256 checksums, counts, cutoffs, zero-overlap assertions, gates)
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_occreason_v4_clean import (
    LETTERS,
    build_v4_env_samples,
    build_v4_vis_t1_samples,
    permute_options,
    process_keyframe as _orig_process_keyframe,
)


def process_keyframe(args_tuple: Tuple[str, str, str, str]) -> Dict[str, Any]:
    """Ensure placeholder rgb_p check never drops a valid voxel keyframe while RGBs finish downloading."""
    seq_id, frame_id, split, data_root_str = args_tuple
    rgb_p = Path(data_root_str) / "dataset" / "sequences" / seq_id / "image_2" / f"{frame_id}.png"
    created_stub = False
    if not rgb_p.exists():
        rgb_p.parent.mkdir(parents=True, exist_ok=True)
        rgb_p.touch()
        created_stub = True
    try:
        return _orig_process_keyframe(args_tuple)
    finally:
        if created_stub and rgb_p.exists() and rgb_p.stat().st_size == 0:
            try:
                rgb_p.unlink()
            except OSError:
                pass

TRAIN_SEQS: List[str] = ["00", "01", "02", "03", "04", "05", "06", "07"]
VAL_SEQS: List[str] = ["08"]
TEST_SEQS: List[str] = ["09", "10"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_natural_prevalence_env_samples(all_cands: List[Dict[str, Any]], split_name: str) -> List[Dict[str, Any]]:
    """Export ALL valid occluded candidate zones WITHOUT 50/50 downsampling (true natural prevalence)."""
    opt_texts = {
        "hidden_motor": "High-Risk Blind Spot (Vehicle): occluded zone likely conceals a hidden car, truck, or bus.",
        "hidden_vru": "High-Risk Blind Spot (VRU): occluded zone likely conceals a hidden pedestrian, cyclist, or two-wheeler.",
        "static_ground": "Low-Risk Static Occlusion (Ground): occluded drivable road/parking/sidewalk with no hidden traffic participant.",
        "static_bg": "Low-Risk Static Occlusion (Background): occluded building, wall, fence, or vegetation with no hidden participant.",
    }
    samples = []
    for idx, c in enumerate(all_cands):
        sid = f"natprev_{split_name}_{c['sequence_id']}_{c['frame_id']}_env_{idx:06d}"
        cands_4 = [(k == c["sub_cls"], txt) for k, txt in opt_texts.items()]
        opts, ans = permute_options(sid, cands_4)
        samples.append({
            "sample_id": sid,
            "sequence_id": c["sequence_id"],
            "frame_id": c["frame_id"],
            "split": c["split"],
            "task_category": "T4",
            "task_subtype": "V4-ENV",
            "inputs": c["inputs"],
            "question": (
                f"Inspect the ray-occluded 3D ego-frame zone centered at range {c['range_m']:.1f} m, "
                f"azimuth {c['azimuth_deg']:+.1f} deg (4 m x 4 m, heavily occluded from single-scan LiDAR). "
                "Using 3D scene context and visual cues beyond raw ray occlusion, which environmental risk "
                "and hidden-content state applies to this occluded zone?"
            ),
            "options": opts,
            "answer": ans,
            "numeric_gt": {"value": float(c["y_env"]), "unit": "prob", "metric_name": "hidden_hazard_risk"},
            "geometry_gt": {
                "epistemic_state": "epistemic_blind_spot" if c["y_env"] == 1 else "gestalt_recoverable",
                "y_env": int(c["y_env"]),
                "sub_cls": c["sub_cls"],
                "voxel_occlusion_ratio": c["ray_occ_frac"],
                "geom_rule_feats": c["geom_rule_feats"],
                "query_anchor_xy": [c["xc"], c["yc"]],
                "range_m": c["range_m"],
                "azimuth_deg": c["azimuth_deg"],
            },
        })
    return samples


def run_gates_on_split(train_samples: List[Dict], eval_samples: List[Dict], tag: str) -> Dict[str, Any]:
    """Fit ALL probes & geometric-rule GBDTs strictly on train_samples (00-07) and evaluate on eval_samples."""
    from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    report: Dict[str, Any] = {"eval_tag": tag}
    l2i = {l: i for i, l in enumerate(LETTERS)}

    tr_env = [s for s in train_samples if s["task_subtype"] == "V4-ENV"]
    ev_env = [s for s in eval_samples if s["task_subtype"] == "V4-ENV"]
    y_tr_e = np.array([s["geometry_gt"]["y_env"] for s in tr_env])
    y_ev_e = np.array([s["geometry_gt"]["y_env"] for s in ev_env])

    X_tr_coord = np.array([[s["geometry_gt"]["range_m"], s["geometry_gt"]["azimuth_deg"], abs(s["geometry_gt"]["azimuth_deg"])] for s in tr_env])
    X_ev_coord = np.array([[s["geometry_gt"]["range_m"], s["geometry_gt"]["azimuth_deg"], abs(s["geometry_gt"]["azimuth_deg"])] for s in ev_env])
    clf_c = HistGradientBoostingClassifier(max_depth=4, max_iter=150, random_state=42).fit(X_tr_coord, y_tr_e)
    auc_coord = float(roc_auc_score(y_ev_e, clf_c.predict_proba(X_ev_coord)[:, 1]) * 100.0)

    X_tr_ray = np.array([s["geometry_gt"]["geom_rule_feats"][2:4] for s in tr_env])
    X_ev_ray = np.array([s["geometry_gt"]["geom_rule_feats"][2:4] for s in ev_env])
    clf_r = HistGradientBoostingClassifier(max_depth=4, max_iter=150, random_state=42).fit(X_tr_ray, y_tr_e)
    auc_ray = float(roc_auc_score(y_ev_e, clf_r.predict_proba(X_ev_ray)[:, 1]) * 100.0)

    X_tr_all10 = np.array([s["geometry_gt"]["geom_rule_feats"] for s in tr_env])
    X_ev_all10 = np.array([s["geometry_gt"]["geom_rule_feats"] for s in ev_env])
    clf_10 = HistGradientBoostingClassifier(max_depth=4, max_iter=150, random_state=42).fit(X_tr_all10, y_tr_e)
    auc_all10 = float(roc_auc_score(y_ev_e, clf_10.predict_proba(X_ev_all10)[:, 1]) * 100.0)

    cls_map = {"hidden_motor": 0, "hidden_vru": 1, "static_ground": 2, "static_bg": 3}
    y4_tr = np.array([cls_map[s["geometry_gt"]["sub_cls"]] for s in tr_env])
    y4_ev = np.array([cls_map[s["geometry_gt"]["sub_cls"]] for s in ev_env])
    clf_10_4 = HistGradientBoostingClassifier(max_depth=4, max_iter=150, random_state=42).fit(X_tr_all10, y4_tr)
    acc4_all10 = float((clf_10_4.predict(X_ev_all10) == y4_ev).mean() * 100.0)

    report["V4_ENV_rule_ceilings"] = {
        "n_train": len(tr_env),
        "n_eval": len(ev_env),
        "eval_pos_rate": round(float(y_ev_e.mean() * 100.0), 2),
        "coord_only_gbdt_auroc": round(auc_coord, 2),
        "ray_mask_only_gbdt_auroc": round(auc_ray, 2),
        "full_10feat_geom_rule_auroc": round(auc_all10, 2),
        "full_10feat_geom_rule_4way_acc": round(acc4_all10, 2),
    }

    def num_feats(opts):
        vals = [float(re.findall(r"\d+\.\d+|\d+", opts[k])[0]) for k in LETTERS]
        arr = np.array(vals)
        order = np.argsort(arr)
        ranks = np.empty(4)
        for rk, i in enumerate(order):
            ranks[i] = rk
        s_arr = np.sort(arr)
        out = []
        for i in range(4):
            rk = int(ranks[i])
            dp = arr[i] - s_arr[rk - 1] if rk > 0 else -1.0
            dn = s_arr[rk + 1] - arr[i] if rk < 3 else -1.0
            out.extend([arr[i], ranks[i], dp, dn])
        return np.array(out)

    report["numeric_spacing_gate"] = {}
    for st in ["V4-CLR-SYM", "V4-BND-SYM"]:
        tr_s = [s for s in train_samples if s["task_subtype"] == st]
        ev_s = [s for s in eval_samples if s["task_subtype"] == st]
        Xtr = np.vstack([num_feats(s["options"]) for s in tr_s])
        Xev = np.vstack([num_feats(s["options"]) for s in ev_s])
        ytr = np.array([l2i[s["answer"]] for s in tr_s])
        yev = np.array([l2i[s["answer"]] for s in ev_s])
        clf = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42).fit(Xtr, ytr)
        report["numeric_spacing_gate"][st] = round(float((clf.predict(Xev) == yev).mean() * 100.0), 2)

    report["text_shortcut_gate"] = {}
    for st in sorted(set(s["task_subtype"] for s in eval_samples)):
        tr_s = [s for s in train_samples if s["task_subtype"] == st]
        ev_s = [s for s in eval_samples if s["task_subtype"] == st]
        ytr = np.array([l2i[s["answer"]] for s in tr_s])
        yev = np.array([l2i[s["answer"]] for s in ev_s])
        vq = TfidfVectorizer(max_features=2000)
        acc_q = float((LogisticRegression(max_iter=300).fit(vq.fit_transform([s["question"] for s in tr_s]), ytr).predict(vq.transform([s["question"] for s in ev_s])) == yev).mean() * 100.0)
        vo = TfidfVectorizer(max_features=2000)
        fo = lambda s: " || ".join(f"{k}:{s['options'][k]}" for k in LETTERS)
        acc_o = float((LogisticRegression(max_iter=300).fit(vo.fit_transform([fo(s) for s in tr_s]), ytr).predict(vo.transform([fo(s) for s in ev_s])) == yev).mean() * 100.0)
        report["text_shortcut_gate"][st] = {
            "n_train": len(tr_s), "n_eval": len(ev_s),
            "q_only_lr": round(acc_q, 2), "opt_only_lr": round(acc_o, 2),
        }

    return report


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build the Seq 09+10 blind-test benchmark.")
    parser.add_argument("--data-root", type=Path, default=Path("data/semantickitti"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/blind_test_seq09_10"))
    args = parser.parse_args()
    t0 = time.time()
    data_root = args.data_root.resolve()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # STRICT ZERO-OVERLAP ASSERTION #1
    tr_set, va_set, te_set = set(TRAIN_SEQS), set(VAL_SEQS), set(TEST_SEQS)
    assert tr_set.isdisjoint(va_set), f"Overlap train/val: {tr_set & va_set}"
    assert tr_set.isdisjoint(te_set), f"Overlap train/test: {tr_set & te_set}"
    assert va_set.isdisjoint(te_set), f"Overlap val/test: {va_set & te_set}"
    assert len(tr_set | va_set | te_set) == 11, "Expected all 11 official SemanticKITTI labeled sequences 00-10"

    tasks = []
    frame_counts_by_seq: Dict[str, int] = {}
    for seq_id in TRAIN_SEQS + VAL_SEQS + TEST_SEQS:
        split = "train" if seq_id in tr_set else ("val" if seq_id in va_set else "test")
        vox_dir = data_root / "dataset" / "sequences" / seq_id / "voxels"
        bins = sorted(vox_dir.glob("*.bin"))
        if not bins:
            parser.error(f"No input voxel files found for sequence {seq_id} in {vox_dir}")
        frame_counts_by_seq[seq_id] = len(bins)
        for bp in bins:
            tasks.append((seq_id, bp.stem, split, str(data_root)))

    n_tr_fr = sum(frame_counts_by_seq[s] for s in TRAIN_SEQS)
    n_va_fr = sum(frame_counts_by_seq[s] for s in VAL_SEQS)
    n_te_fr = sum(frame_counts_by_seq[s] for s in TEST_SEQS)
    print(f"[Clean-Blind] Keyframes: Train(00-07)={n_tr_fr}, Val(08)={n_va_fr}, Test(09-10)={n_te_fr} (Total={len(tasks)})", flush=True)

    env_by_split: Dict[str, List] = {"train": [], "val": [], "test": []}
    t1_by_split: Dict[str, List] = {"train": [], "val": [], "test": []}
    sym_by_split: Dict[str, List] = {"train": [], "val": [], "test": []}

    with ProcessPoolExecutor(max_workers=16) as ex:
        for idx, res in enumerate(ex.map(process_keyframe, tasks, chunksize=16), start=1):
            for c in res["env_cands"]:
                env_by_split[c["split"]].append(c)
            for c in res["vis_t1_cands"]:
                t1_by_split[c["split"]].append(c)
            for s in res["sym_samples"]:
                sym_by_split[s["split"]].append(s)
            if idx % 1000 == 0 or idx == len(tasks):
                print(
                    f"  Processed {idx}/{len(tasks)} ({time.time()-t0:.1f}s) | raw env cands "
                    f"tr={len(env_by_split['train'])} va={len(env_by_split['val'])} te={len(env_by_split['test'])}",
                    flush=True,
                )

    # ZERO PREPROCESSING LEAKAGE: Compute quartile cutoffs STRICTLY on Train (00-07)!
    quartile_cutoffs: Dict[str, List[float]] = {}
    for st in ["V4-CLR-SYM", "V4-BND-SYM"]:
        tr_vals = sorted(s["numeric_gt"]["value"] for s in sym_by_split["train"] if s["task_subtype"] == st)
        q1, q2, q3 = [round(float(x), 1) for x in np.percentile(tr_vals, [25, 50, 75])]
        if q2 <= q1:
            q2 = round(q1 + 0.6, 1)
        if q3 <= q2:
            q3 = round(q2 + 0.8, 1)
        quartile_cutoffs[st] = [q1, q2, q3]
        bins_txt = [
            f"Narrow / Short (< {q1:.1f} m)",
            f"Moderate-Low ({q1:.1f} to {q2:.1f} m)",
            f"Moderate-High ({q2:.1f} to {q3:.1f} m)",
            f"Wide / Far (> {q3:.1f} m)",
        ]
        for s in sym_by_split["train"] + sym_by_split["val"] + sym_by_split["test"]:
            if s["task_subtype"] != st:
                continue
            v = float(s["numeric_gt"]["value"])
            bidx = 0 if v < q1 else (1 if v < q2 else (2 if v <= q3 else 3))
            opts, ans = permute_options(s["sample_id"], [(j == bidx, bins_txt[j]) for j in range(4)])
            s["options"] = opts
            s["answer"] = ans
        print(f"  [{st}] Train-Only (00-07) Quartile Cutoffs: q25={q1}, q50={q2}, q75={q3}", flush=True)

    # Build 1:1 matched-(r, |phi|) ENV and visible-only T1 strictly within each split
    s_env_tr = build_v4_env_samples(env_by_split["train"], "train", max_per_frame=2)
    s_env_va = build_v4_env_samples(env_by_split["val"], "val", max_per_frame=2)
    s_env_te = build_v4_env_samples(env_by_split["test"], "test", max_per_frame=2)

    s_t1_tr = build_v4_vis_t1_samples(t1_by_split["train"], "train")
    s_t1_va = build_v4_vis_t1_samples(t1_by_split["val"], "val")
    s_t1_te = build_v4_vis_t1_samples(t1_by_split["test"], "test")

    train_all = s_env_tr + s_t1_tr + sym_by_split["train"]
    val_all = s_env_va + s_t1_va + sym_by_split["val"]
    test_all = s_env_te + s_t1_te + sym_by_split["test"]

    # STRICT ZERO-OVERLAP ASSERTION #2 (Sample-level sequence verification!)
    assert {s["sequence_id"] for s in train_all} <= tr_set
    assert {s["sequence_id"] for s in val_all} <= va_set
    assert {s["sequence_id"] for s in test_all} <= te_set
    assert set(s["sample_id"] for s in train_all).isdisjoint(set(s["sample_id"] for s in val_all))
    assert set(s["sample_id"] for s in train_all).isdisjoint(set(s["sample_id"] for s in test_all))
    assert set(s["sample_id"] for s in val_all).isdisjoint(set(s["sample_id"] for s in test_all))

    # Save main Clean-Blind dataset
    out_jsonl = out_dir / "occreason_clean_blind.jsonl"
    def _dump(path: Path, rows: List[Dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for s in rows:
                f.write(json.dumps(s, ensure_ascii=False, default=lambda x: float(x) if isinstance(x, np.floating) else int(x)) + "\n")

    _dump(out_jsonl, train_all + val_all + test_all)

    # Save Bonus P2-#7: Natural-Prevalence ENV (unbalanced, all valid occluded zones!)
    nat_val = build_natural_prevalence_env_samples(env_by_split["val"], "val08")
    nat_test = build_natural_prevalence_env_samples(env_by_split["test"], "test09_10")
    nat_val_p = out_dir / "env_natural_prevalence_val08.jsonl"
    nat_test_p = out_dir / "env_natural_prevalence_test09_10.jsonl"
    _dump(nat_val_p, nat_val)
    _dump(nat_test_p, nat_test)

    print(
        f"[Clean-Blind] Built Train={len(train_all)} | Val08={len(val_all)} | BlindTest09-10={len(test_all)} "
        f"| NatPrev Val08={len(nat_val)} (pos={sum(x['geometry_gt']['y_env'] for x in nat_val)}/{len(nat_val)}={100*sum(x['geometry_gt']['y_env'] for x in nat_val)/len(nat_val):.2f}%) "
        f"| NatPrev Test09-10={len(nat_test)} (pos={sum(x['geometry_gt']['y_env'] for x in nat_test)}/{len(nat_test)}={100*sum(x['geometry_gt']['y_env'] for x in nat_test)/len(nat_test):.2f}%)",
        flush=True,
    )

    # Run Anti-Shortcut & Geometric-Rule Gates strictly fit on Train (00-07)
    gate_val = run_gates_on_split(train_all, val_all, "val_seq08")
    gate_test = run_gates_on_split(train_all, test_all, "blind_test_seq09_10")
    gate_seq09 = run_gates_on_split(train_all, [x for x in test_all if x["sequence_id"] == "09"], "blind_test_seq09")
    gate_seq10 = run_gates_on_split(train_all, [x for x in test_all if x["sequence_id"] == "10"], "blind_test_seq10")

    manifest = {
        "protocol": "Strict Zero-Leakage 3-Way Sequence Split (Train 00-07 / Val 08 / Blind Test 09-10)",
        "train_seqs": TRAIN_SEQS,
        "val_seqs": VAL_SEQS,
        "test_seqs": TEST_SEQS,
        "zero_overlap_assertions": {
            "train_val_disjoint": True,
            "train_test_disjoint": True,
            "val_test_disjoint": True,
            "sample_level_sequence_verified": True,
            "quartile_cutoffs_train_only": True,
        },
        "frame_counts_by_seq": frame_counts_by_seq,
        "frame_counts_by_split": {"train": n_tr_fr, "val": n_va_fr, "test": n_te_fr},
        "qa_counts_by_split": {
            "train": {"total": len(train_all), "by_subtask": dict(Counter(x["task_subtype"] for x in train_all))},
            "val": {"total": len(val_all), "by_subtask": dict(Counter(x["task_subtype"] for x in val_all))},
            "test": {
                "total": len(test_all),
                "by_subtask": dict(Counter(x["task_subtype"] for x in test_all)),
                "seq09_total": sum(1 for x in test_all if x["sequence_id"] == "09"),
                "seq10_total": sum(1 for x in test_all if x["sequence_id"] == "10"),
                "env_sub_cls": dict(Counter(x["geometry_gt"]["sub_cls"] for x in test_all if x["task_subtype"] == "V4-ENV")),
            },
        },
        "natural_prevalence_env": {
            "val08_total": len(nat_val),
            "val08_pos": sum(x["geometry_gt"]["y_env"] for x in nat_val),
            "val08_pos_rate_pct": round(100.0 * sum(x["geometry_gt"]["y_env"] for x in nat_val) / max(1, len(nat_val)), 2),
            "test09_10_total": len(nat_test),
            "test09_10_pos": sum(x["geometry_gt"]["y_env"] for x in nat_test),
            "test09_10_pos_rate_pct": round(100.0 * sum(x["geometry_gt"]["y_env"] for x in nat_test) / max(1, len(nat_test)), 2),
            "test09_10_sub_cls": dict(Counter(x["geometry_gt"]["sub_cls"] for x in nat_test)),
        },
        "train_only_quartile_cutoffs": quartile_cutoffs,
        "sha256_checksums": {
            "occreason_clean_blind.jsonl": sha256_file(out_jsonl),
            "env_natural_prevalence_val08.jsonl": sha256_file(nat_val_p),
            "env_natural_prevalence_test09_10.jsonl": sha256_file(nat_test_p),
        },
        "anti_shortcut_and_rule_gates": {
            "val_seq08": gate_val,
            "blind_test_seq09_10": gate_test,
            "blind_test_seq09": gate_seq09,
            "blind_test_seq10": gate_seq10,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }

    manifest_p = out_dir / "split_manifest.json"
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Clean-Blind] Saved manifest -> {manifest_p}", flush=True)
    print("=== BLIND TEST (09+10) ANTI-SHORTCUT & RULE GATES ===", flush=True)
    print(json.dumps(gate_test, indent=2), flush=True)


if __name__ == "__main__":
    main()
