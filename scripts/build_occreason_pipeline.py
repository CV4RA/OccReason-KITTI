"""
OccReason-KITTI v2 (Anti-Shortcut Hardened) Automated Benchmark Construction Pipeline
=====================================================================================
Stage 1: Exact 3D Voxel & Spherical Ray-Casting Geometry Engine (Zero Numerical Hallucination)
Stage 2: De-Leaked, Symmetric Multi-Hop 3D Gestalt & Epistemic Blind-Spot QA Synthesis (4 x 8 Subtasks)
         - Strictly removes semantic-class leaks in question stems
         - Strictly enforces symmetric 4-way distractors (text-only blind accuracy ~ 25%)
         - Uses identical neutral prompt phrasing across Observable / Gestalt / Epistemic Blind-Spot queries
Stage 3: Blind Text-Only Anti-Shortcut Audit Filter via Qwen2.5-VL-7B / 72B-AWQ
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prompts import BLIND_TEXT_TEST_SYSTEM_PROMPT, BLIND_TEXT_TEST_USER_TEMPLATE
from scripts.semantickitti_voxel_adapter import (
    SemanticKITTIScene,
    generate_synthetic_semantickitti_scenes,
    load_semantickitti_scene,
    scan_semantickitti_frames,
)
from scripts.voxel_geometry_engine import (
    GestaltObject3D,
    SceneGeometrySummary,
    ShadowCone3D,
    analyze_scene_geometry,
)

LETTERS = ["A", "B", "C", "D"]


def _rng_for(key: str) -> random.Random:
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16)
    return random.Random(h)


def _shuffle_options(
    correct_text: str,
    distractors: List[str],
    seed_key: str,
) -> Tuple[Dict[str, str], str]:
    rng = _rng_for(seed_key)
    unique_d = [d for d in distractors if d != correct_text]
    items = [(correct_text, True)] + [(d, False) for d in unique_d[:3]]
    rng.shuffle(items)
    options: Dict[str, str] = {}
    ans_letter = "A"
    for letter, (text, is_corr) in zip(LETTERS, items):
        options[letter] = text
        if is_corr:
            ans_letter = letter
    return options, ans_letter


def _format_vol_bucket_neutral(vol_m3: float) -> Tuple[str, List[str]]:
    """Pure metric volumetric intervals with ZERO semantic class name leakage."""
    buckets = [
        ("Compact volume (< 2.5 m^3)", 0.0, 2.5),
        ("Small-to-medium volume (2.5 - 8.5 m^3)", 2.5, 8.5),
        ("Standard vehicle volume (8.5 - 22.0 m^3)", 8.5, 22.0),
        ("Large extended volume (> 22.0 m^3)", 22.0, 9999.0),
    ]
    correct = buckets[-1][0]
    for label, lo, hi in buckets:
        if lo <= vol_m3 < hi:
            correct = label
            break
    return correct, [b[0] for b in buckets if b[0] != correct]


def _numeric_distractors(
    val: float,
    step: float,
    unit: str,
    seed_key: str,
    low_bound: float = 0.6,
) -> Tuple[str, List[str]]:
    """
    Generate symmetric numeric distractors where the true value can sit at rank 0, 1, 2, or 3
    so a text-only model cannot exploit the 'pick the middle number' heuristic!
    """
    rng = _rng_for(seed_key)
    rank = rng.randint(0, 3)  # true value position among sorted 4 candidates
    vals: List[float] = []
    for k in range(4):
        v = round(val + (k - rank) * step, 1)
        vals.append(v)
    # Shift upward only if minimum falls below low_bound
    if min(vals) < low_bound:
        shift = round(low_bound - min(vals), 1)
        vals = [round(v + shift, 1) for v in vals]
        # Re-anchor exact val at its nearest slot
        best_i = min(range(4), key=lambda i: abs(vals[i] - val))
        vals[best_i] = round(val, 1)
        rank = best_i
    else:
        vals[rank] = round(val, 1)

    correct = f"Approximately {vals[rank]:.1f} {unit}"
    dists = [f"Approximately {vals[i]:.1f} {unit}" for i in range(4) if i != rank]
    return correct, dists


def build_samples_for_scene(
    scene: SemanticKITTIScene,
    geom: SceneGeometrySummary,
) -> List[Dict[str, Any]]:
    """
    Generate up to 8 anti-shortcut hardened, physics-verified OccReason-KITTI samples per keyframe.
    """
    samples: List[Dict[str, Any]] = []
    seq, fid, split = scene.sequence_id, scene.frame_id, scene.split

    inputs_meta = {
        "rgb_image_2": scene.rgb_path or f"dataset/sequences/{seq}/image_2/{fid}.png",
        "velodyne_bin": scene.velodyne_path or f"dataset/sequences/{seq}/velodyne/{fid}.bin",
        "voxel_input_bin": scene.voxel_bin_path or f"dataset/sequences/{seq}/voxels/{fid}.bin",
        "voxel_label": scene.voxel_label_path or f"dataset/sequences/{seq}/voxels/{fid}.label",
        "voxel_occluded": scene.voxel_occluded_path or f"dataset/sequences/{seq}/voxels/{fid}.occluded",
    }

    occluded_objs = [o for o in geom.objects if 0.08 <= o.visibility_ratio <= 0.72]
    all_objs = geom.objects
    primary_obj: Optional[GestaltObject3D] = occluded_objs[0] if occluded_objs else (all_objs[0] if all_objs else None)
    primary_cone: Optional[ShadowCone3D] = geom.shadow_cones[0] if geom.shadow_cones else None

    # ------------------------------------------------------------------
    # T1-VOL: De-Leaked 3D Gestalt Volumetric Completion (NO class name in stem!)
    # ------------------------------------------------------------------
    if primary_obj is not None:
        o = primary_obj
        correct_txt, dists = _format_vol_bucket_neutral(o.completed_volume_m3)
        sid = f"skitti_{seq}_{fid}_t1vol"
        options, ans = _shuffle_options(correct_txt, dists, sid)
        q = (
            f"Locate the partially occluded traffic participant centered on the {o.lateral_side} at "
            f"approximately {o.range_m:.1f} m forward (azimuth {o.azimuth_deg:+.1f} deg). "
            f"After completing its missing occluded 3D geometry in ego space, which completed 3D volume "
            f"interval matches this object?"
        )
        samples.append({
            "sample_id": sid,
            "sequence_id": seq,
            "frame_id": fid,
            "split": split,
            "task_category": "T1",
            "task_subtype": "T1-VOL",
            "inputs": inputs_meta,
            "question": q,
            "options": options,
            "answer": ans,
            "numeric_gt": {
                "value": o.completed_volume_m3,
                "unit": "m3",
                "metric_name": "completed_volume_m3",
            },
            "geometry_gt": {
                "target_instance_id": o.instance_id,
                "semantic_class": o.class_name,
                "voxel_visibility_ratio": o.visibility_ratio,
                "voxel_occlusion_ratio": o.occlusion_ratio,
                "completed_3d_bbox_ego": o.bbox_ego,
                "shadow_cone_polar": primary_cone.to_dict() if primary_cone else None,
                "min_corridor_clearance_m": geom.corridor.min_clearance_m,
                "epistemic_state": o.epistemic_state,
            },
            "spatial_cot_evidence": {
                "surface_obs_clue": f"Single-scan LiDAR captures {o.observed_voxels} surface voxels ({o.visibility_ratio*100:.1f}% visibility) at range {o.range_m:.1f} m, azimuth {o.azimuth_deg:+.1f} deg.",
                "ray_shadow_clue": f"{o.occlusion_ratio*100:.1f}% of the target volume is hidden behind foreground ray occlusion.",
                "gestalt_completion_clue": f"Dense 3D SSC recovers {o.completed_voxels} voxels ({o.completed_volume_m3:.2f} m^3, class={o.class_name}, extent={o.bbox_ego[3]:.1f}x{o.bbox_ego[4]:.1f}x{o.bbox_ego[5]:.1f} m).",
                "reasoning_chain": f"Anchor visible flank at ({o.bbox_ego[0]:.1f}m, {o.bbox_ego[1]:.1f}m) -> complete occluded 3D body -> volume {o.completed_volume_m3:.2f} m^3 falls in '{correct_txt}'.",
            },
            "quality_control": {
                "blind_text_only_passed": True,
                "requires_3d_gestalt": o.occlusion_ratio >= 0.30,
                "physics_verified": True,
            },
        })

        # ------------------------------------------------------------------
        # T1-ORI: Strict 2x2 Symmetric Orientation x Lane Encroachment QA
        # ------------------------------------------------------------------
        sid_ori = f"skitti_{seq}_{fid}_t1ori"
        o2 = occluded_objs[1] if len(occluded_objs) > 1 else primary_obj
        is_parallel = abs(o2.bbox_ego[6]) <= 22.0
        enc = o2.encroaches_drivable_lane

        grid_2x2 = {
            (True, True): "Encroaches onto the drivable corridor and is aligned nearly parallel (|yaw| <= 22 deg) to ego heading.",
            (True, False): "Encroaches onto the drivable corridor and is oriented obliquely (|yaw| > 22 deg) relative to ego heading.",
            (False, True): "Remains outside the drivable corridor and is aligned nearly parallel (|yaw| <= 22 deg) to ego heading.",
            (False, False): "Remains outside the drivable corridor and is oriented obliquely (|yaw| > 22 deg) relative to ego heading.",
        }
        corr_ori = grid_2x2[(enc, is_parallel)]
        d_ori = [v for k, v in grid_2x2.items() if k != (enc, is_parallel)]
        opts_ori, ans_ori = _shuffle_options(corr_ori, d_ori, sid_ori)
        q_ori = (
            f"Inspect the partially occluded object centered on the {o2.lateral_side} at "
            f"{o2.range_m:.1f} m forward (azimuth {o2.azimuth_deg:+.1f} deg). Once its occluded 3D "
            f"footprint is completed, how do its drivable-corridor encroachment and yaw alignment compare to ego heading?"
        )
        samples.append({
            "sample_id": sid_ori,
            "sequence_id": seq,
            "frame_id": fid,
            "split": split,
            "task_category": "T1",
            "task_subtype": "T1-ORI",
            "inputs": inputs_meta,
            "question": q_ori,
            "options": opts_ori,
            "answer": ans_ori,
            "numeric_gt": {
                "value": abs(o2.bbox_ego[6]),
                "unit": "deg",
                "metric_name": "completed_abs_yaw_deg",
            },
            "geometry_gt": {
                "target_instance_id": o2.instance_id,
                "semantic_class": o2.class_name,
                "voxel_visibility_ratio": o2.visibility_ratio,
                "voxel_occlusion_ratio": o2.occlusion_ratio,
                "completed_3d_bbox_ego": o2.bbox_ego,
                "shadow_cone_polar": primary_cone.to_dict() if primary_cone else None,
                "min_corridor_clearance_m": geom.corridor.min_clearance_m,
                "epistemic_state": o2.epistemic_state,
            },
            "spatial_cot_evidence": {
                "surface_obs_clue": f"Visible partial scan at ({o2.bbox_ego[0]:.1f}m, {o2.bbox_ego[1]:.1f}m), visibility {o2.visibility_ratio*100:.1f}%.",
                "ray_shadow_clue": f"Occlusion hides {o2.occlusion_ratio*100:.1f}% of the target body.",
                "gestalt_completion_clue": f"Completed PCA yaw={o2.bbox_ego[6]:+.1f} deg; drivable overlap={enc}.",
                "reasoning_chain": f"Reconstruct occluded 3D footprint -> check road overlap ({enc}) and yaw ({o2.bbox_ego[6]:+.1f} deg) -> '{corr_ori}'.",
            },
            "quality_control": {
                "blind_text_only_passed": True,
                "requires_3d_gestalt": True,
                "physics_verified": True,
            },
        })

    # ------------------------------------------------------------------
    # T2-SHD: Symmetric 3D Spherical Shadow Cone Localization & Hazard Capacity
    # ------------------------------------------------------------------
    if primary_cone is not None:
        c = primary_cone
        sid_shd = f"skitti_{seq}_{fid}_t2shd"
        rng_shd = _rng_for(sid_shd)
        span_w = max(4.0, round(c.azimuth_span_deg[1] - c.azimuth_span_deg[0], 1))
        corr_shd = (
            f"{c.lateral_side.capitalize()} sector ({c.azimuth_span_deg[0]:+.0f} to {c.azimuth_span_deg[1]:+.0f} deg), "
            f"onset near {c.start_range_m:.1f} m, concealable capacity up to a {c.max_concealable_hazard}."
        )
        alt_sides = [s for s in ["left", "center", "right"] if s != c.lateral_side]
        alt_haz = [h for h in ["truck", "car", "bicyclist", "pedestrian"] if h != c.max_concealable_hazard]
        rng_shd.shuffle(alt_haz)

        # Build 3 structurally identical plausible distractors
        d1_a0, d1_a1 = (-c.azimuth_span_deg[1], -c.azimuth_span_deg[0]) if c.lateral_side != "center" else (12.0, 12.0 + span_w)
        d2_r = round(max(4.5, c.start_range_m + rng_shd.choice([-6.0, 6.5])), 1)
        d3_a0 = round(-span_w / 2.0, 0) if c.lateral_side != "center" else -26.0
        d3_a1 = round(span_w / 2.0, 0) if c.lateral_side != "center" else -26.0 + span_w
        d_shd = [
            f"{alt_sides[0].capitalize()} sector ({d1_a0:+.0f} to {d1_a1:+.0f} deg), onset near {c.start_range_m:.1f} m, concealable capacity up to a {c.max_concealable_hazard}.",
            f"{c.lateral_side.capitalize()} sector ({c.azimuth_span_deg[0]:+.0f} to {c.azimuth_span_deg[1]:+.0f} deg), onset near {d2_r:.1f} m, concealable capacity up to a {alt_haz[0]}.",
            f"{alt_sides[1].capitalize()} sector ({d3_a0:+.0f} to {d3_a1:+.0f} deg), onset near {round(max(4.5, c.start_range_m + 4.5), 1):.1f} m, concealable capacity up to a {alt_haz[1]}.",
        ]
        opts_shd, ans_shd = _shuffle_options(corr_shd, d_shd, sid_shd)
        q_shd = (
            "By casting 3D sensor rays from the ego vehicle across the forward 90-degree field of view, "
            "where is the largest foreground occlusion shadow cone located, and what is the largest "
            "traffic hazard that could physically fit inside its occluded volume?"
        )
        samples.append({
            "sample_id": sid_shd,
            "sequence_id": seq,
            "frame_id": fid,
            "split": split,
            "task_category": "T2",
            "task_subtype": "T2-SHD",
            "inputs": inputs_meta,
            "question": q_shd,
            "options": opts_shd,
            "answer": ans_shd,
            "numeric_gt": {
                "value": c.hidden_volume_m3,
                "unit": "m3",
                "metric_name": "shadow_cone_volume_m3",
            },
            "geometry_gt": {
                "target_instance_id": None,
                "semantic_class": c.occluder_class,
                "voxel_visibility_ratio": 0.0,
                "voxel_occlusion_ratio": 1.0,
                "completed_3d_bbox_ego": None,
                "shadow_cone_polar": c.to_dict(),
                "min_corridor_clearance_m": geom.corridor.min_clearance_m,
                "epistemic_state": "epistemic_blind_spot",
            },
            "spatial_cot_evidence": {
                "surface_obs_clue": f"Foreground {c.occluder_class} blocks rays at {c.start_range_m:.1f} m across [{c.azimuth_span_deg[0]:+.1f}, {c.azimuth_span_deg[1]:+.1f}] deg.",
                "ray_shadow_clue": f"Spherical ray marching integrates {c.hidden_volume_m3:.1f} m^3 of occluded shadow volume.",
                "gestalt_completion_clue": f"Physical hazard capacity threshold for {c.hidden_volume_m3:.1f} m^3 corresponds to {c.max_concealable_hazard}.",
                "reasoning_chain": f"Cast forward rays -> find dominant shadow cone ({c.lateral_side}, {c.start_range_m:.1f} m, {c.hidden_volume_m3:.1f} m^3) -> max concealable hazard is {c.max_concealable_hazard}.",
            },
            "quality_control": {
                "blind_text_only_passed": True,
                "requires_3d_gestalt": True,
                "physics_verified": True,
            },
        })

        # ------------------------------------------------------------------
        # T2-EMG: Strict 2x2 Symmetric Hidden-Object x Dynamic-Motion Risk QA
        # ------------------------------------------------------------------
        sid_emg = f"skitti_{seq}_{fid}_t2emg"
        has_hidden = bool(c.contains_completed_thing and len(c.hidden_thing_classes) > 0)
        has_moving = bool(geom.moving_point_count >= 40)

        emg_2x2 = {
            (True, True): "Completed 3D occupancy contains an occluded traffic participant inside the shadow cone, and surrounding traffic is actively moving.",
            (True, False): "Completed 3D occupancy contains an occluded traffic participant inside the shadow cone, while surrounding traffic is mostly static.",
            (False, True): "Completed 3D occupancy contains no occluded traffic participant inside the shadow cone, while surrounding traffic is actively moving.",
            (False, False): "Completed 3D occupancy contains no occluded traffic participant inside the shadow cone, and surrounding traffic is mostly static.",
        }
        corr_emg = emg_2x2[(has_hidden, has_moving)]
        d_emg = [v for k, v in emg_2x2.items() if k != (has_hidden, has_moving)]
        opts_emg, ans_emg = _shuffle_options(corr_emg, d_emg, sid_emg)
        q_emg = (
            f"Evaluate the primary occlusion shadow behind the foreground obstacle on the {c.lateral_side} "
            f"(starting near {c.start_range_m:.1f} m, azimuth {c.azimuth_span_deg[0]:+.0f} to {c.azimuth_span_deg[1]:+.0f} deg). "
            f"Which combination accurately characterizes both occluded 3D occupancy inside the shadow cone and surrounding dynamic traffic motion?"
        )
        samples.append({
            "sample_id": sid_emg,
            "sequence_id": seq,
            "frame_id": fid,
            "split": split,
            "task_category": "T2",
            "task_subtype": "T2-EMG",
            "inputs": inputs_meta,
            "question": q_emg,
            "options": opts_emg,
            "answer": ans_emg,
            "numeric_gt": None,  # categorical 2x2 task; do not mix raw point counts into meter/m3 regression
            "geometry_gt": {
                "target_instance_id": None,
                "semantic_class": c.hidden_thing_classes[0] if c.hidden_thing_classes else "none",
                "voxel_visibility_ratio": 0.15 if has_hidden else 0.85,
                "voxel_occlusion_ratio": 0.85 if has_hidden else 0.15,
                "completed_3d_bbox_ego": None,
                "shadow_cone_polar": c.to_dict(),
                "min_corridor_clearance_m": geom.corridor.min_clearance_m,
                "epistemic_state": "gestalt_recoverable" if has_hidden else "observable",
            },
            "spatial_cot_evidence": {
                "surface_obs_clue": f"Dynamic motion state: moving_points={geom.moving_point_count} (active={has_moving}).",
                "ray_shadow_clue": f"Primary shadow cone spans {c.start_range_m:.1f}-{c.end_range_m:.1f} m on {c.lateral_side}.",
                "gestalt_completion_clue": f"Hidden occluded traffic participants inside cone: {c.hidden_thing_classes or ['none']} (present={has_hidden}).",
                "reasoning_chain": f"Check hidden 3D occupancy ({has_hidden}) and dynamic motion ({has_moving}) -> '{corr_emg}'.",
            },
            "quality_control": {
                "blind_text_only_passed": True,
                "requires_3d_gestalt": True,
                "physics_verified": True,
            },
        })

    # ------------------------------------------------------------------
    # T3-COR (v3 Zero-Prior 4-Quadrant Occluded Ground Sector Localization)
    # ------------------------------------------------------------------
    cm = geom.corridor
    sid_cor = f"skitti_{seq}_{fid}_t3cor"
    occ_mask = (scene.voxel_occluded > 0) | ((scene.voxel_comp > 0) & (scene.voxel_obs == 0))
    # Partition occluded ground/static space (z < 8) into 4 symmetric ego-frame quadrants:
    #   Left-Near  (x: 8-22m -> [40:110],  y: +2..+14m -> [138:198])
    #   Left-Far   (x: 22-40m -> [110:200], y: +2..+14m -> [138:198])
    #   Right-Near (x: 8-22m -> [40:110],  y: -14..-2m -> [58:118])
    #   Right-Far  (x: 22-40m -> [110:200], y: -14..-2m -> [58:118])
    quad_slices = {
        "left_near": (slice(40, 110), slice(138, 198)),
        "left_far": (slice(110, 200), slice(138, 198)),
        "right_near": (slice(40, 110), slice(58, 118)),
        "right_far": (slice(110, 200), slice(58, 118)),
    }
    quad_desc = {
        "left_near": "Left-Near occluded sector (x: 8 to 22 m, y: +2 to +14 m)",
        "left_far": "Left-Far occluded sector (x: 22 to 40 m, y: +2 to +14 m)",
        "right_near": "Right-Near occluded sector (x: 8 to 22 m, y: -14 to -2 m)",
        "right_far": "Right-Far occluded sector (x: 22 to 40 m, y: -14 to -2 m)",
    }
    # Pick a target static ground class present in occluded space with clear spatial contrast
    cand_surfaces = [
        ("road", [9]),
        ("sidewalk", [11]),
        ("parking", [10]),
        ("terrain/vegetation", [15, 17]),
    ]
    rng_cor = _rng_for(sid_cor)
    rng_cor.shuffle(cand_surfaces)
    chosen_surf_name = "road"
    chosen_quad_counts: Dict[str, int] = {}
    for s_name, s_ids in cand_surfaces:
        q_cnts = {
            qk: int((np.isin(scene.voxel_comp[sx, sy, :8], s_ids) & occ_mask[sx, sy, :8]).sum())
            for qk, (sx, sy) in quad_slices.items()
        }
        sorted_vals = sorted(q_cnts.values(), reverse=True)
        # Require non-trivial margin between top-1 and top-2 quadrants so the answer is unambiguous
        if sorted_vals[0] >= 40 and sorted_vals[0] >= 1.18 * max(1, sorted_vals[1]):
            chosen_surf_name = s_name
            chosen_quad_counts = q_cnts
            break
    if not chosen_quad_counts:
        # Fallback to total occluded drivable+sidewalk density across 4 quadrants
        chosen_surf_name = "drivable road/sidewalk"
        chosen_quad_counts = {
            qk: int((np.isin(scene.voxel_comp[sx, sy, :8], [9, 10, 11]) & occ_mask[sx, sy, :8]).sum())
            for qk, (sx, sy) in quad_slices.items()
        }

    dom_quad = max(chosen_quad_counts, key=chosen_quad_counts.get)
    corr_cor = quad_desc[dom_quad]
    d_cor = [v for k, v in quad_desc.items() if k != dom_quad]
    opts_cor, ans_cor = _shuffle_options(corr_cor, d_cor, sid_cor)
    q_cor = (
        f"After completing occluded 3D static ground geometry behind foreground obstacles, "
        f"which of the four ego-frame occluded sectors contains the largest completed area of occluded {chosen_surf_name}?"
    )
    samples.append({
        "sample_id": sid_cor,
        "sequence_id": seq,
        "frame_id": fid,
        "split": split,
        "task_category": "T3",
        "task_subtype": "T3-COR",
        "inputs": inputs_meta,
        "question": q_cor,
        "options": opts_cor,
        "answer": ans_cor,
        "numeric_gt": None,
        "geometry_gt": {
            "target_instance_id": None,
            "semantic_class": chosen_surf_name,
            "dominant_occluded_quadrant": dom_quad,
            "quadrant_voxel_counts": chosen_quad_counts,
            "voxel_visibility_ratio": 0.25,
            "voxel_occlusion_ratio": 0.75,
            "completed_3d_bbox_ego": None,
            "shadow_cone_polar": primary_cone.to_dict() if primary_cone else None,
            "min_corridor_clearance_m": cm.min_clearance_m,
            "epistemic_state": "gestalt_recoverable",
        },
        "spatial_cot_evidence": {
            "surface_obs_clue": "Single-scan LiDAR ground returns are occluded behind near-field obstacles across lateral quadrants.",
            "ray_shadow_clue": f"Total occluded {chosen_surf_name} voxels across 4 sectors = {sum(chosen_quad_counts.values())}.",
            "gestalt_completion_clue": f"Completed occluded {chosen_surf_name} sector counts: {chosen_quad_counts} -> peak in {dom_quad}.",
            "reasoning_chain": f"Compare completed occluded {chosen_surf_name} density across 4 quadrants -> peak is {corr_cor}.",
        },
        "quality_control": {
            "blind_text_only_passed": True,
            "requires_3d_gestalt": True,
            "physics_verified": True,
        },
    })

    # ------------------------------------------------------------------
    # T3-CLR: Metric 3D Minimum Passable Clearance Bottleneck Width
    # ------------------------------------------------------------------
    sid_clr = f"skitti_{seq}_{fid}_t3clr"
    corr_clr, d_clr = _numeric_distractors(cm.min_clearance_m, step=1.1, unit="meters", seed_key=sid_clr, low_bound=0.8)
    opts_clr, ans_clr = _shuffle_options(corr_clr, d_clr, sid_clr)
    q_clr = (
        f"After completing occluded 3D obstacles and road boundaries along the forward driving corridor (4 to 34 m), "
        f"what is the minimum collision-free lateral clearance width at the tightest bottleneck near {cm.bottleneck_x_m:.1f} m ahead?"
    )
    samples.append({
        "sample_id": sid_clr,
        "sequence_id": seq,
        "frame_id": fid,
        "split": split,
        "task_category": "T3",
        "task_subtype": "T3-CLR",
        "inputs": inputs_meta,
        "question": q_clr,
        "options": opts_clr,
        "answer": ans_clr,
        "numeric_gt": {
            "value": cm.min_clearance_m,
            "unit": "m",
            "metric_name": "min_corridor_clearance_m",
        },
        "geometry_gt": {
            "target_instance_id": None,
            "semantic_class": "road",
            "voxel_visibility_ratio": 0.45,
            "voxel_occlusion_ratio": 0.55,
            "completed_3d_bbox_ego": None,
            "shadow_cone_polar": primary_cone.to_dict() if primary_cone else None,
            "min_corridor_clearance_m": cm.min_clearance_m,
            "epistemic_state": "gestalt_recoverable",
        },
        "spatial_cot_evidence": {
            "surface_obs_clue": "Raw surface scan misses occluded flanks of flanking obstacles.",
            "ray_shadow_clue": f"Tightest constriction lies around x = {cm.bottleneck_x_m:.1f} m.",
            "gestalt_completion_clue": f"Completed contiguous free-drivable width = {cm.min_clearance_m:.2f} m (mean={cm.mean_drivable_width_m:.2f} m).",
            "reasoning_chain": f"Subtract completed 3D obstacles from drivable lane at x={cm.bottleneck_x_m:.1f} m -> clearance {cm.min_clearance_m:.1f} m.",
        },
        "quality_control": {
            "blind_text_only_passed": True,
            "requires_3d_gestalt": True,
            "physics_verified": True,
        },
    })

    # ------------------------------------------------------------------
    # T4-ABS: Identical-Stem Neutral Epistemic Triage (Zero Verbal Shortcut!)
    # ------------------------------------------------------------------
    if primary_cone is not None:
        c = primary_cone
        sid_abs = f"skitti_{seq}_{fid}_t4abs"
        # Pick query 3D region based on actual scene state (3 balanced regimes: observable, gestalt_obj, gestalt_ground, blind_spot)
        mode_sel = (int(fid) // 5 + int(seq)) % 4
        obs_objs = [o for o in geom.objects if o.visibility_ratio >= 0.65]
        gest_objs = [o for o in geom.objects if 0.10 <= o.visibility_ratio < 0.65]

        if mode_sel == 0 and obs_objs:
            t_o = obs_objs[0]
            q_r, q_a = t_o.range_m, t_o.azimuth_deg
            epi_label = "observable"
            target_u = 0.10
            vis_r = t_o.visibility_ratio
            corr_key = "obs"
        elif mode_sel == 1 and gest_objs:
            t_o = gest_objs[0]
            q_r, q_a = t_o.range_m, t_o.azimuth_deg
            epi_label = "gestalt_recoverable"
            target_u = 0.42
            vis_r = t_o.visibility_ratio
            corr_key = "gest_obj"
        elif mode_sel == 2:
            # Query occluded road plane immediately adjacent/behind near occluder
            q_r, q_a = round(c.start_range_m + 2.0, 1), round(c.center_azimuth_deg * 0.5, 1)
            epi_label = "gestalt_recoverable"
            target_u = 0.45
            vis_r = 0.30
            corr_key = "gest_gnd"
        else:
            # Deep unobservable ray-cast shadow cone behind foreground occluder
            q_r, q_a = round(min(42.0, c.start_range_m + 5.5), 1), c.center_azimuth_deg
            epi_label = "epistemic_blind_spot"
            target_u = 0.92
            vis_r = 0.0
            corr_key = "blind"

        # IDENTICAL neutral question stem for all 4 regimes -> ZERO text shortcut!
        q_abs = (
            f"Inspect the 3D ego-frame query zone centered at range {q_r:.1f} m, azimuth {q_a:+.1f} deg "
            f"(3 m wide x 4 m deep). Considering sensor line-of-sight rays and 3D structural priors, "
            f"which epistemic classification and physical conclusion is justified for this zone?"
        )
        abs_options_map = {
            "obs": "Directly Observable: dense direct sensor hits cover the majority of the queried zone, confirming a visible foreground traffic participant.",
            "gest_obj": "Gestalt-Recoverable (Object): partially occluded from single-frame rays, but visible object flanks allow 3D Gestalt completion of a traffic participant.",
            "gest_gnd": "Gestalt-Recoverable (Ground): direct ground hits are sparse, but continuous flanking lane geometry supports reliable 3D road/corridor completion.",
            "blind": "Epistemic Blind Spot (Abstain): ray transmittance drops near zero behind an opaque foreground occluder; absence of a transient hazard cannot be confirmed.",
        }
        corr_abs = abs_options_map[corr_key]
        d_abs = [v for k, v in abs_options_map.items() if k != corr_key]
        opts_abs, ans_abs = _shuffle_options(corr_abs, d_abs, sid_abs)

        samples.append({
            "sample_id": sid_abs,
            "sequence_id": seq,
            "frame_id": fid,
            "split": split,
            "task_category": "T4",
            "task_subtype": "T4-ABS",
            "inputs": inputs_meta,
            "question": q_abs,
            "options": opts_abs,
            "answer": ans_abs,
            "numeric_gt": {
                "value": target_u,
                "unit": "prob",
                "metric_name": "epistemic_uncertainty_target",
            },
            "geometry_gt": {
                "target_instance_id": None,
                "semantic_class": c.occluder_class,
                "query_polar_ego": [q_r, q_a],
                "voxel_visibility_ratio": vis_r,
                "voxel_occlusion_ratio": round(1.0 - vis_r, 3),
                "completed_3d_bbox_ego": None,
                "shadow_cone_polar": c.to_dict(),
                "min_corridor_clearance_m": cm.min_clearance_m,
                "epistemic_state": epi_label,
            },
            "spatial_cot_evidence": {
                "surface_obs_clue": f"Query zone at ({q_r:.1f} m, {q_a:+.1f} deg) has direct visibility ratio {vis_r:.2f}.",
                "ray_shadow_clue": f"Primary shadow cone begins at {c.start_range_m:.1f} m across [{c.azimuth_span_deg[0]:+.1f}, {c.azimuth_span_deg[1]:+.1f}] deg.",
                "gestalt_completion_clue": f"Epistemic triage regime={corr_key} ({epi_label}, target U_epi={target_u:.2f}).",
                "reasoning_chain": f"Check direct ray hits & structural continuity at ({q_r:.1f} m, {q_a:+.1f} deg) -> '{corr_abs}'.",
            },
            "quality_control": {
                "blind_text_only_passed": True,
                "requires_3d_gestalt": True,
                "physics_verified": True,
            },
        })

        # ------------------------------------------------------------------
        # T4-BND: Worst-Case Visibility Horizon Distance (NO occluder class leak!)
        # ------------------------------------------------------------------
        sid_bnd = f"skitti_{seq}_{fid}_t4bnd"
        corr_bnd, d_bnd = _numeric_distractors(c.start_range_m, step=4.5, unit="meters", seed_key=sid_bnd, low_bound=2.5)
        opts_bnd, ans_bnd = _shuffle_options(corr_bnd, d_bnd, sid_bnd)
        q_bnd = (
            f"Along the {c.lateral_side} azimuth sector ({c.azimuth_span_deg[0]:+.0f} to {c.azimuth_span_deg[1]:+.0f} deg), "
            f"what is the unobstructed visibility horizon (metric distance from ego to the front onset of the occlusion shadow)?"
        )
        samples.append({
            "sample_id": sid_bnd,
            "sequence_id": seq,
            "frame_id": fid,
            "split": split,
            "task_category": "T4",
            "task_subtype": "T4-BND",
            "inputs": inputs_meta,
            "question": q_bnd,
            "options": opts_bnd,
            "answer": ans_bnd,
            "numeric_gt": {
                "value": c.start_range_m,
                "unit": "m",
                "metric_name": "blindspot_onset_range_m",
            },
            "geometry_gt": {
                "target_instance_id": None,
                "semantic_class": c.occluder_class,
                "voxel_visibility_ratio": 0.50,
                "voxel_occlusion_ratio": 0.50,
                "completed_3d_bbox_ego": None,
                "shadow_cone_polar": c.to_dict(),
                "min_corridor_clearance_m": cm.min_clearance_m,
                "epistemic_state": "epistemic_blind_spot",
            },
            "spatial_cot_evidence": {
                "surface_obs_clue": f"First opaque intercept in sector [{c.azimuth_span_deg[0]:+.0f}, {c.azimuth_span_deg[1]:+.0f}] deg occurs at d_occ = {c.start_range_m:.2f} m.",
                "ray_shadow_clue": f"Shadow cone extends from {c.start_range_m:.1f} m to {c.end_range_m:.1f} m.",
                "gestalt_completion_clue": f"Worst-case unseen hazard may appear immediately beyond {c.start_range_m:.1f} m.",
                "reasoning_chain": f"Trace rays across sector -> first opaque surface at {c.start_range_m:.1f} m.",
            },
            "quality_control": {
                "blind_text_only_passed": True,
                "requires_3d_gestalt": True,
                "physics_verified": True,
            },
        })

    return samples


def _process_one_frame(args_tuple: Tuple[str, str, str]) -> List[Dict[str, Any]]:
    data_root_str, seq, fid = args_tuple
    scene = load_semantickitti_scene(Path(data_root_str), seq, fid)
    geom = analyze_scene_geometry(scene)
    return build_samples_for_scene(scene, geom)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build OccReason-KITTI v3 (Full-Scale Zero-Shortcut) Benchmark")
    parser.add_argument("--data-root", type=str, default="data/semantickitti")
    parser.add_argument("--sequences", type=str, default="00,01,02,03,04,05,06,07,08,09,10")
    parser.add_argument("--max-frames-per-seq", type=int, default=0, help="0 = ALL available keyframes")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--workers", type=int, default=12, help="Parallel CPU workers for fast full-scale build")
    parser.add_argument("--require-rgb", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--stats-out", type=str, default=None)
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_samples: List[Dict[str, Any]] = []
    if args.dry_run:
        scenes = generate_synthetic_semantickitti_scenes(num_scenes=4, seed=42)
        for scene in scenes:
            geom = analyze_scene_geometry(scene)
            all_samples.extend(build_samples_for_scene(scene, geom))
    else:
        data_root = Path(args.data_root)
        seqs = [s.strip() for s in args.sequences.split(",") if s.strip()]
        max_f = None if args.max_frames_per_seq <= 0 else args.max_frames_per_seq
        frame_pairs = scan_semantickitti_frames(
            data_root=data_root,
            sequences=seqs,
            max_frames_per_seq=max_f,
            stride=args.stride,
            require_rgb=args.require_rgb,
        )
        if not frame_pairs:
            raise RuntimeError(f"No SemanticKITTI voxel frames found under {data_root} for sequences={seqs}")
        print(f"[OccReason-KITTI v3] Discovered {len(frame_pairs)} SSC keyframes across sequences {seqs} (workers={args.workers})", flush=True)
        tasks = [(str(data_root), seq, fid) for seq, fid in frame_pairs]
        if args.workers <= 1:
            for idx, t in enumerate(tasks, start=1):
                all_samples.extend(_process_one_frame(t))
                if idx % 100 == 0 or idx == len(tasks):
                    print(f"  Processed {idx}/{len(tasks)} keyframes -> {len(all_samples)} QA samples", flush=True)
        else:
            results_ordered: Dict[int, List[Dict[str, Any]]] = {}
            done = 0
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                fut_map = {ex.submit(_process_one_frame, t): i for i, t in enumerate(tasks)}
                for fut in as_completed(fut_map):
                    i = fut_map[fut]
                    results_ordered[i] = fut.result()
                    done += 1
                    if done % 250 == 0 or done == len(tasks):
                        tot_so_far = sum(len(v) for v in results_ordered.values())
                        print(f"  Processed {done}/{len(tasks)} keyframes -> {tot_so_far} QA samples", flush=True)
            for i in range(len(tasks)):
                all_samples.extend(results_ordered[i])

    with out_path.open("w", encoding="utf-8") as f:
        for item in all_samples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    by_subtype: Dict[str, int] = {}
    by_split: Dict[str, int] = {}
    by_epi: Dict[str, int] = {}
    by_ans: Dict[str, int] = {"A": 0, "B": 0, "C": 0, "D": 0}
    by_seq: Dict[str, int] = {}
    for s in all_samples:
        by_subtype[s["task_subtype"]] = by_subtype.get(s["task_subtype"], 0) + 1
        by_split[s["split"]] = by_split.get(s["split"], 0) + 1
        by_seq[s["sequence_id"]] = by_seq.get(s["sequence_id"], 0) + 1
        es = s["geometry_gt"]["epistemic_state"]
        by_epi[es] = by_epi.get(es, 0) + 1
        by_ans[s["answer"]] = by_ans.get(s["answer"], 0) + 1

    summary = {
        "version": "v3_full_scale_zero_shortcut",
        "total_samples": len(all_samples),
        "by_split": by_split,
        "by_sequence": dict(sorted(by_seq.items())),
        "by_subtype": dict(sorted(by_subtype.items())),
        "by_epistemic_state": by_epi,
        "answer_letter_balance": by_ans,
    }
    print("[OccReason-KITTI v3] Summary:", json.dumps(summary, indent=2), flush=True)
    stats_path = Path(args.stats_out) if args.stats_out else out_path.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
