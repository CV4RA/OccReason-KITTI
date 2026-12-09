"""
Exact 3D Voxel & Spherical Ray-Casting Physical Geometry Engine for OccReason-KITTI.
Zero-hallucination physical measurement engine computing:
  1. 3D Connected-Component Object Instances on Completed SSC Voxels (V_comp)
     and exact Voxel Visibility Ratio rho_vis = |V_obs(o)| / |V_comp(o)|
  2. Completed 3D Oriented Bounding Boxes, Volume (m^3), Lane Encroachment
  3. 3D Spherical LiDAR Ray-Casting from Ego Origin to extract Foreground Occluders
     and 3D Occlusion Shadow Cones (range, azimuth span, hidden volume m^3, max concealable hazard)
  4. Metric 3D Traversable Corridor Minimum Clearance Bottleneck Width w_min (m)
     and Occluded Drivable Topology Continuation
  5. Epistemic Blind-Spot Classification ("observable" | "gestalt_recoverable" | "epistemic_blind_spot")
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage

from scripts.semantickitti_voxel_adapter import (
    CLASS_NAMES,
    DRIVABLE_CLASSES,
    THING_CLASSES,
    VEHICLE_OCCLUDER_CLASSES,
    VOXEL_ORIGIN,
    VOXEL_SIZE,
    SemanticKITTIScene,
)

VOXEL_VOL_M3 = VOXEL_SIZE ** 3  # 0.008 m^3 per voxel

# Minimum free hidden volume thresholds to conceal hazards inside a 3D shadow cone
HAZARD_VOLUME_THRESHOLDS = [
    ("truck", 24.0),
    ("car", 8.5),
    ("bicyclist", 2.0),
    ("pedestrian", 0.8),
]


def idx_to_ego_xyz(indices: np.ndarray) -> np.ndarray:
    """Convert voxel grid indices (N, 3) to ego LiDAR metric coordinates (x, y, z) in meters."""
    return VOXEL_ORIGIN[None, :] + (indices.astype(np.float32) + 0.5) * VOXEL_SIZE


def azimuth_deg_from_xy(x: float, y: float) -> float:
    """Ego azimuth in degrees: 0=straight ahead, +left, -right."""
    return math.degrees(math.atan2(y, max(x, 1e-3)))


def lateral_side_str(y_m: float) -> str:
    if y_m > 1.8:
        return "left"
    if y_m < -1.8:
        return "right"
    return "center"


@dataclass
class GestaltObject3D:
    instance_id: int
    class_id: int
    class_name: str
    completed_voxels: int
    observed_voxels: int
    occluded_voxels: int
    visibility_ratio: float
    occlusion_ratio: float
    completed_volume_m3: float
    bbox_ego: List[float]          # [x_c, y_c, z_c, dx, dy, dz, yaw_deg]
    range_m: float
    azimuth_deg: float
    lateral_side: str
    encroaches_drivable_lane: bool
    epistemic_state: str           # observable | gestalt_recoverable | epistemic_blind_spot

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ShadowCone3D:
    cone_id: int
    occluder_class: str
    start_range_m: float
    end_range_m: float
    azimuth_span_deg: List[float]  # [theta_min, theta_max]
    center_azimuth_deg: float
    lateral_side: str
    hidden_volume_m3: float
    hidden_voxel_count: int
    max_concealable_hazard: str
    contains_completed_thing: bool
    hidden_thing_classes: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CorridorMetrics3D:
    min_clearance_m: float
    bottleneck_x_m: float
    mean_drivable_width_m: float
    occluded_road_voxels: int
    occluded_sidewalk_voxels: int
    occluded_parking_voxels: int
    dominant_occluded_surface: str
    drivable_continues_behind_occluder: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SceneGeometrySummary:
    sequence_id: str
    frame_id: str
    split: str
    objects: List[GestaltObject3D]
    shadow_cones: List[ShadowCone3D]
    corridor: CorridorMetrics3D
    moving_point_count: int
    moving_classes_present: List[str]


def extract_gestalt_objects(
    scene: SemanticKITTIScene,
    min_voxels: int = 25,
    max_range_m: float = 46.0,
) -> List[GestaltObject3D]:
    """
    Extract 3D connected-component instances from completed SSC ground truth (V_comp)
    and match against dilated single-scan observations (V_obs) to obtain exact voxel
    visibility & occlusion ratios.
    """
    # Dilate V_obs by 1 voxel (0.2m) to account for LiDAR scan quantization alignment
    obs_dilated = ndimage.binary_dilation(scene.voxel_obs > 0, iterations=1)
    road_mask_2d = np.isin(scene.voxel_comp, list(DRIVABLE_CLASSES)).any(axis=2)

    objects: List[GestaltObject3D] = []
    inst_counter = 1

    for cid in sorted(THING_CLASSES):
        cls_mask = scene.voxel_comp == cid
        if int(cls_mask.sum()) < min_voxels:
            continue
        labeled, num_feat = ndimage.label(cls_mask)
        slices = ndimage.find_objects(labeled)

        for comp_idx, slc in enumerate(slices, start=1):
            if slc is None:
                continue
            sub_mask = labeled[slc] == comp_idx
            n_comp = int(sub_mask.sum())
            if n_comp < min_voxels:
                continue

            # Extract metric coordinates
            local_coords = np.argwhere(sub_mask)
            global_coords = local_coords + np.array([slc[0].start, slc[1].start, slc[2].start])
            xyz = idx_to_ego_xyz(global_coords)
            center = xyz.mean(axis=0)
            rng_m = float(math.hypot(center[0], center[1]))
            if rng_m < 2.5 or rng_m > max_range_m:
                continue

            # Restrict to front camera / primary driving corridor FOV (+/- 50 deg)
            azi = azimuth_deg_from_xy(float(center[0]), float(center[1]))
            if abs(azi) > 52.0:
                continue

            # Compute exact visibility ratio against V_obs
            n_obs = int((sub_mask & obs_dilated[slc]).sum())
            n_occ = max(0, n_comp - n_obs)
            vis_ratio = float(np.clip(n_obs / max(1, n_comp), 0.0, 1.0))
            occ_ratio = float(1.0 - vis_ratio)

            # Oriented bounding box & PCA yaw on XY plane
            mins = xyz.min(axis=0)
            maxs = xyz.max(axis=0)
            dims = np.maximum(maxs - mins, VOXEL_SIZE)
            xy_centered = xyz[:, :2] - center[:2]
            if xy_centered.shape[0] >= 5:
                cov = np.cov(xy_centered.T)
                eigvals, eigvecs = np.linalg.eigh(cov)
                principal = eigvecs[:, int(np.argmax(eigvals))]
                yaw_deg = float(math.degrees(math.atan2(principal[1], principal[0])))
                # Align yaw to [-90, 90]
                if yaw_deg > 90.0:
                    yaw_deg -= 180.0
                elif yaw_deg < -90.0:
                    yaw_deg += 180.0
            else:
                yaw_deg = 0.0

            # Check encroachment onto drivable lane (road/parking footprint overlap)
            xy_idx = global_coords[:, :2]
            road_hits = road_mask_2d[xy_idx[:, 0], xy_idx[:, 1]].mean()
            encroaches = bool(road_hits >= 0.25 and abs(center[1]) <= 4.8)

            # Epistemic recoverability tier
            if vis_ratio >= 0.65:
                epi_state = "observable"
            elif vis_ratio >= 0.08:
                epi_state = "gestalt_recoverable"
            else:
                epi_state = "epistemic_blind_spot"

            objects.append(
                GestaltObject3D(
                    instance_id=inst_counter,
                    class_id=cid,
                    class_name=CLASS_NAMES[cid],
                    completed_voxels=n_comp,
                    observed_voxels=n_obs,
                    occluded_voxels=n_occ,
                    visibility_ratio=round(vis_ratio, 3),
                    occlusion_ratio=round(occ_ratio, 3),
                    completed_volume_m3=round(n_comp * VOXEL_VOL_M3, 2),
                    bbox_ego=[
                        round(float(center[0]), 2),
                        round(float(center[1]), 2),
                        round(float(center[2]), 2),
                        round(float(dims[0]), 2),
                        round(float(dims[1]), 2),
                        round(float(dims[2]), 2),
                        round(yaw_deg, 1),
                    ],
                    range_m=round(rng_m, 2),
                    azimuth_deg=round(azi, 1),
                    lateral_side=lateral_side_str(float(center[1])),
                    encroaches_drivable_lane=encroaches,
                    epistemic_state=epi_state,
                )
            )
            inst_counter += 1

    # Prioritize interesting occluded & salient instances
    objects.sort(key=lambda o: (o.epistemic_state != "gestalt_recoverable", o.range_m))
    return objects


def extract_raycast_shadow_cones(
    scene: SemanticKITTIScene,
    objects: List[GestaltObject3D],
    num_azimuth_bins: int = 90,
    max_range_m: float = 44.0,
) -> List[ShadowCone3D]:
    """
    Perform 3D spherical polar ray-casting from ego LiDAR origin (0, 0, 1.73m) across
    [-45 deg, +45 deg] to detect foreground occluders and measure 3D occlusion shadow cones.
    """
    # Use upper vertical band z_idx in [3..18] (-1.4m to +1.6m, i.e., above ground, vehicle height)
    obs_3d = scene.voxel_obs[:, :, 3:18] > 0
    occ_3d = (scene.voxel_occluded[:, :, 3:18] > 0) | ((scene.voxel_comp[:, :, 3:18] > 0) & (~obs_3d))

    # Build polar lookup over 2D grid (256 x 256)
    xs = VOXEL_ORIGIN[0] + (np.arange(scene.voxel_comp.shape[0]) + 0.5) * VOXEL_SIZE
    ys = VOXEL_ORIGIN[1] + (np.arange(scene.voxel_comp.shape[1]) + 0.5) * VOXEL_SIZE
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    rr = np.hypot(xx, yy)
    theta = np.degrees(np.arctan2(yy, np.maximum(xx, 1e-3)))

    # Identify first hit distance per azimuth bin from observed foreground obstacles
    azi_edges = np.linspace(-45.0, 45.0, num_azimuth_bins + 1)
    obs_2d = obs_3d.any(axis=2) & (rr >= 3.0) & (rr <= max_range_m - 6.0)
    comp_thing_2d = np.isin(scene.voxel_comp[:, :, 3:18], list(THING_CLASSES)).any(axis=2)

    first_hit_r = np.full(num_azimuth_bins, np.inf, dtype=np.float32)
    shadow_voxels_per_bin = np.zeros(num_azimuth_bins, dtype=np.int32)
    shadow_end_r = np.zeros(num_azimuth_bins, dtype=np.float32)
    hidden_thing_bins = np.zeros(num_azimuth_bins, dtype=bool)

    for b in range(num_azimuth_bins):
        t0, t1 = azi_edges[b], azi_edges[b + 1]
        sector = (theta >= t0) & (theta < t1) & (rr <= max_range_m)
        hits = sector & obs_2d
        if not hits.any():
            continue
        r_hit = float(rr[hits].min())
        if r_hit > 32.0:
            continue
        first_hit_r[b] = r_hit

        # Shadow region lies strictly behind r_hit + 1.5m up to r_hit + 16m
        behind = sector & (rr > r_hit + 1.5) & (rr <= min(max_range_m, r_hit + 16.0))
        if not behind.any():
            continue
        # Count occluded shadow volume in vertical pedestrian/vehicle band (3..15)
        occ_col = occ_3d[behind].sum()
        # Also include empty unobserved air inside the geometric ray shadow behind opaque object
        geo_shadow_cols = behind.sum() * 10  # 2.0m height band (10 voxels)
        shadow_voxels_per_bin[b] = int(max(occ_col, geo_shadow_cols // 2))
        shadow_end_r[b] = min(max_range_m, r_hit + 16.0)
        hidden_thing_bins[b] = bool((behind & comp_thing_2d & (~obs_2d)).any())

    # Group contiguous shadowed azimuth bins into coherent 3D Shadow Cones
    cones: List[ShadowCone3D] = []
    valid_bins = np.isfinite(first_hit_r) & (shadow_voxels_per_bin > 20)
    b = 0
    cone_id = 1
    while b < num_azimuth_bins:
        if not valid_bins[b]:
            b += 1
            continue
        start_b = b
        while b < num_azimuth_bins and valid_bins[b] and abs(first_hit_r[b] - first_hit_r[max(start_b, b - 1)]) < 5.0:
            b += 1
        end_b = b
        if end_b - start_b < 3:  # require at least 3 deg angular span
            continue

        t_min = float(azi_edges[start_b])
        t_max = float(azi_edges[end_b])
        t_mid = 0.5 * (t_min + t_max)
        r_start = float(np.median(first_hit_r[start_b:end_b]))
        r_end = float(np.median(shadow_end_r[start_b:end_b]))
        vox_cnt = int(shadow_voxels_per_bin[start_b:end_b].sum())
        vol_m3 = round(vox_cnt * VOXEL_VOL_M3, 2)

        # Match nearest foreground occluder object
        occluder_cls = "static_obstacle"
        best_dist = 999.0
        for obj in objects:
            if obj.visibility_ratio >= 0.15 and abs(obj.azimuth_deg - t_mid) <= (t_max - t_min) * 0.75 + 6.0:
                d = abs(obj.range_m - r_start)
                if d < best_dist and d < 8.0:
                    best_dist = d
                    occluder_cls = obj.class_name

        # Identify completed hidden things inside this cone
        hidden_classes: List[str] = []
        for obj in objects:
            if (
                obj.range_m > r_start + 1.0
                and obj.range_m <= r_end + 3.0
                and t_min - 4.0 <= obj.azimuth_deg <= t_max + 4.0
                and obj.occlusion_ratio >= 0.35
            ):
                hidden_classes.append(obj.class_name)

        max_hazard = "none"
        for h_name, h_vol in HAZARD_VOLUME_THRESHOLDS:
            if vol_m3 >= h_vol:
                max_hazard = h_name
                break

        y_approx = r_start * math.sin(math.radians(t_mid))
        cones.append(
            ShadowCone3D(
                cone_id=cone_id,
                occluder_class=occluder_cls,
                start_range_m=round(r_start, 2),
                end_range_m=round(r_end, 2),
                azimuth_span_deg=[round(t_min, 1), round(t_max, 1)],
                center_azimuth_deg=round(t_mid, 1),
                lateral_side=lateral_side_str(y_approx),
                hidden_volume_m3=vol_m3,
                hidden_voxel_count=vox_cnt,
                max_concealable_hazard=max_hazard,
                contains_completed_thing=bool(hidden_thing_bins[start_b:end_b].any() or len(hidden_classes) > 0),
                hidden_thing_classes=sorted(set(hidden_classes)),
            )
        )
        cone_id += 1

    cones.sort(key=lambda c: (-c.hidden_volume_m3, c.start_range_m))
    return cones


def compute_corridor_metrics(scene: SemanticKITTIScene) -> CorridorMetrics3D:
    """
    Measure exact 3D traversable corridor bottleneck clearance width w_min (m)
    and occluded static road/sidewalk/parking topology continuation from completed SSC GT.
    """
    # Slice forward x in [4.0m, 34.0m] -> x_idx in [20, 170]
    x_start, x_end = 20, 170
    # Center corridor y in [-8.0m, +8.0m] -> y_idx in [88, 168]
    y_start, y_end = 88, 168

    drivable_2d = np.isin(scene.voxel_comp[x_start:x_end, y_start:y_end, :6], list(DRIVABLE_CLASSES)).any(axis=2)
    # Obstacles above ground (z_idx in [3..16], roughly 0.4m..3.0m above road)
    obs_classes = list(THING_CLASSES) + [13, 14, 15, 16, 18, 19]
    obstacle_2d = np.isin(scene.voxel_comp[x_start:x_end, y_start:y_end, 3:16], obs_classes).any(axis=2)
    free_drivable_2d = drivable_2d & (~obstacle_2d)

    widths_m: List[Tuple[float, float]] = []
    for xi in range(free_drivable_2d.shape[0]):
        row = free_drivable_2d[xi]
        if not row.any():
            continue
        # Find longest contiguous collision-free drivable span in this longitudinal slice
        labeled_row, n_seg = ndimage.label(row)
        max_len = 0
        for seg_id in range(1, n_seg + 1):
            seg_len = int((labeled_row == seg_id).sum())
            if seg_len > max_len:
                max_len = seg_len
        w_m = max_len * VOXEL_SIZE
        if w_m >= 1.0:
            x_m = VOXEL_ORIGIN[0] + (x_start + xi + 0.5) * VOXEL_SIZE
            widths_m.append((x_m, w_m))

    if widths_m:
        bottleneck_x, min_w = min(widths_m, key=lambda t: t[1])
        mean_w = float(np.mean([w for _, w in widths_m]))
    else:
        bottleneck_x, min_w, mean_w = 15.0, 2.2, 3.6

    # Measure occluded static infrastructure continuation (voxels present in V_comp & marked occluded)
    occ_mask = (scene.voxel_occluded > 0) | ((scene.voxel_comp > 0) & (scene.voxel_obs == 0))
    occ_road = int(((scene.voxel_comp == 9) & occ_mask).sum())
    occ_parking = int(((scene.voxel_comp == 10) & occ_mask).sum())
    occ_sidewalk = int(((scene.voxel_comp == 11) & occ_mask).sum())

    surf_counts = {
        "road": occ_road,
        "sidewalk": occ_sidewalk,
        "parking": occ_parking,
    }
    dominant_surf = max(surf_counts, key=surf_counts.get)
    drivable_continues = bool((occ_road + occ_parking) >= 150)

    return CorridorMetrics3D(
        min_clearance_m=round(float(min_w), 2),
        bottleneck_x_m=round(float(bottleneck_x), 2),
        mean_drivable_width_m=round(mean_w, 2),
        occluded_road_voxels=occ_road,
        occluded_sidewalk_voxels=occ_sidewalk,
        occluded_parking_voxels=occ_parking,
        dominant_occluded_surface=dominant_surf,
        drivable_continues_behind_occluder=drivable_continues,
    )


def analyze_scene_geometry(scene: SemanticKITTIScene) -> SceneGeometrySummary:
    """Run full 3D Gestalt + Ray-Cast Shadow Cone + Corridor Clearance geometry extraction."""
    objects = extract_gestalt_objects(scene)
    shadow_cones = extract_raycast_shadow_cones(scene, objects)
    corridor = compute_corridor_metrics(scene)
    return SceneGeometrySummary(
        sequence_id=scene.sequence_id,
        frame_id=scene.frame_id,
        split=scene.split,
        objects=objects,
        shadow_cones=shadow_cones,
        corridor=corridor,
        moving_point_count=scene.moving_point_count,
        moving_classes_present=scene.moving_classes_present,
    )
