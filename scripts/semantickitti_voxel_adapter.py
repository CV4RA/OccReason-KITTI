"""
SemanticKITTI Voxel, LiDAR, Calibration, and Pose Adapter.
Supports:
  1. Authentic SemanticKITTI bit-packed SSC voxels:
     - voxels/{frame}.bin      (single-scan input occupancy, packed uint8 -> 256x256x32)
     - voxels/{frame}.label    (completed 3D semantic ground truth, uint16 -> 256x256x32)
     - voxels/{frame}.occluded (occlusion mask, packed uint8 -> 256x256x32)
     - voxels/{frame}.invalid  (invalid/out-of-field mask, packed uint8 -> 256x256x32)
     - labels/{frame}.label    (per-point semantic + instance uint32, incl. moving 252-259)
     - velodyne/{frame}.bin    (raw 64-beam LiDAR scan float32 Nx4)
     - image_2/{frame}.png     (front left RGB image)
     - calib.txt & poses.txt
  2. Deterministic Procedural 3D Driving Voxel Scene Generator for --dry-run testing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Standard SemanticKITTI SSC voxel grid parameters
VOXEL_SHAPE: Tuple[int, int, int] = (256, 256, 32)
VOXEL_ORIGIN = np.array([0.0, -25.6, -2.0], dtype=np.float32)  # [x_min, y_min, z_min] in LiDAR ego frame
VOXEL_SIZE: float = 0.2  # meters per voxel

# Standard SemanticKITTI learning map (raw label -> 19 SSC classes + 0 empty/unlabeled)
LEARNING_MAP: Dict[int, int] = {
    0: 0,    # unlabeled / empty
    1: 0,    # outlier
    10: 1,   # car
    11: 2,   # bicycle
    13: 5,   # bus -> other-vehicle
    15: 3,   # motorcycle
    16: 5,   # on-rails -> other-vehicle
    18: 4,   # truck
    20: 5,   # other-vehicle
    30: 6,   # person
    31: 7,   # bicyclist
    32: 8,   # motorcyclist
    40: 9,   # road
    44: 10,  # parking
    48: 11,  # sidewalk
    49: 12,  # other-ground
    50: 13,  # building
    51: 14,  # fence
    52: 0,   # other-structure
    60: 9,   # lane-marking -> road
    70: 15,  # vegetation
    71: 16,  # trunk
    72: 17,  # terrain
    80: 18,  # pole
    81: 19,  # traffic-sign
    99: 0,   # other-object
    252: 1,  # moving-car
    253: 7,  # moving-bicyclist
    254: 6,  # moving-person
    255: 8,  # moving-motorcyclist
    256: 5,  # moving-on-rails
    257: 5,  # moving-bus
    258: 4,  # moving-truck
    259: 5,  # moving-other-vehicle
}

CLASS_NAMES: Dict[int, str] = {
    0: "empty",
    1: "car",
    2: "bicycle",
    3: "motorcycle",
    4: "truck",
    5: "other-vehicle",
    6: "person",
    7: "bicyclist",
    8: "motorcyclist",
    9: "road",
    10: "parking",
    11: "sidewalk",
    12: "other-ground",
    13: "building",
    14: "fence",
    15: "vegetation",
    16: "trunk",
    17: "terrain",
    18: "pole",
    19: "traffic-sign",
}

THING_CLASSES = {1, 2, 3, 4, 5, 6, 7, 8}
VEHICLE_OCCLUDER_CLASSES = {1, 4, 5}
DRIVABLE_CLASSES = {9, 10}
STATIC_INFRA_CLASSES = {9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19}
MOVING_RAW_LABELS = {252, 253, 254, 255, 256, 257, 258, 259}

# Build fast vectorized lookup table for uint16 raw labels
_MAX_RAW = 65536
_LUT = np.zeros(_MAX_RAW, dtype=np.uint8)
for _k, _v in LEARNING_MAP.items():
    if _k < _MAX_RAW:
        _LUT[_k] = _v


def remap_labels(raw_labels: np.ndarray) -> np.ndarray:
    """Vectorized SemanticKITTI raw uint16 label -> 0..19 SSC class IDs."""
    return _LUT[raw_labels.astype(np.uint16)]


def unpack_bit_voxels(filepath: Path, shape: Tuple[int, int, int] = VOXEL_SHAPE) -> np.ndarray:
    """Unpack SemanticKITTI bit-compressed voxel binary (.bin / .occluded / .invalid)."""
    compressed = np.fromfile(str(filepath), dtype=np.uint8)
    unpacked = np.unpackbits(compressed)
    expected = int(np.prod(shape))
    if unpacked.size < expected:
        raise ValueError(f"Voxel file {filepath} has {unpacked.size} bits, expected {expected}")
    return unpacked[:expected].reshape(shape).astype(np.uint8)


def load_voxel_labels(filepath: Path, shape: Tuple[int, int, int] = VOXEL_SHAPE) -> Tuple[np.ndarray, np.ndarray]:
    """Load raw uint16 SSC voxel labels and return (mapped_0_19, raw_uint16)."""
    raw = np.fromfile(str(filepath), dtype=np.uint16).reshape(shape)
    mapped = remap_labels(raw)
    return mapped, raw


def load_calib(calib_path: Path) -> Dict[str, np.ndarray]:
    """Parse SemanticKITTI calib.txt (P0..P3, Tr)."""
    calib: Dict[str, np.ndarray] = {}
    if not calib_path.exists():
        return calib
    with calib_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            key, val = line.split(":", 1)
            mat = np.fromstring(val.strip(), sep=" ", dtype=np.float32)
            if mat.size == 12:
                mat = mat.reshape(3, 4)
            calib[key.strip()] = mat
    return calib


def load_poses(poses_path: Path) -> List[np.ndarray]:
    """Parse KITTI poses.txt into list of 4x4 SE(3) matrices."""
    poses: List[np.ndarray] = []
    if not poses_path.exists():
        return poses
    with poses_path.open("r", encoding="utf-8") as f:
        for line in f:
            vals = np.fromstring(line.strip(), sep=" ", dtype=np.float64)
            if vals.size == 12:
                mat = np.eye(4, dtype=np.float64)
                mat[:3, :4] = vals.reshape(3, 4)
                poses.append(mat)
    return poses


@dataclass
class SemanticKITTIScene:
    sequence_id: str
    frame_id: str
    split: str
    voxel_obs: np.ndarray            # (256, 256, 32) uint8 binary single-scan observed occupancy
    voxel_comp: np.ndarray           # (256, 256, 32) uint8 completed semantic labels (0..19)
    voxel_raw_label: np.ndarray      # (256, 256, 32) uint16 raw completed labels (preserves moving 252-259 if any)
    voxel_occluded: np.ndarray       # (256, 256, 32) uint8 binary occluded mask
    voxel_invalid: np.ndarray        # (256, 256, 32) uint8 binary invalid mask
    rgb_path: Optional[str] = None
    velodyne_path: Optional[str] = None
    voxel_bin_path: Optional[str] = None
    voxel_label_path: Optional[str] = None
    voxel_occluded_path: Optional[str] = None
    point_label_path: Optional[str] = None
    moving_point_count: int = 0
    moving_classes_present: List[str] = field(default_factory=list)
    calib: Dict[str, np.ndarray] = field(default_factory=dict)
    pose: Optional[np.ndarray] = None
    next_frame_moving_centroids: List[Dict[str, float]] = field(default_factory=list)


def scan_semantickitti_frames(
    data_root: Path,
    sequences: List[str],
    max_frames_per_seq: Optional[int] = None,
    stride: int = 1,
    require_rgb: bool = False,
) -> List[Tuple[str, str]]:
    """Discover available SSC voxel keyframes across sequences."""
    dataset_dir = data_root / "dataset" / "sequences"
    if not dataset_dir.exists():
        dataset_dir = data_root / "sequences"
    if not dataset_dir.exists():
        dataset_dir = data_root

    found: List[Tuple[str, str]] = []
    for seq in sequences:
        vox_dir = dataset_dir / seq / "voxels"
        if not vox_dir.exists():
            continue
        label_files = sorted(vox_dir.glob("*.label"))
        seq_frames = []
        for lf in label_files:
            fid = lf.stem
            bin_f = vox_dir / f"{fid}.bin"
            occ_f = vox_dir / f"{fid}.occluded"
            if not (bin_f.exists() and occ_f.exists()):
                continue
            if require_rgb:
                img_f = dataset_dir / seq / "image_2" / f"{fid}.png"
                if not img_f.exists():
                    continue
            seq_frames.append((seq, fid))
        seq_frames = seq_frames[:: max(1, stride)]
        if max_frames_per_seq is not None:
            seq_frames = seq_frames[:max_frames_per_seq]
        found.extend(seq_frames)
    return found


def load_semantickitti_scene(
    data_root: Path,
    sequence_id: str,
    frame_id: str,
    split: Optional[str] = None,
) -> SemanticKITTIScene:
    """Load one complete SemanticKITTI SSC keyframe with optional RGB/LiDAR/point-labels."""
    dataset_dir = data_root / "dataset" / "sequences"
    if not dataset_dir.exists():
        dataset_dir = data_root / "sequences"
    if not dataset_dir.exists():
        dataset_dir = data_root

    seq_dir = dataset_dir / sequence_id
    vox_dir = seq_dir / "voxels"
    bin_path = vox_dir / f"{frame_id}.bin"
    lbl_path = vox_dir / f"{frame_id}.label"
    occ_path = vox_dir / f"{frame_id}.occluded"
    inv_path = vox_dir / f"{frame_id}.invalid"

    voxel_obs = unpack_bit_voxels(bin_path)
    voxel_comp, voxel_raw = load_voxel_labels(lbl_path)
    voxel_occluded = unpack_bit_voxels(occ_path)
    voxel_invalid = unpack_bit_voxels(inv_path) if inv_path.exists() else np.zeros(VOXEL_SHAPE, dtype=np.uint8)

    rgb_path = seq_dir / "image_2" / f"{frame_id}.png"
    velo_path = seq_dir / "velodyne" / f"{frame_id}.bin"
    pt_lbl_path = seq_dir / "labels" / f"{frame_id}.label"

    moving_count = 0
    moving_classes: List[str] = []
    if pt_lbl_path.exists():
        raw_pt = np.fromfile(str(pt_lbl_path), dtype=np.uint32)
        sem_pt = raw_pt & 0xFFFF
        mov_mask = np.isin(sem_pt, list(MOVING_RAW_LABELS))
        moving_count = int(mov_mask.sum())
        if moving_count > 0:
            uniq = np.unique(sem_pt[mov_mask])
            moving_classes = sorted({CLASS_NAMES.get(LEARNING_MAP.get(int(u), 0), "vehicle") for u in uniq})

    calib = load_calib(seq_dir / "calib.txt")
    poses = load_poses(seq_dir / "poses.txt")
    f_idx = int(frame_id)
    pose = poses[f_idx] if f_idx < len(poses) else None

    if split is None:
        split = "val" if sequence_id == "08" else "train"

    return SemanticKITTIScene(
        sequence_id=sequence_id,
        frame_id=frame_id,
        split=split,
        voxel_obs=voxel_obs,
        voxel_comp=voxel_comp,
        voxel_raw_label=voxel_raw,
        voxel_occluded=voxel_occluded,
        voxel_invalid=voxel_invalid,
        rgb_path=str(rgb_path) if rgb_path.exists() else None,
        velodyne_path=str(velo_path) if velo_path.exists() else None,
        voxel_bin_path=str(bin_path),
        voxel_label_path=str(lbl_path),
        voxel_occluded_path=str(occ_path),
        point_label_path=str(pt_lbl_path) if pt_lbl_path.exists() else None,
        moving_point_count=moving_count,
        moving_classes_present=moving_classes,
        calib=calib,
        pose=pose,
    )


def generate_synthetic_semantickitti_scenes(num_scenes: int = 4, seed: int = 42) -> List[SemanticKITTIScene]:
    """
    Deterministic procedural 3D SemanticKITTI voxel scene generator for offline --dry-run testing.
    Synthesizes realistic road/sidewalk/parking geometry, foreground occluding trucks/cars,
    partially occluded vehicles/cyclists behind them, and physically consistent ray-cast shadows.
    """
    rng = np.random.default_rng(seed)
    scenes: List[SemanticKITTIScene] = []

    for i in range(num_scenes):
        voxel_comp = np.zeros(VOXEL_SHAPE, dtype=np.uint8)
        voxel_obs = np.zeros(VOXEL_SHAPE, dtype=np.uint8)
        voxel_occ = np.zeros(VOXEL_SHAPE, dtype=np.uint8)
        voxel_inv = np.zeros(VOXEL_SHAPE, dtype=np.uint8)

        # Ground plane at z_idx = 1..2 (around -1.8m..-1.6m below LiDAR at 1.73m)
        # Road: y in [-4.0m, +4.0m] -> y_idx in [108, 148]
        voxel_comp[:, 108:148, 1:3] = 9   # road
        voxel_comp[:, 96:108, 1:3] = 10   # right parking bay
        voxel_comp[:, 82:96, 1:4] = 11    # right sidewalk
        voxel_comp[:, 148:164, 1:4] = 11  # left sidewalk
        voxel_comp[:, 164:190, 1:18] = 13 # left buildings
        voxel_comp[:, 65:82, 1:14] = 15   # right vegetation

        # Foreground occluding truck/van
        occ_x0 = int(rng.integers(45, 75))     # 9m..15m forward
        occ_y0 = int(rng.integers(104, 126))   # right-of-center or center-right
        voxel_comp[occ_x0 : occ_x0 + 30, occ_y0 : occ_y0 + 13, 3:16] = 4  # truck (6.0m x 2.6m x 2.6m)

        # Partially occluded car behind the truck
        car_x0 = occ_x0 + 38
        car_y0 = occ_y0 + int(rng.integers(-4, 8))
        voxel_comp[car_x0 : car_x0 + 22, car_y0 : car_y0 + 10, 3:11] = 1  # car (4.4m x 2.0m x 1.6m)

        # Partially occluded bicyclist near right parking/road edge
        cyc_x0 = occ_x0 + 20
        cyc_y0 = max(92, occ_y0 - 12)
        voxel_comp[cyc_x0 : cyc_x0 + 9, cyc_y0 : cyc_y0 + 5, 3:11] = 7    # bicyclist

        # Another visible car on the left lane creating bottleneck clearance
        left_x0 = occ_x0 + 14
        left_y0 = 134 + int(rng.integers(0, 6))
        voxel_comp[left_x0 : left_x0 + 22, left_y0 : left_y0 + 10, 3:11] = 1  # car

        # Simulate front-surface LiDAR observation: front-most face & side edge visible
        voxel_obs[:, 108:148, 2] = 1
        voxel_obs[occ_x0 : occ_x0 + 3, occ_y0 : occ_y0 + 13, 3:16] = 1
        voxel_obs[occ_x0 : occ_x0 + 30, occ_y0 + 12 : occ_y0 + 13, 3:16] = 1
        # Only ~30% of the occluded car is visible on its protruding left flank
        voxel_obs[car_x0 : car_x0 + 18, car_y0 + 7 : car_y0 + 10, 3:10] = 1
        # Only ~25% of the bicyclist is visible
        voxel_obs[cyc_x0 : cyc_x0 + 3, cyc_y0 : cyc_y0 + 3, 4:10] = 1
        # Left car is mostly visible (~70%)
        voxel_obs[left_x0 : left_x0 + 18, left_y0 : left_y0 + 5, 3:11] = 1

        # Mark occluded shadow zone behind foreground truck
        voxel_occ[occ_x0 + 30 : min(255, occ_x0 + 115), max(0, occ_y0 - 6) : min(255, occ_y0 + 16), 1:16] = 1

        scenes.append(
            SemanticKITTIScene(
                sequence_id="08" if i % 2 == 0 else "00",
                frame_id=f"{i * 50:06d}",
                split="val" if i % 2 == 0 else "train",
                voxel_obs=voxel_obs,
                voxel_comp=voxel_comp,
                voxel_raw_label=voxel_comp.astype(np.uint16),
                voxel_occluded=voxel_occ,
                voxel_invalid=voxel_inv,
                moving_point_count=int(rng.integers(120, 600)),
                moving_classes_present=["car", "bicyclist"],
            )
        )
    return scenes
