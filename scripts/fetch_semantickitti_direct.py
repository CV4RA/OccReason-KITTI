"""
Ultra-Fast Multi-Threaded HTTP-Range SemanticKITTI Keyframe Fetcher.
Uses `remotezip` directly against official SemanticKITTI & KITTI S3 archives (all support
HTTP Accept-Ranges: bytes) to fetch ONLY the exact matched SSC keyframes across target
sequences (e.g., train: 00,04,05,06,07; official val: 08):
  - voxels/{fid}.bin, .label, .occluded, .invalid   (from data_odometry_voxels.zip)
  - labels/{fid}.label                              (from data_odometry_labels.zip)
  - image_2/{fid}.png                               (from data_odometry_color.zip)
  - velodyne/{fid}.bin (optional)                   (from data_odometry_velodyne.zip)

Avoids downloading 145+ GB of unlabeled sequences 11-21 and non-SSC intermediate frames!
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

VOXELS_URL = "https://www.semantic-kitti.org/assets/data_odometry_voxels.zip"
LABELS_URL = "https://www.semantic-kitti.org/assets/data_odometry_labels.zip"
COLOR_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_color.zip"
VELO_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_velodyne.zip"


def discover_ssc_keyframes_remote(
    sequences: List[str],
    stride: int,
    max_per_seq: int,
) -> Dict[str, List[str]]:
    from remotezip import RemoteZip

    print("[DirectFetch] Reading central directory of data_odometry_voxels.zip...")
    with RemoteZip(VOXELS_URL) as rz:
        names = rz.namelist()

    by_seq: Dict[str, List[str]] = {s: [] for s in sequences}
    for n in names:
        if not n.endswith(".label"):
            continue
        parts = n.split("/")
        # dataset/sequences/08/voxels/000000.label
        if len(parts) >= 5 and parts[-2] == "voxels" and parts[-3] in by_seq:
            fid = Path(parts[-1]).stem
            by_seq[parts[-3]].append(fid)

    selected: Dict[str, List[str]] = {}
    for s in sequences:
        fids = sorted(set(by_seq[s]))[:: max(1, stride)][:max_per_seq]
        selected[s] = fids
        print(f"  seq {s}: selected {len(fids)} / {len(by_seq[s])} SSC keyframes")
    return selected


def parallel_fetch_members(
    url: str,
    members: List[str],
    dest_root: Path,
    workers: int = 16,
    tag: str = "archive",
) -> Tuple[int, int]:
    from remotezip import RemoteZip

    todo = [m for m in members if not (dest_root / m).exists()]
    if not todo:
        print(f"[{tag}] All {len(members)} files already cached.")
        return len(members), 0

    t0 = time.time()
    print(f"[{tag}] Fetching {len(todo)} files with {workers} parallel Range workers...")

    chunks: List[List[str]] = [[] for _ in range(min(workers, len(todo)))]
    for i, m in enumerate(todo):
        chunks[i % len(chunks)].append(m)

    def _worker(chunk: List[str]) -> Tuple[int, int]:
        ok, fail = 0, 0
        for attempt in range(3):
            try:
                with RemoteZip(url, support_suffix_range=False) as rz:
                    avail = set(rz.namelist())
                    for m in chunk:
                        out_f = dest_root / m
                        if out_f.exists():
                            ok += 1
                            continue
                        if m not in avail:
                            continue
                        out_f.parent.mkdir(parents=True, exist_ok=True)
                        data = rz.read(m)
                        out_f.write_bytes(data)
                        ok += 1
                return ok, fail
            except Exception:
                if attempt == 2:
                    fail += len(chunk) - ok
                    return ok, fail
                time.sleep(1.5 * (attempt + 1))
        return ok, fail

    tot_ok, tot_fail = 0, 0
    with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
        futs = [ex.submit(_worker, ch) for ch in chunks if ch]
        for fut in as_completed(futs):
            o, fl = fut.result()
            tot_ok += o
            tot_fail += fl

    dt = time.time() - t0
    print(f"[{tag}] Completed: ok={tot_ok}, fail={tot_fail} in {dt:.1f}s")
    return tot_ok, tot_fail


def main() -> None:
    parser = argparse.ArgumentParser(description="Direct parallel HTTP-Range fetcher for SemanticKITTI keyframes")
    parser.add_argument("--data-root", type=str, default="data/semantickitti")
    parser.add_argument("--sequences", type=str, default="00,04,05,06,07,08")
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--max-per-seq", type=int, default=60)
    parser.add_argument("--rgb-sequences", type=str, default="08", help="Sequences to also fetch front RGB image_2")
    parser.add_argument("--fetch-velodyne", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    dest_root = Path(args.data_root)
    dest_root.mkdir(parents=True, exist_ok=True)
    seqs = [s.strip() for s in args.sequences.split(",") if s.strip()]
    rgb_seqs = {s.strip() for s in args.rgb_sequences.split(",") if s.strip()}

    selected = discover_ssc_keyframes_remote(seqs, stride=args.stride, max_per_seq=args.max_per_seq)

    voxel_members: List[str] = []
    label_members: List[str] = []
    rgb_members: List[str] = []
    velo_members: List[str] = []

    for seq, fids in selected.items():
        for fid in fids:
            for ext in ("bin", "label", "occluded", "invalid"):
                voxel_members.append(f"dataset/sequences/{seq}/voxels/{fid}.{ext}")
            label_members.append(f"dataset/sequences/{seq}/labels/{fid}.label")
            if seq in rgb_seqs:
                rgb_members.append(f"dataset/sequences/{seq}/image_2/{fid}.png")
            if args.fetch_velodyne and seq in rgb_seqs:
                velo_members.append(f"dataset/sequences/{seq}/velodyne/{fid}.bin")

    parallel_fetch_members(VOXELS_URL, voxel_members, dest_root, workers=args.workers, tag="VOXELS")
    parallel_fetch_members(LABELS_URL, label_members, dest_root, workers=args.workers, tag="PT_LABELS")
    if rgb_members:
        parallel_fetch_members(COLOR_URL, rgb_members, dest_root, workers=min(12, args.workers), tag="RGB_IMG2")
    if velo_members:
        parallel_fetch_members(VELO_URL, velo_members, dest_root, workers=min(8, args.workers), tag="VELODYNE")


if __name__ == "__main__":
    main()
