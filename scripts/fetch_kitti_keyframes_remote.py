"""
Fast HTTP-Range Selective Extractor for KITTI Odometry RGB (image_2) & LiDAR (velodyne).
Instead of downloading 145 GB of full ZIP archives (including unlabeled sequences 11-21
and non-SSC intermediate frames), uses RemoteZip HTTP Range requests directly against
official S3 `avg-kitti` archives to extract ONLY the exact keyframe PNG/BIN files referenced
by our SemanticKITTI OccReason-KITTI benchmark!
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Set, Tuple

COLOR_ZIP_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_color.zip"
VELO_ZIP_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_velodyne.zip"


def fetch_subset(url: str, member_paths: List[str], dest_root: Path, workers: int = 8) -> int:
    from remotezip import RemoteZip

    todo = [m for m in member_paths if not (dest_root / m).exists()]
    if not todo:
        print(f"[RemoteFetch] All {len(member_paths)} files already exist for {url.split('/')[-1]}")
        return 0

    print(f"[RemoteFetch] Fetching {len(todo)}/{len(member_paths)} files from {url.split('/')[-1]} (workers={workers})...")

    # Pre-read central directory once? Each thread opens its own RemoteZip handle for thread safety
    def _worker(chunk: List[str]) -> int:
        count = 0
        with RemoteZip(url) as rz:
            available = set(rz.namelist())
            for m in chunk:
                if m not in available:
                    continue
                out_f = dest_root / m
                out_f.parent.mkdir(parents=True, exist_ok=True)
                data = rz.read(m)
                out_f.write_bytes(data)
                count += 1
        return count

    chunks: List[List[str]] = [[] for _ in range(min(workers, len(todo)))]
    for i, m in enumerate(todo):
        chunks[i % len(chunks)].append(m)

    fetched = 0
    with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
        futs = [ex.submit(_worker, ch) for ch in chunks if ch]
        for fut in as_completed(futs):
            fetched += fut.result()
    print(f"[RemoteFetch] Done: fetched {fetched} files into {dest_root}")
    return fetched


def main() -> None:
    parser = argparse.ArgumentParser(description="Selectively fetch KITTI RGB/Velodyne keyframes via HTTP Range")
    parser.add_argument("--benchmark", type=str, required=True, help="JSONL benchmark referencing frames")
    parser.add_argument("--data-root", type=str, required=True, help="Root dir containing dataset/sequences/...")
    parser.add_argument("--split", type=str, default="val", choices=["all", "train", "val"])
    parser.add_argument("--fetch-rgb", action="store_true")
    parser.add_argument("--fetch-velodyne", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    frames: Set[Tuple[str, str]] = set()
    with Path(args.benchmark).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            if args.split != "all" and item.get("split") != args.split:
                continue
            frames.add((item["sequence_id"], item["frame_id"]))

    sorted_frames = sorted(frames)
    print(f"[RemoteFetch] Unique keyframes to sync (split={args.split}): {len(sorted_frames)}")
    dest_root = Path(args.data_root)

    if args.fetch_rgb:
        rgb_members = [f"dataset/sequences/{seq}/image_2/{fid}.png" for seq, fid in sorted_frames]
        fetch_subset(COLOR_ZIP_URL, rgb_members, dest_root, workers=args.workers)

    if args.fetch_velodyne:
        velo_members = [f"dataset/sequences/{seq}/velodyne/{fid}.bin" for seq, fid in sorted_frames]
        fetch_subset(VELO_ZIP_URL, velo_members, dest_root, workers=args.workers)


if __name__ == "__main__":
    main()
