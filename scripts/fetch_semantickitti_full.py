"""
High-Speed Parallel Full-Scale SemanticKITTI (00-10, 4,649 SSC Keyframes) Fetcher for A800.
  1. Multi-connection (16-chunk) parallel HTTP Range download of:
     - data_odometry_voxels.zip (694 MB -> all 4,649 labeled 00-10 SSC voxel keyframes)
     - data_odometry_labels.zip (179 MB -> all 00-10 per-point semantic & moving labels)
     Then extracts sequences 00..10 locally in seconds!
  2. Zero-overhead single-central-directory 24-worker HTTP Range fetcher for ALL 815 official
     Val Sequence 08 front RGB images (`image_2/*.png`) from 65 GB `data_odometry_color.zip`
     (reads the ZIP central directory ONCE, then streams exact compressed byte ranges via
     persistent keep-alive connections and decompresses in memory!).
"""

from __future__ import annotations

import argparse
import os
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple
from urllib.request import Request, urlopen

import requests

VOXELS_URL = "https://www.semantic-kitti.org/assets/data_odometry_voxels.zip"
LABELS_URL = "https://www.semantic-kitti.org/assets/data_odometry_labels.zip"
COLOR_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_color.zip"


def parallel_range_download(url: str, out_path: Path, num_chunks: int = 16) -> None:
    """Download a single large archive using N parallel HTTP Byte-Range streams."""
    head = requests.head(url, allow_redirects=True, timeout=30)
    head.raise_for_status()
    total_size = int(head.headers["Content-Length"])

    if out_path.exists() and out_path.stat().st_size == total_size:
        try:
            with zipfile.ZipFile(out_path, "r") as zf:
                if zf.testzip() is None:
                    print(f"[FullDL] {out_path.name} already complete & valid ({total_size / 1e6:.1f} MB).")
                    return
        except Exception:
            pass

    out_path.parent.mkdir(parents=True, exist_ok=True)
    part_dir = out_path.parent / f".{out_path.name}.parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = (total_size + num_chunks - 1) // num_chunks

    t0 = time.time()
    print(f"[FullDL] Downloading {out_path.name} ({total_size / 1e6:.1f} MB) with {num_chunks} parallel streams...")

    def _dl_chunk(idx: int) -> int:
        start = idx * chunk_size
        end = min(total_size - 1, start + chunk_size - 1)
        if start > end:
            return 0
        expected = end - start + 1
        pfile = part_dir / f"part_{idx:03d}"
        if pfile.exists() and pfile.stat().st_size == expected:
            return expected

        for attempt in range(8):
            try:
                cur = pfile.stat().st_size if pfile.exists() else 0
                if cur >= expected:
                    return expected
                headers = {"Range": f"bytes={start + cur}-{end}"}
                with requests.get(url, headers=headers, stream=True, timeout=(15, 60)) as r:
                    r.raise_for_status()
                    mode = "ab" if cur > 0 and r.status_code == 206 else "wb"
                    with pfile.open(mode) as f:
                        for blk in r.iter_content(chunk_size=1 << 18):
                            if blk:
                                f.write(blk)
                if pfile.stat().st_size == expected:
                    return expected
            except Exception as e:
                if attempt == 7:
                    raise RuntimeError(f"Chunk {idx} failed for {out_path.name}: {e}") from e
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"Chunk {idx} incomplete for {out_path.name}")

    done_bytes = 0
    with ThreadPoolExecutor(max_workers=num_chunks) as ex:
        futs = [ex.submit(_dl_chunk, i) for i in range(num_chunks)]
        for fut in as_completed(futs):
            done_bytes += fut.result()
            dt = max(time.time() - t0, 1e-3)
            print(
                f"  [{out_path.name}] {done_bytes / 1e6:.1f}/{total_size / 1e6:.1f} MB "
                f"({100.0 * done_bytes / total_size:.1f}%, {done_bytes / 1e6 / dt:.2f} MB/s)",
                flush=True,
            )

    # Assemble parts atomically
    tmp_out = out_path.with_suffix(".zip.tmp")
    with tmp_out.open("wb") as out_f:
        for i in range(num_chunks):
            pfile = part_dir / f"part_{i:03d}"
            if pfile.exists():
                with pfile.open("rb") as pf:
                    while True:
                        buf = pf.read(1 << 22)
                        if not buf:
                            break
                        out_f.write(buf)
    tmp_out.replace(out_path)
    for pfile in part_dir.glob("part_*"):
        pfile.unlink(missing_ok=True)
    part_dir.rmdir()
    print(f"[FullDL] Assembled {out_path.name} ({total_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s!")


def extract_sequences_00_10(zip_path: Path, dest_root: Path) -> int:
    """Extract only labeled sequences 00..10 (skipping unlabeled 11..21) from zip."""
    valid_prefixes = tuple(f"dataset/sequences/{s:02d}/" for s in range(11))
    t0 = time.time()
    count = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [m for m in zf.namelist() if m.startswith(valid_prefixes) and not m.endswith("/")]
        print(f"[Extract] Extracting {len(members)} files (seqs 00-10) from {zip_path.name}...")
        for m in members:
            target = dest_root / m
            if target.exists() and target.stat().st_size > 0:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as src, target.open("wb") as dst:
                dst.write(src.read())
            count += 1
    print(f"[Extract] Extracted {count} new files from {zip_path.name} in {time.time() - t0:.1f}s")
    return count


def fetch_val_rgb_fast_single_cd(
    data_root: Path,
    sequences: List[str],
    workers: int = 24,
) -> Tuple[int, int]:
    """
    Ultra-fast ZIP Range extractor:
    Reads the central directory of 65GB data_odometry_color.zip ONCE via RemoteZip,
    extracts exact (header_offset, compress_size, compress_type) for every SSC keyframe PNG
    in `sequences`, and fetches them with 24 keep-alive HTTPS workers!
    """
    from remotezip import RemoteZip

    wanted: List[str] = []
    for seq in sequences:
        vox_dir = data_root / "dataset" / "sequences" / seq / "voxels"
        if not vox_dir.exists():
            continue
        for lf in sorted(vox_dir.glob("*.label")):
            fid = lf.stem
            member = f"dataset/sequences/{seq}/image_2/{fid}.png"
            if not (data_root / member).exists():
                wanted.append(member)

    if not wanted:
        print(f"[RGB-Fast] All SSC keyframe RGB images for {sequences} already exist!")
        return 0, 0

    t0 = time.time()
    print(f"[RGB-Fast] Indexing central directory of data_odometry_color.zip ONCE for {len(wanted)} PNGs...")
    meta_list: List[Tuple[str, int, int, int]] = []
    with RemoteZip(COLOR_URL, support_suffix_range=False) as rz:
        info_map = {zi.filename: zi for zi in rz.infolist()}
        for m in wanted:
            zi = info_map.get(m)
            if zi is not None:
                meta_list.append((m, zi.header_offset, zi.compress_size, zi.compress_type))
    print(f"[RGB-Fast] Central directory indexed in {time.time() - t0:.1f}s -> fetching {len(meta_list)} PNGs with {workers} workers...")

    t1 = time.time()
    chunks: List[List[Tuple[str, int, int, int]]] = [[] for _ in range(min(workers, len(meta_list)))]
    for i, item in enumerate(meta_list):
        chunks[i % len(chunks)].append(item)

    def _worker(chunk: List[Tuple[str, int, int, int]]) -> Tuple[int, int]:
        sess = requests.Session()
        ok, fail = 0, 0
        for member, h_off, c_size, c_type in chunk:
            out_f = data_root / member
            if out_f.exists() and out_f.stat().st_size > 1000:
                ok += 1
                continue
            # Local file header is 30 bytes + filename + extra field (< 256 bytes margin)
            # Fetch header + compressed payload in ONE single HTTP Range request!
            req_end = h_off + 30 + len(member) + 256 + c_size
            for attempt in range(5):
                try:
                    r = sess.get(COLOR_URL, headers={"Range": f"bytes={h_off}-{req_end}"}, timeout=30)
                    r.raise_for_status()
                    buf = r.content
                    if len(buf) < 30 or buf[:4] != b"PK\x03\x04":
                        raise ValueError("Invalid local zip header")
                    fname_len, extra_len = struct.unpack("<HH", buf[26:30])
                    data_start = 30 + fname_len + extra_len
                    comp_bytes = buf[data_start : data_start + c_size]
                    if len(comp_bytes) < c_size:
                        # Extra field was larger than 256 bytes; fetch exact slice
                        r2 = sess.get(
                            COLOR_URL,
                            headers={"Range": f"bytes={h_off + data_start}-{h_off + data_start + c_size - 1}"},
                            timeout=30,
                        )
                        r2.raise_for_status()
                        comp_bytes = r2.content
                    if c_type == zipfile.ZIP_STORED:
                        raw = comp_bytes
                    elif c_type == zipfile.ZIP_DEFLATED:
                        raw = zlib.decompress(comp_bytes, -zlib.MAX_WBITS)
                    else:
                        raise ValueError(f"Unsupported compression type {c_type}")
                    out_f.parent.mkdir(parents=True, exist_ok=True)
                    out_f.write_bytes(raw)
                    ok += 1
                    break
                except Exception:
                    if attempt == 4:
                        fail += 1
                    else:
                        time.sleep(1.5 * (attempt + 1))
        return ok, fail

    tot_ok, tot_fail = 0, 0
    with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
        futs = [ex.submit(_worker, ch) for ch in chunks if ch]
        for fut in as_completed(futs):
            o, fl = fut.result()
            tot_ok += o
            tot_fail += fl
            print(f"  [RGB-Fast] progress: {tot_ok}/{len(meta_list)} ok, {tot_fail} fail ({time.time() - t1:.1f}s)", flush=True)

    print(f"[RGB-Fast] Done: fetched {tot_ok} PNGs (fail={tot_fail}) in {time.time() - t1:.1f}s")
    return tot_ok, tot_fail


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-Scale SemanticKITTI 00-10 Parallel Fetcher")
    parser.add_argument("--raw-dir", type=str, default="data/raw_zips")
    parser.add_argument("--data-root", type=str, default="data/semantickitti")
    parser.add_argument("--rgb-sequences", type=str, default="08", help="Sequences to fetch all SSC keyframe RGB image_2 PNGs")
    parser.add_argument("--chunks", type=int, default=16)
    parser.add_argument("--rgb-workers", type=int, default=24)
    parser.add_argument("--skip-voxels-dl", action="store_true")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    data_root = Path(args.data_root)

    if not args.skip_voxels_dl:
        vox_zip = raw_dir / "data_odometry_voxels.zip"
        lbl_zip = raw_dir / "data_odometry_labels.zip"
        parallel_range_download(LABELS_URL, lbl_zip, num_chunks=args.chunks)
        parallel_range_download(VOXELS_URL, vox_zip, num_chunks=args.chunks)
        extract_sequences_00_10(lbl_zip, data_root)
        extract_sequences_00_10(vox_zip, data_root)

    rgb_seqs = [s.strip() for s in args.rgb_sequences.split(",") if s.strip()]
    if rgb_seqs:
        fetch_val_rgb_fast_single_cd(data_root, rgb_seqs, workers=args.rgb_workers)

    # Final verification count across 00..10
    total_vox = 0
    for s in range(11):
        seq = f"{s:02d}"
        nv = len(list((data_root / "dataset" / "sequences" / seq / "voxels").glob("*.label")))
        ni = len(list((data_root / "dataset" / "sequences" / seq / "image_2").glob("*.png"))) if (data_root / "dataset" / "sequences" / seq / "image_2").exists() else 0
        total_vox += nv
        print(f"  seq {seq}: SSC_keyframes={nv:4d}, RGB_image_2={ni:4d}")
    print(f"=== FULL_SEMANTICKITTI_READY: total_00_10_SSC_keyframes={total_vox} ===")


if __name__ == "__main__":
    main()
