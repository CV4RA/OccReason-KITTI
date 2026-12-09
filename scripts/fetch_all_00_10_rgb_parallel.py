"""
Ultra-Fast 1-Request ZIP64 Central Directory + 32-Worker Keep-Alive S3 Fetcher
for ALL 4,649 SemanticKITTI (00-10) SSC Keyframe Raw Front RGB Images (`image_2/*.png`).

Replaces slow chunk-by-chunk RemoteZip central directory scanning with:
  1. Single HTTP Range request to fetch EOCD + ZIP64 EOCD (last 64 KB)
  2. Single HTTP Range request to fetch the entire Central Directory in ~2 seconds
  3. 32 concurrent keep-alive HTTPS workers pulling exact byte ranges from S3!
"""

from __future__ import annotations

import argparse
import io
import json
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import requests

VOXELS_URL = "https://www.semantic-kitti.org/assets/data_odometry_voxels.zip"
COLOR_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_color.zip"


def fetch_zip_central_directory(url: str) -> Dict[str, Tuple[int, int, int]]:
    """
    Fetch and parse a remote ZIP / ZIP64 Central Directory in just 2 HTTP Range requests!
    Returns dict: filename -> (local_header_offset, compress_size, compress_type)
    """
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    sess = requests.Session()
    retries = Retry(total=5, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504])
    sess.mount("https://", HTTPAdapter(max_retries=retries))
    sess.mount("http://", HTTPAdapter(max_retries=retries))
    head = sess.head(url, allow_redirects=True, timeout=30)
    head.raise_for_status()
    file_size = int(head.headers["Content-Length"])

    tail_len = min(file_size, 65536 + 1024)
    tail_start = file_size - tail_len
    r_tail = sess.get(url, headers={"Range": f"bytes={tail_start}-{file_size - 1}"}, timeout=30)
    r_tail.raise_for_status()
    tail = r_tail.content

    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos == -1:
        raise RuntimeError(f"EOCD not found in {url}")
    cd_size, cd_offset = struct.unpack_from("<II", tail, eocd_pos + 12)

    # Handle ZIP64 (required for 65 GB data_odometry_color.zip!)
    if cd_size == 0xFFFFFFFF or cd_offset == 0xFFFFFFFF:
        loc64_pos = tail.rfind(b"PK\x06\x07", 0, eocd_pos)
        if loc64_pos == -1:
            raise RuntimeError("ZIP64 EOCD locator not found")
        eocd64_off = struct.unpack_from("<Q", tail, loc64_pos + 8)[0]
        if eocd64_off >= tail_start:
            rel = eocd64_off - tail_start
            eocd64 = tail[rel : rel + 56]
        else:
            r64 = sess.get(url, headers={"Range": f"bytes={eocd64_off}-{eocd64_off + 63}"}, timeout=30)
            r64.raise_for_status()
            eocd64 = r64.content
        if eocd64[:4] != b"PK\x06\x06":
            raise RuntimeError("Invalid ZIP64 EOCD record")
        cd_size, cd_offset = struct.unpack_from("<QQ", eocd64, 40)

    print(f"  [CD] {url.split('/')[-1]}: total={file_size/1e9:.2f}GB, CD={cd_size/1e6:.2f}MB @ {cd_offset}", flush=True)
    r_cd = sess.get(url, headers={"Range": f"bytes={cd_offset}-{cd_offset + cd_size - 1}"}, timeout=120)
    r_cd.raise_for_status()
    cd = r_cd.content

    entries: Dict[str, Tuple[int, int, int]] = {}
    pos = 0
    end = len(cd)
    while pos + 46 <= end:
        if cd[pos : pos + 4] != b"PK\x01\x02":
            break
        comp_type = struct.unpack_from("<H", cd, pos + 10)[0]
        comp_size, uncomp_size = struct.unpack_from("<II", cd, pos + 20)
        fname_len, extra_len, comm_len = struct.unpack_from("<HHH", cd, pos + 28)
        local_off = struct.unpack_from("<I", cd, pos + 42)[0]
        fname = cd[pos + 46 : pos + 46 + fname_len].decode("utf-8", errors="ignore")

        # Parse ZIP64 extra field if any 32-bit field is 0xFFFFFFFF
        if comp_size == 0xFFFFFFFF or uncomp_size == 0xFFFFFFFF or local_off == 0xFFFFFFFF:
            ex = cd[pos + 46 + fname_len : pos + 46 + fname_len + extra_len]
            ep = 0
            while ep + 4 <= len(ex):
                hid, hsz = struct.unpack_from("<HH", ex, ep)
                ep += 4
                if hid == 0x0001:
                    fp = ep
                    if uncomp_size == 0xFFFFFFFF and fp + 8 <= ep + hsz:
                        uncomp_size = struct.unpack_from("<Q", ex, fp)[0]
                        fp += 8
                    if comp_size == 0xFFFFFFFF and fp + 8 <= ep + hsz:
                        comp_size = struct.unpack_from("<Q", ex, fp)[0]
                        fp += 8
                    if local_off == 0xFFFFFFFF and fp + 8 <= ep + hsz:
                        local_off = struct.unpack_from("<Q", ex, fp)[0]
                        fp += 8
                    break
                ep += hsz

        entries[fname] = (local_off, comp_size, comp_type)
        pos += 46 + fname_len + extra_len + comm_len

    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast 1-Request ZIP64 CD + 32-Worker S3 RGB Fetcher")
    parser.add_argument("--data-root", type=str, default="data/semantickitti")
    parser.add_argument("--sequences", type=str, default="00,01,02,03,04,05,06,07,08,09,10")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    seqs = {s.strip() for s in args.sequences.split(",") if s.strip()}

    t0 = time.time()
    wanted: List[str] = []
    local_bins_found = 0
    for seq in sorted(seqs):
        vox_dir = data_root / "dataset" / "sequences" / seq / "voxels"
        if vox_dir.exists():
            for bp in vox_dir.glob("*.bin"):
                local_bins_found += 1
                member = f"dataset/sequences/{seq}/image_2/{bp.stem}.png"
                out_f = data_root / member
                if not (out_f.exists() and out_f.stat().st_size > 1000):
                    wanted.append(member)
    if local_bins_found == 0:
        print("[RGB-Fast64] Step 1: Fetching voxels CD to list exact 00-10 SSC keyframe IDs...", flush=True)
        vox_cd = fetch_zip_central_directory(VOXELS_URL)
        for name in vox_cd.keys():
            if not name.endswith(".label"):
                continue
            parts = name.split("/")
            if len(parts) >= 5 and parts[-2] == "voxels" and parts[-3] in seqs:
                seq = parts[-3]
                fid = Path(parts[-1]).stem
                member = f"dataset/sequences/{seq}/image_2/{fid}.png"
                out_f = data_root / member
                if not (out_f.exists() and out_f.stat().st_size > 1000):
                    wanted.append(member)
    else:
        print(f"[RGB-Fast64] Step 1: Indexed {local_bins_found} local voxel keyframes in {time.time() - t0:.2f}s!", flush=True)
    wanted = sorted(set(wanted))
    print(f"[RGB-Fast64] Discovered {len(wanted)} missing SSC keyframe PNGs in {time.time() - t0:.1f}s", flush=True)
    if not wanted:
        print("[RGB-Fast64] All 4,649 PNGs already present!", flush=True)
        return

    t1 = time.time()
    cd_cache_p = Path("checkpoints/blind_seq09_10/color_cd_cache.json")
    if cd_cache_p.exists() and cd_cache_p.stat().st_size > 1_000_000:
        color_cd = json.loads(cd_cache_p.read_text(encoding="utf-8"))
        print(f"[RGB-Fast64] Step 2: Loaded cached color CD ({len(color_cd)} entries) in {time.time() - t1:.2f}s!", flush=True)
    else:
        print("[RGB-Fast64] Step 2: Fetching 65GB data_odometry_color.zip Central Directory in 1 Range GET...", flush=True)
        color_cd = fetch_zip_central_directory(COLOR_URL)
        try:
            cd_cache_p.parent.mkdir(parents=True, exist_ok=True)
            cd_cache_p.write_text(json.dumps(color_cd), encoding="utf-8")
        except Exception:
            pass
    meta_list: List[Tuple[str, int, int, int]] = []
    for m in wanted:
        entry = color_cd.get(m)
        if entry is not None:
            meta_list.append((m, entry[0], entry[1], entry[2]))
    print(f"[RGB-Fast64] Indexed {len(meta_list)} PNGs in {time.time() - t1:.1f}s -> launching {args.workers} S3 workers...", flush=True)

    t2 = time.time()
    chunks: List[List[Tuple[str, int, int, int]]] = [[] for _ in range(min(args.workers, len(meta_list)))]
    for i, item in enumerate(meta_list):
        chunks[i % len(chunks)].append(item)

    def _worker(chunk: List[Tuple[str, int, int, int]]) -> Tuple[int, int, int]:
        sess = requests.Session()
        ok, fail, nbytes = 0, 0, 0
        for member, h_off, c_size, c_type in chunk:
            out_f = data_root / member
            if out_f.exists() and out_f.stat().st_size > 1000:
                ok += 1
                continue
            req_end = h_off + 30 + len(member) + 256 + c_size
            for attempt in range(5):
                try:
                    r = sess.get(COLOR_URL, headers={"Range": f"bytes={h_off}-{req_end}"}, timeout=(15, 45))
                    r.raise_for_status()
                    buf = r.content
                    if len(buf) < 30 or buf[:4] != b"PK\x03\x04":
                        raise ValueError("Invalid local zip header")
                    fname_len, extra_len = struct.unpack("<HH", buf[26:30])
                    data_start = 30 + fname_len + extra_len
                    comp_bytes = buf[data_start : data_start + c_size]
                    if len(comp_bytes) < c_size:
                        r2 = sess.get(
                            COLOR_URL,
                            headers={"Range": f"bytes={h_off + data_start}-{h_off + data_start + c_size - 1}"},
                            timeout=(15, 45),
                        )
                        r2.raise_for_status()
                        comp_bytes = r2.content
                    if c_type == zipfile.ZIP_STORED:
                        raw = comp_bytes
                    elif c_type == zipfile.ZIP_DEFLATED:
                        raw = zlib.decompress(comp_bytes, -zlib.MAX_WBITS)
                    else:
                        raise ValueError(f"Unsupported compression {c_type}")
                    out_f.parent.mkdir(parents=True, exist_ok=True)
                    tmp_f = out_f.with_suffix(".png.tmp")
                    tmp_f.write_bytes(raw)
                    tmp_f.replace(out_f)
                    ok += 1
                    nbytes += len(raw)
                    break
                except Exception:
                    if attempt == 4:
                        fail += 1
                    else:
                        time.sleep(1.5 * (attempt + 1))
        return ok, fail, nbytes

    tot_ok, tot_fail, tot_bytes = 0, 0, 0
    with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
        futs = [ex.submit(_worker, ch) for ch in chunks if ch]
        for fut in as_completed(futs):
            o, fl, nb = fut.result()
            tot_ok += o
            tot_fail += fl
            tot_bytes += nb
            dt = max(time.time() - t2, 1e-3)
            print(
                f"  [RGB-Fast64] {tot_ok}/{len(meta_list)} PNGs ({tot_bytes / 1e9:.2f} GB, "
                f"{tot_bytes / 1e6 / dt:.2f} MB/s, fail={tot_fail})",
                flush=True,
            )

    print(f"=== RGB_00_10_DONE: ok={tot_ok}, fail={tot_fail}, size={tot_bytes / 1e9:.2f} GB in {time.time() - t2:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
