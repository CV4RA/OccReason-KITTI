"""
High-Throughput Concurrent Diagnostic Baseline Evaluator for OccReason-KITTI (A800 80GB vLLM).
Evaluates 5 Zero-Leakage Protocols:
  1. text_only           : Blind text-only audit (verifies zero verbal shortcuts, target ~25%)
  2. rgb_2d_only         : Monocular front-view RGB only (exposes 2D occlusion failure & BSHR)
  3. sparse_surface_only : RGB + ONLY single-scan visible surface summary (no 3D completion)
  4. qg_3dgc_pred        : RGB + 100% ZERO-LEAKAGE neural-predicted 3D Gestalt completion &
                           ray-transmittance epistemic context exported by trained QG-3DGC!
  5. oracle_dense_ssc    : Upper bound with ground-truth dense completed 3D SSC descriptors

Uses ThreadPoolExecutor concurrent batching (--concurrency 24) to saturate A800 vLLM continuous
batching for both Qwen2.5-VL-7B-Instruct and Qwen2.5-VL-72B-Instruct-AWQ!
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prompts import VLM_EVAL_SYSTEM_PROMPT, VLM_EVAL_USER_TEMPLATE

PROTOCOLS = [
    "text_only",
    "rgb_2d_only",
    "sparse_surface_only",
    "qg_3dgc_pred",
    "oracle_dense_ssc",
]
LETTERS = ["A", "B", "C", "D"]


def build_sensor_context(
    sample: Dict[str, Any],
    protocol: str,
    qg3dgc_ctx_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> str:
    """Build strictly zero-leakage protocol-specific sensor context."""
    geo = sample["geometry_gt"]
    cot = sample["spatial_cot_evidence"]
    shd = geo.get("shadow_cone_polar") or {}

    if protocol == "text_only":
        return "No image and no 3D sensor observations provided (blind text-only audit)."

    if protocol == "rgb_2d_only":
        return (
            "Input: Front monocular RGB camera image only (2D pixels). "
            "No 3D LiDAR point cloud, no 3D scene completion, and no ray-cast shadow map available."
        )

    if protocol == "sparse_surface_only":
        return (
            f"Input: Front RGB + Single-frame front-surface 64-beam LiDAR scan (visible surface voxels only; "
            f"NO 3D Gestalt completion and NO ray-transmittance shadow estimation).\n"
            f"- Visible surface cue: {cot['surface_obs_clue']}\n"
            f"- Limitation: Regions behind foreground obstacles return zero LiDAR hits."
        )

    if protocol == "qg_3dgc_pred":
        # Strictly use NEURAL-PREDICTED 3D Gestalt + Ray-Epistemic outputs from trained QG-3DGC!
        pred_ctx = (qg3dgc_ctx_map or {}).get(sample["sample_id"])
        if pred_ctx is None:
            raise RuntimeError(
                f"Zero-leakage enforcement: missing trained QG-3DGC prediction for {sample['sample_id']}. "
                f"Pass --qg3dgc-context outputs/eval_v2/qg3dgc_val_predicted_context.json."
            )
        objs_str = json.dumps(pred_ctx["pred_completed_objects_top4"])
        return (
            "Input: Front RGB + Trained QG-3DGC Neural 3D Gestalt Completion & Differentiable Ray-Epistemic Head "
            "(predicted strictly from single-scan sparse voxels; NO ground truth used):\n"
            f"- Predicted Completed 3D Objects (top 4): {objs_str}\n"
            f"- Predicted Corridor Min Clearance: {pred_ctx['pred_corridor_min_clearance_m']:.2f} m\n"
            f"- Predicted Dominant Occluded Lateral Margin Surface: {pred_ctx['pred_dominant_occluded_margin']}\n"
            f"- Predicted Spherical Ray-Shadow Volume: {pred_ctx['pred_total_shadow_vol_m3']:.1f} m^3 "
            f"(completed occluded thing voxels inside shadow: {pred_ctx['pred_hidden_thing_voxels_in_shadow']})\n"
            f"- Predicted Epistemic Triage State: {pred_ctx['qg3dgc_predicted_epistemic_state']} "
            f"(calibrated U_epi={pred_ctx['qg3dgc_predicted_epistemic_u']:.3f})\n"
            f"- QG-3DGC 3D Gestalt Metric Estimate: {pred_ctx['qg3dgc_predicted_metric_est']:.2f} | "
            f"3D Option Prior: {pred_ctx['qg3dgc_predicted_choice_prior']} (conf={pred_ctx['qg3dgc_predicted_choice_conf']:.2f})"
        )

    if protocol == "oracle_dense_ssc":
        return (
            "Input: Oracle Ground-Truth Dense Multi-Frame 3D SSC Voxels + Exact Spherical Ray-Cast Shadow GT.\n"
            f"- Surface observation: {cot['surface_obs_clue']}\n"
            f"- Exact ray shadow cone GT: {json.dumps(shd)}\n"
            f"- Exact completed 3D geometry GT: {cot['gestalt_completion_clue']}\n"
            f"- Exact corridor min clearance GT: {geo['min_corridor_clearance_m']:.2f} m | "
            f"epistemic_state GT: {geo['epistemic_state']}."
        )
    raise ValueError(f"Unknown protocol: {protocol}")


def parse_vlm_json_response(text: str) -> Dict[str, Any]:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    raw = fence.group(1) if fence else text
    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            obj = json.loads(raw[start : end + 1])
            choice = str(obj.get("choice", "")).strip().upper()
            m = re.search(r"([A-D])", choice)
            obj["choice"] = m.group(1) if m else "A"
            return obj
        except Exception:
            pass
    m = re.search(r"\b([A-D])\b", text.upper())
    return {
        "choice": m.group(1) if m else "A",
        "numeric_estimate": None,
        "epistemic_uncertainty": 0.5,
        "epistemic_state": "gestalt_recoverable",
        "brief_reason": text[:160],
    }


def simulate_dryrun_prediction(sample: Dict[str, Any], protocol: str) -> Dict[str, Any]:
    h = int(hashlib.md5(f"{sample['sample_id']}_{protocol}".encode()).hexdigest()[:8], 16)
    rng = random.Random(h)
    acc_profile = {
        "text_only": 0.25,
        "rgb_2d_only": 0.42,
        "sparse_surface_only": 0.54,
        "qg_3dgc_pred": 0.80,
        "oracle_dense_ssc": 0.94,
    }
    p_corr = acc_profile[protocol]
    gt_ans = sample["answer"]
    pred_choice = gt_ans if rng.random() < p_corr else rng.choice([l for l in LETTERS if l != gt_ans])
    return {
        "sample_id": sample["sample_id"],
        "protocol": protocol,
        "choice": pred_choice,
        "numeric_estimate": None,
        "epistemic_uncertainty": 0.85 if sample["geometry_gt"]["epistemic_state"] == "epistemic_blind_spot" and protocol in {"qg_3dgc_pred", "oracle_dense_ssc"} else 0.35,
        "epistemic_state": sample["geometry_gt"]["epistemic_state"] if protocol in {"qg_3dgc_pred", "oracle_dense_ssc"} else "observable",
        "brief_reason": f"Dry-run mock ({protocol}).",
    }


class ConcurrentVLLMEvaluator:
    """High-throughput OpenAI-compatible vLLM client saturating A800 continuous batching."""

    def __init__(self, base_url: str, model_name: str, api_key: str = "EMPTY", max_tokens: int = 192):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=180.0)
        self.model_name = model_name
        self.max_tokens = max_tokens
        self._b64_cache: Dict[str, str] = {}

    def _get_b64(self, img_path: str) -> Optional[str]:
        if img_path in self._b64_cache:
            return self._b64_cache[img_path]
        p = Path(img_path)
        if not p.exists():
            return None
        b64 = base64.b64encode(p.read_bytes()).decode("utf-8")
        self._b64_cache[img_path] = b64
        return b64

    def predict(
        self,
        sample: Dict[str, Any],
        protocol: str,
        qg3dgc_ctx_map: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        ctx = build_sensor_context(sample, protocol, qg3dgc_ctx_map=qg3dgc_ctx_map)
        user_text = VLM_EVAL_USER_TEMPLATE.format(
            protocol_name=protocol,
            sensor_context=ctx,
            question=sample["question"],
            opt_a=sample["options"]["A"],
            opt_b=sample["options"]["B"],
            opt_c=sample["options"]["C"],
            opt_d=sample["options"]["D"],
        )
        use_image = protocol != "text_only"
        rgb_path = sample["inputs"].get("rgb_image_2")
        user_content: Any = user_text
        if use_image and rgb_path:
            b64 = self._get_b64(rgb_path)
            if b64 is not None:
                user_content = [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": user_text},
                ]

        for attempt in range(3):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model_name,
                    temperature=0.0,
                    max_tokens=self.max_tokens,
                    messages=[
                        {"role": "system", "content": VLM_EVAL_SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                    ],
                )
                out_text = resp.choices[0].message.content or ""
                parsed = parse_vlm_json_response(out_text)
                parsed["sample_id"] = sample["sample_id"]
                parsed["protocol"] = protocol
                parsed["raw_output"] = out_text[:300]
                return parsed
            except Exception as e:
                if attempt == 2:
                    return {
                        "sample_id": sample["sample_id"],
                        "protocol": protocol,
                        "choice": "A",
                        "numeric_estimate": None,
                        "epistemic_uncertainty": 0.5,
                        "epistemic_state": "gestalt_recoverable",
                        "brief_reason": f"API_ERR: {e}",
                    }
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError("Unreachable")


def main() -> None:
    parser = argparse.ArgumentParser(description="High-Throughput Concurrent Diagnostic Evaluator on A800")
    parser.add_argument("--benchmark", type=str, required=True)
    parser.add_argument("--split", type=str, default="val", choices=["all", "train", "val"])
    parser.add_argument("--protocols", type=str, default=",".join(PROTOCOLS))
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--vlm-base-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--vlm-model", type=str, default="Qwen2.5-VL-72B-Instruct-AWQ")
    parser.add_argument("--qg3dgc-context", type=str, default=None, help="JSON exported by trained QG-3DGC")
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--prefix", type=str, default="")
    parser.add_argument("--output-dir", type=str, required=True)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    qg3dgc_ctx_map: Optional[Dict[str, Dict[str, Any]]] = None
    if args.qg3dgc_context and Path(args.qg3dgc_context).exists():
        qg3dgc_ctx_map = json.loads(Path(args.qg3dgc_context).read_text(encoding="utf-8"))
        print(f"[Diagnostic] Loaded {len(qg3dgc_ctx_map)} zero-leakage QG-3DGC predictions from {args.qg3dgc_context}")

    samples: List[Dict[str, Any]] = []
    with Path(args.benchmark).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            if args.split != "all" and item.get("split") != args.split:
                continue
            samples.append(item)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]

    run_protocols = [p.strip() for p in args.protocols.split(",") if p.strip()]
    evaluator = None if args.dry_run else ConcurrentVLLMEvaluator(
        base_url=args.vlm_base_url,
        model_name=args.vlm_model,
        api_key=os.environ.get("VLM_API_KEY", "EMPTY"),
    )

    for proto in run_protocols:
        t0 = time.time()
        pred_path = out_dir / f"pred_{args.prefix}{proto}.jsonl"
        print(f"[Diagnostic] Running protocol={proto} (prefix='{args.prefix}', concurrency={args.concurrency}) on {len(samples)} samples...")
        if args.dry_run:
            preds = [simulate_dryrun_prediction(s, proto) for s in samples]
        else:
            # Pre-cache unique RGB images once before parallel fan-out
            if proto != "text_only":
                for s in samples:
                    p = s["inputs"].get("rgb_image_2")
                    if p:
                        evaluator._get_b64(p)
            results_by_idx: Dict[int, Dict[str, Any]] = {}
            with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                fut_map = {
                    ex.submit(evaluator.predict, s, proto, qg3dgc_ctx_map): i
                    for i, s in enumerate(samples)
                }
                done = 0
                for fut in as_completed(fut_map):
                    idx = fut_map[fut]
                    results_by_idx[idx] = fut.result()
                    done += 1
                    if done % 60 == 0 or done == len(samples):
                        print(f"  [{proto}] {done}/{len(samples)} done ({time.time()-t0:.1f}s)")
            preds = [results_by_idx[i] for i in range(len(samples))]

        with pred_path.open("w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"[Diagnostic] Saved {len(preds)} predictions -> {pred_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
