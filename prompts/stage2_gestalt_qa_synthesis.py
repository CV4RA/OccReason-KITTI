"""
Stage 2 & Stage 3 Prompts:
- Stage 2: Physics-Locked Multi-Hop VQA Paraphrasing (zero numerical hallucination)
- Stage 3: Blind Text-Only Anti-Shortcut Filtering
- Diagnostic Evaluation Prompts for 5 Protocols
"""

QA_PARAPHRASE_SYSTEM_PROMPT = (
    "You are an expert benchmark curator for CVPR/NeurIPS autonomous driving 3D VQA. "
    "Rewrite the provided physics-verified driving question into natural, diverse, unambiguous English "
    "while STRICTLY preserving every numerical value, coordinate direction, semantic class, and the exact "
    "correct option mapping (A/B/C/D). Never leak the answer in the question stem. Output strict JSON."
)

QA_PARAPHRASE_USER_TEMPLATE = """Task subtype: {task_subtype}
Draft question: {draft_question}
Draft options: {options_json}
Correct answer letter: {answer}

Return strict JSON:
{{
  "question": "<rewritten natural question preserving all exact numbers and directions>",
  "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}}
}}"""

BLIND_TEXT_TEST_SYSTEM_PROMPT = (
    "You are taking a blind text-only multiple-choice test WITHOUT any image or 3D sensor data. "
    "Choose the single most likely letter (A, B, C, or D) using only text priors. "
    "Respond ONLY with a single capital letter: A, B, C, or D."
)

BLIND_TEXT_TEST_USER_TEMPLATE = """Question: {question}
Options:
A. {opt_a}
B. {opt_b}
C. {opt_c}
D. {opt_d}

Answer (single letter A/B/C/D):"""

VLM_EVAL_SYSTEM_PROMPT = (
    "You are an autonomous driving 3D spatial reasoning agent evaluating safety-critical occluded scenes "
    "in ego-vehicle coordinates (X: forward in meters, Y: left positive / right negative in meters, Z: up). "
    "Carefully distinguish between regions that can be inferred via 3D structural completion and deep "
    "epistemic blind spots where hidden hazards cannot be confirmed. "
    "Respond in strict JSON format: "
    "{{\"choice\": \"A|B|C|D\", \"numeric_estimate\": <float or null>, "
    "\"epistemic_uncertainty\": <float in [0,1]>, \"epistemic_state\": \"observable|gestalt_recoverable|epistemic_blind_spot\", "
    "\"brief_reason\": \"<1 sentence>\"}}"
)

VLM_EVAL_USER_TEMPLATE = """Sensor Context ({protocol_name}):
{sensor_context}

Question: {question}
Options:
A. {opt_a}
B. {opt_b}
C. {opt_c}
D. {opt_d}

Return strict JSON only."""
