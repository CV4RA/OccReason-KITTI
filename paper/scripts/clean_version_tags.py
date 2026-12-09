"""
Cleanly removes all internal version tags (v4 / V4 / v3 / V3) from visible text in
main.tex and appendix.tex while preserving all LaTeX \\label, \\ref, \\eqref, and figure paths.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

REPLACEMENTS = [
    # Benchmark & model names
    ("OccReason-KITTI-v4-Clean", "OccReason-KITTI-Clean"),
    ("OccReason-v4-Clean", "OccReason-Clean"),
    ("OccReason-KITTI-v3", "OccReason-KITTI-Diag"),
    ("OccReason-v3", "OccReason-Diag"),
    ("QG-3DGC-v4", "QG-3DGC"),
    # Subtask tags
    ("V4-VIS-VOL", "VIS-VOL"),
    ("V4-VIS-ORI", "VIS-ORI"),
    ("V4-CLR-SYM", "CLR-SYM"),
    ("V4-BND-SYM", "BND-SYM"),
    ("V4-COR", "COR"),
    ("V4-ENV", "ENV"),
    ("T2-SHD-v4", "T2-SHD-Bal"),
    # Prose references
    ("\\textsc{v4-Clean}", "\\textsc{Clean}"),
    ("(\\textsc{v4-Clean})", "(\\textsc{Clean})"),
    ("(\\textsc{v3} \\& \\textsc{v4-Clean})", "(\\textsc{Diag} \\& \\textsc{Clean})"),
    ("(\\textsc{v3})", "(\\textsc{Diag})"),
    ("\\textsc{v3}", "\\textsc{Diag}"),
    ("v3's", "the diagnostic split's"),
    ("v3 models", "diagnostic-split models"),
    ("v3 benchmark", "diagnostic benchmark"),
    ("v4 redesign", "deconfounded Clean redesign"),
    ("benchmark v4", "deconfounded Clean benchmark"),
    ("v4-Clean", "Clean"),
    ("V4-Clean", "Clean"),
    ("v4", "Clean"),
    ("V4", "Clean"),
    ("v3", "Diag"),
    ("V3", "Diag"),
]

PROTECT_RE = re.compile(r"(\\(?:label|ref|eqref|includegraphics(?:\[[^\]]*\])?|input|bibliography)\{[^}]*\})")


def clean_tex_file(path: Path) -> None:
    txt = path.read_text(encoding="utf-8")
    parts = PROTECT_RE.split(txt)
    for i in range(0, len(parts), 2):
        seg = parts[i]
        for old, new in REPLACEMENTS:
            seg = seg.replace(old, new)
        parts[i] = seg
    out = "".join(parts)
    path.write_text(out, encoding="utf-8")
    # Verify remaining matches outside protected commands
    rem = []
    for i in range(0, len(parts), 2):
        for m in re.finditer(r"\b[vV][34]\b|[vV][34]-|-[vV][34]", parts[i]):
            rem.append(m.group(0))
    print(f"Cleaned {path.relative_to(REPO)} | remaining visible v3/v4 matches: {len(rem)} {rem[:10]}")


def main() -> None:
    for rel in [
        "paper_icml2027/main.tex",
        "paper_icml2027/appendix.tex",
        "paper/main.tex",
        "paper/appendix.tex",
    ]:
        p = REPO / rel
        if p.exists():
            clean_tex_file(p)


if __name__ == "__main__":
    main()
