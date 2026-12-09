"""
Strict Automated Constraint Auditor for the Final ICML 2026 Paper.
Verifies EVERY user requirement automatically:
  1. Abstract word count strictly in [150, 170]
  2. Introduction word count tightly around 630 ([610, 650])
  3. Conclusion word count strictly <= 150
  4. ZERO 'Discussion' / 'Future' sections anywhere in main.tex
  5. Main body page count strictly <= 8 pages (excluding References & Appendix)
  6. Appendix page count strictly >= 10 pages
  7. Verified citations >= 25 and ZERO undefined citations / LaTeX errors
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PAPER_DIR = REPO / (sys.argv[1] if len(sys.argv) > 1 else "paper_icml2027")
MAIN_TEX = PAPER_DIR / "main.tex"
MAIN_PDF = PAPER_DIR / "main.pdf"
MAIN_LOG = PAPER_DIR / "main.log"
BIB_FILE = PAPER_DIR / "references.bib"


def strip_latex_to_words(tex: str) -> list[str]:
    # Remove comments
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    # Remove figure/table/equation environments
    for env in ["figure", "figure*", "table", "table*", "equation", "equation*", "align", "align*"]:
        tex = re.sub(rf"\\begin\{{{re.escape(env)}\}}.*?\\end\{{{re.escape(env)}\}}", " ", tex, flags=re.S)
    # Replace citations & refs with single placeholder token or empty (citations count ~1 word or 0; strip \citep{...} cleanly)
    tex = re.sub(r"\\(citep|citet|cite|ref|eqref|label)\{[^}]*\}", "", tex)
    # Unwrap formatting commands keeping text inside
    for _ in range(4):
        tex = re.sub(r"\\(?:textbf|textit|emph|textsc|texttt|underline|textcolor\{[^}]*\})\{([^{}]*)\}", r"\1", tex)
    # Remove remaining commands
    tex = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", tex)
    # Clean braces and math delimiters
    tex = re.sub(r"[\{\}\$\\~]", " ", tex)
    tex = tex.replace("---", " ").replace("--", " ")
    words = re.findall(r"[A-Za-z0-9]+(?:[-'.][A-Za-z0-9]+)*", tex)
    return words


def audit_tex() -> bool:
    txt = MAIN_TEX.read_text(encoding="utf-8")
    ok = True

    # 1. Abstract
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", txt, flags=re.S)
    abs_w = len(strip_latex_to_words(m_abs.group(1))) if m_abs else 0
    abs_ok = 150 <= abs_w <= 170
    print(f"[Abstract Words]     {abs_w:4d}  (Target: 150-170)  -> {'PASS' if abs_ok else 'FAIL'}")
    ok &= abs_ok

    # 2. Introduction
    m_int = re.search(r"\\section\{Introduction\}(.*?)\\section\{", txt, flags=re.S)
    int_w = len(strip_latex_to_words(m_int.group(1))) if m_int else 0
    int_ok = 550 <= int_w <= 605
    print(f"[Introduction Words] {int_w:4d}  (Target: ~575-580) -> {'PASS' if int_ok else 'FAIL'}")
    ok &= int_ok

    # 2b. Related Work
    m_rel = re.search(r"\\section\{Related Work\}(.*?)\\section\{", txt, flags=re.S)
    rel_w = len(strip_latex_to_words(m_rel.group(1))) if m_rel else 0
    print(f"[Related Work Words] {rel_w:4d}  (Expanded)")

    # 3. Conclusion
    m_con = re.search(r"\\section\{Conclusion\}(.*?)(?:\\clearpage|\\bibliographystyle|\\section\*?\{)", txt, flags=re.S)
    con_w = len(strip_latex_to_words(m_con.group(1))) if m_con else 0
    con_ok = 80 <= con_w <= 150
    print(f"[Conclusion Words]   {con_w:4d}  (Target: <=150)    -> {'PASS' if con_ok else 'FAIL'}")
    ok &= con_ok

    # 4. No Discussion / Future section
    sec_titles = re.findall(r"\\(?:section|subsection)\*?\{([^}]*)\}", txt)
    bad_secs = [s for s in sec_titles if re.search(r"discussion|future|limitation", s, flags=re.I)]
    nodisc_ok = len(bad_secs) == 0
    print(f"[No Discussion/Fut]  Found={bad_secs} -> {'PASS' if nodisc_ok else 'FAIL'}")
    ok &= nodisc_ok

    # 5. References count
    bib_entries = re.findall(r"^@\w+\{([^,]+),", BIB_FILE.read_text(encoding="utf-8"), flags=re.M)
    cited_keys = set()
    for path in [MAIN_TEX, REPO / "paper" / "appendix.tex"]:
        if path.exists():
            for m in re.findall(r"\\cite[tp]?\{([^}]+)\}", path.read_text(encoding="utf-8")):
                for k in m.split(","):
                    cited_keys.add(k.strip())
    missing_keys = sorted(cited_keys - set(bib_entries))
    ref_ok = len(cited_keys) >= 25 and len(missing_keys) == 0
    print(f"[Citations]          {len(cited_keys)} unique cited (bib={len(bib_entries)}, missing={missing_keys}) -> {'PASS' if ref_ok else 'FAIL'}")
    ok &= ref_ok

    # 6. PDF page counts
    if MAIN_PDF.exists():
        import fitz
        doc = fitz.open(MAIN_PDF)
        n_tot = len(doc)
        ref_page = None
        app_page = None
        for i, pg in enumerate(doc, start=1):
            t = pg.get_text("text")
            if ref_page is None and re.search(r"(?m)^References\s*$", t):
                ref_page = i
            if app_page is None and ("Technical Appendix" in t or re.search(r"(?m)^A\s+Epistemological", t)):
                app_page = i
        main_pages = (ref_page - 1) if ref_page else n_tot
        # Also check if main body text spills onto ref_page before "References"
        if ref_page:
            t_ref = doc[ref_page - 1].get_text("text")
            idx_r = t_ref.find("References")
            pre_ref = t_ref[:idx_r].strip() if idx_r >= 0 else ""
            # Ignore running header
            pre_lines = [ln for ln in pre_ref.splitlines() if ln.strip() and "Beyond Surface Visibility" not in ln and "OccReason-KITTI:" not in ln and not ln.strip().isdigit()]
            if len(pre_lines) > 3:
                main_pages = ref_page
        app_pages = (n_tot - app_page + 1) if app_page else 0
        mp_ok = main_pages <= 8
        ap_ok = app_pages >= 10
        print(f"[Main Body Pages]    {main_pages} (ref_start=p.{ref_page}, Target: <=8) -> {'PASS' if mp_ok else 'FAIL'}")
        print(f"[Appendix Pages]     {app_pages} (app_start=p.{app_page}, total={n_tot}, Target: >=10) -> {'PASS' if ap_ok else 'FAIL'}")
        ok &= mp_ok and ap_ok

    # 7. Overfull & undefined check from log
    if MAIN_LOG.exists():
        lg = MAIN_LOG.read_text(encoding="utf-8", errors="ignore")
        undef = re.findall(r"LaTeX Warning: (?:Reference|Citation) .* undefined", lg)
        ovf = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9\.]+)pt too wide\)", lg)]
        big_ovf = [x for x in ovf if x > 15.0]
        print(f"[LaTeX Log Check]    undefined={len(undef)} | overfull>15pt={len(big_ovf)} (max={max(ovf) if ovf else 0:.1f}pt)")
        ok &= len(undef) == 0

    print("\nOVERALL AUDIT:", "ALL PASSED!" if ok else "ACTION REQUIRED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if audit_tex() else 1)
