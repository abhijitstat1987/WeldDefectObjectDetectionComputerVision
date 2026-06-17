"""Build every markdown doc in docs/ into its PDF sibling.

Usage:
    python -m docs.generate_all_docs
"""
from __future__ import annotations
from pathlib import Path

from docs._md2pdf import render

DOCS_DIR = Path(__file__).resolve().parent

# md_filename -> (out pdf, doc title, top-right header, footer text)
DOCS = [
    (
        "PROJECT_OVERVIEW.md", "PROJECT_OVERVIEW.pdf",
        "Weld Defect Detection — Project Overview",
        "Project Overview",
        "Weld Defect Detection  -  Project Overview",
    ),
    (
        "ARCHITECTURE.md", "ARCHITECTURE.pdf",
        "Weld Defect Detection — Architecture",
        "Architecture & Runbook",
        "Weld Defect Detection  -  End-to-End Technical Documentation",
    ),
    (
        "DEPLOYMENT_GUIDE.md", "DEPLOYMENT_GUIDE.pdf",
        "Weld Defect Detection — Deployment Guide (new AWS account)",
        "Deployment Guide",
        "Weld Defect Detection  -  Deploy on a New AWS Account",
    ),
    (
        "GUIDELINES.md", "GUIDELINES.pdf",
        "Weld Defect Detection — Project Guidelines",
        "Project Guidelines",
        "Weld Defect Detection  -  Coding / Security / Ops Guidelines",
    ),
]


def main() -> None:
    for md_name, pdf_name, title, header, footer in DOCS:
        src = DOCS_DIR / md_name
        out = DOCS_DIR / pdf_name
        if not src.exists():
            print(f"skip  {md_name}  (source missing)")
            continue
        render(
            src, out,
            doc_title=title,
            header_label=header,
            footer_label=footer,
        )
        print(f"OK    {pdf_name}  ({out.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
