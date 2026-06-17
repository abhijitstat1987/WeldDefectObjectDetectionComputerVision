"""Thin wrapper: build docs/ARCHITECTURE.pdf from docs/ARCHITECTURE.md.

Heavy lifting lives in docs/_md2pdf.py so the same renderer powers every PDF
in this folder (project overview, deployment guide, guidelines, etc).

Run:
    python -m docs.generate_architecture_pdf
"""
from __future__ import annotations
from pathlib import Path

from docs._md2pdf import render

DOCS_DIR = Path(__file__).resolve().parent


def main() -> None:
    src = DOCS_DIR / "ARCHITECTURE.md"
    out = DOCS_DIR / "ARCHITECTURE.pdf"
    render(
        src, out,
        doc_title="Weld Defect Detection — Architecture",
        header_label="Architecture & Runbook",
        footer_label="Weld Defect Detection  -  End-to-End Technical Documentation",
    )
    print(f"OK  ->  {out}  ({out.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
