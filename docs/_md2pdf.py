"""
_md2pdf.py
==========
Reusable Markdown -> PDF renderer (pure reportlab, no external binaries).

Public API:
    render(src_md, out_pdf, *, doc_title, header_label, footer_label)

Supported markdown features:
    * # ## ### #### headings (H1 starts a new page after the first one)
    * paragraphs, hard wraps preserved between blocks
    * bullet lists (- * +) and numbered lists (1. 2. ...)
    * GFM pipe tables (header + |---|---| separator)
    * fenced code blocks (```)  — mermaid blocks render as an amber callout
      followed by the raw diagram source
    * blockquotes (>)
    * horizontal rules (---  ***  ___)
    * inline: `code`, **bold**, *italic*, [text](url)
      (anchor links #foo degrade to plain text)
"""
from __future__ import annotations

import html
import re
from pathlib import Path

from reportlab.lib.colors import HexColor, white
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# --- brand palette ----------------------------------------------------------
BRAND = HexColor("#0B3D91")
ACCENT = HexColor("#1FA2FF")
GRAY = HexColor("#444444")
LIGHT = HexColor("#F4F6F8")
BORDER = HexColor("#D0D7DE")
QUOTE_BG = HexColor("#EEF6FF")
ZEBRA = HexColor("#F7F9FC")

# --- styles -----------------------------------------------------------------
_ss = getSampleStyleSheet()
BODY = ParagraphStyle(
    "Body", parent=_ss["BodyText"], fontName="Helvetica",
    fontSize=9.5, leading=12.5, spaceAfter=4, textColor=HexColor("#1a1a1a"),
    alignment=TA_LEFT,
)
H1 = ParagraphStyle(
    "H1", parent=BODY, fontName="Helvetica-Bold", fontSize=20, leading=24,
    textColor=BRAND, spaceBefore=14, spaceAfter=8, keepWithNext=True,
)
H2 = ParagraphStyle(
    "H2", parent=BODY, fontName="Helvetica-Bold", fontSize=14, leading=18,
    textColor=BRAND, spaceBefore=12, spaceAfter=6, keepWithNext=True,
)
H3 = ParagraphStyle(
    "H3", parent=BODY, fontName="Helvetica-Bold", fontSize=11.5, leading=14,
    textColor=ACCENT, spaceBefore=10, spaceAfter=4, keepWithNext=True,
)
H4 = ParagraphStyle(
    "H4", parent=BODY, fontName="Helvetica-Bold", fontSize=10.5, leading=13,
    textColor=ACCENT, spaceBefore=8, spaceAfter=3, keepWithNext=True,
)
QUOTE = ParagraphStyle(
    "Quote", parent=BODY, fontSize=9, leading=12,
    leftIndent=10, rightIndent=4, spaceBefore=4, spaceAfter=4,
    backColor=QUOTE_BG, borderColor=ACCENT, borderWidth=0, borderPadding=4,
    textColor=GRAY,
)
CODE = ParagraphStyle(
    "Code", parent=BODY, fontName="Courier", fontSize=8, leading=10.5,
    backColor=LIGHT, borderColor=BORDER, borderWidth=0.5, borderPadding=4,
    spaceBefore=3, spaceAfter=6, textColor=HexColor("#222"),
)
NOTE = ParagraphStyle(
    "Note", parent=BODY, fontSize=8.5, leading=11, textColor=GRAY,
    backColor=HexColor("#FFF8E1"), borderColor=HexColor("#FFC107"),
    borderWidth=0.5, borderPadding=4, spaceBefore=3, spaceAfter=6,
)
TABLE_HEADER = ParagraphStyle(
    "TableHeader", parent=BODY, fontName="Helvetica-Bold",
    fontSize=8.5, leading=11, textColor=white,
)
TABLE_CELL = ParagraphStyle(
    "TableCell", parent=BODY, fontSize=8.5, leading=11,
)

H_STYLES = {1: H1, 2: H2, 3: H3, 4: H4}


# ---------------------------------------------------------------------------
# Inline markdown -> reportlab mini-HTML
# ---------------------------------------------------------------------------
def inline(text: str) -> str:
    """Convert markdown inline syntax to reportlab paragraph mini-HTML.

    Strategy: extract code spans and links FIRST into placeholders so the
    bold/italic regexes don't accidentally match inside them.
    """
    placeholders: list[str] = []

    def _stash(replacement: str) -> str:
        token = f"\x00{len(placeholders)}\x00"
        placeholders.append(replacement)
        return token

    def _code_sub(m: re.Match) -> str:
        body = html.escape(m.group(1), quote=False)
        return _stash(
            f'<font face="Courier" backColor="#F4F6F8"> {body} </font>'
        )

    s = re.sub(r"`([^`]+?)`", _code_sub, text)

    def _link_sub(m: re.Match) -> str:
        label = html.escape(m.group(1), quote=False)
        url = m.group(2).strip()
        if url.startswith("#"):
            return _stash(label)
        url_esc = html.escape(url, quote=True)
        return _stash(
            f'<link href="{url_esc}" color="#0B3D91">{label}</link>'
        )

    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _link_sub, s)
    s = html.escape(s, quote=False)
    # bold + italic (italic uses *...* only -- _..._ would mangle snake_case)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<!\*)\*(?!\*)([^*\n]+?)\*(?!\*)", r"<i>\1</i>", s)

    def _restore(m: re.Match) -> str:
        return placeholders[int(m.group(1))]

    s = re.sub(r"\x00(\d+)\x00", _restore, s)
    return s


def P(text: str, style: ParagraphStyle = BODY) -> Paragraph:
    return Paragraph(inline(text), style)


# ---------------------------------------------------------------------------
# Block helpers
# ---------------------------------------------------------------------------
def code_block(text: str) -> Paragraph:
    lines: list[str] = []
    for raw in text.splitlines():
        while len(raw) > 100:
            lines.append(raw[:100])
            raw = raw[100:]
        lines.append(raw)
    wrapped = "\n".join(lines)
    safe = html.escape(wrapped, quote=False).replace("\n", "<br/>")
    safe = re.sub(
        r"^( +)",
        lambda m: "&nbsp;" * len(m.group(1)),
        safe,
        flags=re.MULTILINE,
    )
    return Paragraph(f'<font face="Courier" size="8">{safe}</font>', CODE)


def mermaid_placeholder(body: str) -> KeepTogether:
    note = Paragraph(
        '<b>Mermaid diagram</b> &nbsp;·&nbsp; render the markdown source in '
        'VS Code for the live graph. Raw text follows.',
        NOTE,
    )
    src = code_block(body)
    return KeepTogether([note, Spacer(1, 2), src])


def _split_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def md_table(header: list[str], rows: list[list[str]], avail_width: float) -> Table:
    n_cols = len(header)
    rows = [
        r + [""] * (n_cols - len(r)) if len(r) < n_cols else r[:n_cols]
        for r in rows
    ]
    data = [[Paragraph(inline(c), TABLE_HEADER) for c in header]]
    for r in rows:
        data.append([Paragraph(inline(c), TABLE_CELL) for c in r])
    col_w = [avail_width / n_cols] * n_cols
    tbl = Table(data, colWidths=col_w, repeatRows=1, hAlign="LEFT")
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), BRAND),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    for i in range(2, len(data), 2):
        style.append(("BACKGROUND", (0, i), (-1, i), ZEBRA))
    tbl.setStyle(TableStyle(style))
    return tbl


# ---------------------------------------------------------------------------
# Markdown -> flowable list
# ---------------------------------------------------------------------------
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.*?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^```\s*(\S*)\s*$")
_HR_RE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")
_ULI_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_OLI_RE = re.compile(r"^(\s*)(\d+)\.\s+(.*)$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")
_QUOTE_RE = re.compile(r"^>\s?(.*)$")


def parse_markdown(md: str, avail_width: float) -> list:
    lines = md.splitlines()
    flow: list = []
    i = 0
    n = len(lines)

    def flush_paragraph(buf: list[str]) -> None:
        if not buf:
            return
        text = " ".join(s.strip() for s in buf).strip()
        if text:
            flow.append(P(text))

    def flush_quote(buf: list[str]) -> None:
        if not buf:
            return
        text = " ".join(s.strip() for s in buf).strip()
        if text:
            flow.append(Paragraph(inline(text), QUOTE))

    while i < n:
        line = lines[i]

        m = _FENCE_RE.match(line)
        if m:
            lang = m.group(1).lower()
            i += 1
            body_lines: list[str] = []
            while i < n and not _FENCE_RE.match(lines[i]):
                body_lines.append(lines[i])
                i += 1
            i += 1
            body = "\n".join(body_lines)
            if lang == "mermaid":
                flow.append(mermaid_placeholder(body))
            else:
                flow.append(code_block(body))
            continue

        m = _HEADING_RE.match(line)
        if m:
            level = len(m.group(1))
            title = m.group(2).strip()
            if level == 1 and any(
                isinstance(f, (Paragraph, Table)) for f in flow
            ):
                flow.append(PageBreak())
            flow.append(P(title, H_STYLES.get(level, H4)))
            i += 1
            continue

        if _HR_RE.match(line):
            flow.append(Spacer(1, 4))
            flow.append(
                HRFlowable(
                    width="100%", thickness=0.5, color=BORDER,
                    spaceBefore=0, spaceAfter=4,
                )
            )
            i += 1
            continue

        if _QUOTE_RE.match(line):
            buf: list[str] = []
            while i < n and _QUOTE_RE.match(lines[i]):
                buf.append(_QUOTE_RE.match(lines[i]).group(1))
                i += 1
            flush_quote(buf)
            continue

        if (
            "|" in line
            and i + 1 < n
            and _TABLE_SEP_RE.match(lines[i + 1])
        ):
            header = _split_row(line)
            i += 2
            body_rows: list[list[str]] = []
            while i < n and "|" in lines[i] and lines[i].strip():
                body_rows.append(_split_row(lines[i]))
                i += 1
            flow.append(md_table(header, body_rows, avail_width))
            flow.append(Spacer(1, 4))
            continue

        if _ULI_RE.match(line):
            items = []
            while i < n and _ULI_RE.match(lines[i]):
                txt = _ULI_RE.match(lines[i]).group(2)
                j = i + 1
                while (
                    j < n
                    and lines[j].strip()
                    and not _ULI_RE.match(lines[j])
                    and not _OLI_RE.match(lines[j])
                    and not _HEADING_RE.match(lines[j])
                    and not _FENCE_RE.match(lines[j])
                    and not lines[j].startswith(">")
                    and "|" not in lines[j]
                ):
                    txt += " " + lines[j].strip()
                    j += 1
                items.append(
                    ListItem(P(txt), leftIndent=10, bulletColor=BRAND)
                )
                i = j
            flow.append(
                ListFlowable(
                    items, bulletType="bullet", start="•",
                    leftIndent=14, bulletFontSize=8,
                )
            )
            flow.append(Spacer(1, 2))
            continue

        if _OLI_RE.match(line):
            items = []
            while i < n and _OLI_RE.match(lines[i]):
                txt = _OLI_RE.match(lines[i]).group(3)
                j = i + 1
                while (
                    j < n
                    and lines[j].strip()
                    and not _ULI_RE.match(lines[j])
                    and not _OLI_RE.match(lines[j])
                    and not _HEADING_RE.match(lines[j])
                    and not _FENCE_RE.match(lines[j])
                    and not lines[j].startswith(">")
                    and "|" not in lines[j]
                ):
                    txt += " " + lines[j].strip()
                    j += 1
                items.append(ListItem(P(txt), leftIndent=10))
                i = j
            flow.append(
                ListFlowable(
                    items, bulletType="1", leftIndent=18, bulletFontSize=9,
                )
            )
            flow.append(Spacer(1, 2))
            continue

        if line.strip() == "":
            i += 1
            continue

        buf = [line]
        i += 1
        while i < n:
            nxt = lines[i]
            if (
                nxt.strip() == ""
                or _HEADING_RE.match(nxt)
                or _FENCE_RE.match(nxt)
                or _HR_RE.match(nxt)
                or _ULI_RE.match(nxt)
                or _OLI_RE.match(nxt)
                or nxt.startswith(">")
                or (
                    "|" in nxt
                    and i + 1 < n
                    and _TABLE_SEP_RE.match(lines[i + 1])
                )
            ):
                break
            buf.append(nxt)
            i += 1
        flush_paragraph(buf)

    return flow


# ---------------------------------------------------------------------------
# Public render function
# ---------------------------------------------------------------------------
def _make_page_decorator(header_left: str, header_right: str, footer_left: str):
    def _on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(GRAY)
        canvas.drawString(15 * mm, 10 * mm, footer_left)
        canvas.drawRightString(A4[0] - 15 * mm, 10 * mm, f"Page {doc.page}")
        # Top brand bar
        canvas.setStrokeColor(BRAND)
        canvas.setLineWidth(1.2)
        canvas.line(15 * mm, A4[1] - 14 * mm, A4[0] - 15 * mm, A4[1] - 14 * mm)
        canvas.setFont("Helvetica-Bold", 8)
        canvas.setFillColor(BRAND)
        canvas.drawString(15 * mm, A4[1] - 12 * mm, header_left)
        canvas.drawRightString(A4[0] - 15 * mm, A4[1] - 12 * mm, header_right)
        canvas.restoreState()
    return _on_page


def render(
    src_md: Path,
    out_pdf: Path,
    *,
    doc_title: str,
    header_label: str,
    footer_label: str,
    author: str = "Weld Defect AWS Project",
) -> None:
    """Render a markdown file to a styled PDF."""
    src_md = Path(src_md)
    out_pdf = Path(out_pdf)

    md_text = src_md.read_text(encoding="utf-8")

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=15 * mm, rightMargin=15 * mm,
        topMargin=20 * mm, bottomMargin=18 * mm,
        title=doc_title,
        author=author,
    )
    avail_width = A4[0] - 30 * mm

    story = parse_markdown(md_text, avail_width)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    on_page = _make_page_decorator(
        header_left="WELD DEFECT DETECTION  ·  AWS",
        header_right=header_label,
        footer_left=footer_label,
    )
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
