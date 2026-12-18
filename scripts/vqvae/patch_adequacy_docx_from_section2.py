"""Patch adequacy report.docx from section 2 onward, keeping manual §0–1 edits.

Reads the current Word file (manual edits in Cohorts / Reconstruction) and
rebuilds only from \"2. Topic occupation\" using report.md + figures.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "vq-vae" / "adequacy_external_pretraining"
SECTION2 = "2. Topic occupation"

FIGURES = {
    "2. Topic occupation": ("fig_topic_occupation.png", "Figure 2. Mean topic occupation of full-sequence LDA mixes (equal weight per patient)."),
    "3. Vocabulary use": ("fig_vocabulary_vs_duration.png", "Figure 3. Effective number of codes against observed duration."),
    "Days covered by the most used day-types": (
        "fig_daytype_coverage.png",
        "Figure 4. Share of observed days covered by each cohort's own most used day-types.",
    ),
    "The 25 day-types with the highest mean share": (
        "fig_daytype_top25.png",
        "Figure 5. Share of observed days (%) in the 25 day-types with the highest mean occupation. The number beside each code is how many cohorts place it in their own top 25.",
    ),
}


def parse_markdown_from_section(markdown_path: Path, section_title: str) -> list[tuple[str, object]]:
    lines = markdown_path.read_text(encoding="utf-8").splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.strip() == f"## {section_title}":
            start = i
            break
    if start is None:
        raise SystemExit(f"Section '{section_title}' not found in {markdown_path}")

    blocks: list[tuple[str, object]] = []
    paragraph: list[str] = []
    table_rows: list[list[str]] = []

    def flush_paragraph() -> None:
        text = " ".join(part.strip() for part in paragraph).strip()
        paragraph.clear()
        if text:
            blocks.append(("p", text))

    def flush_table() -> None:
        if table_rows:
            blocks.append(("table", [row[:] for row in table_rows]))
            table_rows.clear()

    for raw in lines[start:]:
        line = raw.rstrip()
        if line.startswith("|"):
            flush_paragraph()
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if cells and set("".join(cells)) <= set("-: "):
                continue
            table_rows.append(cells)
            continue
        flush_table()
        if line.startswith("## "):
            flush_paragraph()
            blocks.append(("h2", line[3:].strip()))
        elif not line.strip():
            flush_paragraph()
        else:
            paragraph.append(line.strip())
    flush_paragraph()
    flush_table()
    return blocks


def shade(cell, color: str) -> None:
    props = cell._tc.get_or_add_tcPr()
    fill = OxmlElement("w:shd")
    fill.set(qn("w:val"), "clear")
    fill.set(qn("w:color"), "auto")
    fill.set(qn("w:fill"), color)
    props.append(fill)


def set_cell_border(cell) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        node = OxmlElement(f"w:{edge}")
        node.set(qn("w:val"), "single")
        node.set(qn("w:sz"), "4")
        node.set(qn("w:space"), "0")
        node.set(qn("w:color"), "BFB8AE")
        borders.append(node)
    tc_pr.append(borders)


def clear_after_heading(document: Document, heading_text: str) -> None:
    """Remove body elements after the paragraph whose text equals heading_text."""
    body = document.element.body
    children = list(body)
    cut = None
    for i, child in enumerate(children):
        if child.tag != qn("w:p"):
            continue
        texts = [node.text or "" for node in child.iter(qn("w:t"))]
        if "".join(texts).strip() == heading_text:
            cut = i + 1
            break
    if cut is None:
        raise SystemExit(f"Heading '{heading_text}' not found in the Word document")
    # Keep sectPr (usually last)
    for child in children[cut:]:
        if child.tag == qn("w:sectPr"):
            continue
        body.remove(child)


def append_blocks(document: Document, blocks: list[tuple[str, object]], figure_dir: Path) -> None:
    for kind, payload in blocks:
        if kind == "h2":
            p = document.add_paragraph()
            run = p.add_run(str(payload))
            run.bold = True
            run.font.size = Pt(14)
            run.font.color.rgb = RGBColor(0x1C, 0x1B, 0x19)
            if str(payload) in FIGURES:
                name, caption = FIGURES[str(payload)]
                path = figure_dir / name
                if path.exists():
                    document.add_picture(str(path), width=Inches(6.2))
                    cap = document.add_paragraph()
                    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    cr = cap.add_run(caption)
                    cr.italic = True
                    cr.font.size = Pt(9)
                    cr.font.color.rgb = RGBColor(0x5A, 0x54, 0x4A)
            continue
        if kind == "p":
            p = document.add_paragraph(str(payload))
            for run in p.runs:
                run.font.size = Pt(11)
                run.font.color.rgb = RGBColor(0x1C, 0x1B, 0x19)
            continue
        rows = payload
        table = document.add_table(rows=len(rows), cols=len(rows[0]))
        table.autofit = True
        for r_index, row in enumerate(rows):
            for c_index, value in enumerate(row):
                cell = table.cell(r_index, c_index)
                cell.text = value
                set_cell_border(cell)
                if r_index == 0:
                    shade(cell, "EEE8E1")
                    for paragraph in cell.paragraphs:
                        for run in paragraph.runs:
                            run.bold = True
                            run.font.size = Pt(9)
                else:
                    for paragraph in cell.paragraphs:
                        for run in paragraph.runs:
                            run.font.size = Pt(9)
        document.add_paragraph("")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docx", type=Path, default=OUT / "report.docx")
    parser.add_argument("--markdown", type=Path, default=OUT / "report.md")
    parser.add_argument("--backup", type=Path, default=OUT / "report_manual_sec01_backup.docx")
    args = parser.parse_args()

    source = args.backup if args.backup.exists() else args.docx
    document = Document(str(source))
    # Ensure the live doc starts from the preserved backup.
    if source.resolve() != args.docx.resolve():
        document.save(str(args.docx))
        document = Document(str(args.docx))

    clear_after_heading(document, SECTION2)
    # Heading already present; insert its figure, then the rest without repeating the h2.
    blocks = parse_markdown_from_section(args.markdown, SECTION2)
    if blocks and blocks[0] == ("h2", SECTION2):
        blocks = blocks[1:]
    fig_name, fig_caption = FIGURES[SECTION2]
    fig_path = args.markdown.parent / fig_name
    if fig_path.exists():
        document.add_picture(str(fig_path), width=Inches(6.2))
        cap = document.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cr = cap.add_run(fig_caption)
        cr.italic = True
        cr.font.size = Pt(9)
        cr.font.color.rgb = RGBColor(0x5A, 0x54, 0x4A)
    append_blocks(document, blocks, args.markdown.parent)
    document.save(str(args.docx))
    print(f"Patched {args.docx} from {args.markdown} (kept §0–1 from {source.name})")


if __name__ == "__main__":
    main()
