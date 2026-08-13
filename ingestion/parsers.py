from __future__ import annotations

import csv
import io
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class BlockType(str, Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"
    SLIDE = "slide"
    IMAGE = "image"     # OCR text or vision caption
    CODE = "code"


@dataclass
class Block:
    """One structural unit of a document."""
    text: str
    type: BlockType
    # Where this block came from, for citations later.
    page: Optional[int] = None          # pdf page / slide number / sheet index
    section: Optional[str] = None       # nearest heading above this block
    heading_level: Optional[int] = None # 1..6 for headings
    meta: dict = field(default_factory=dict)

    def clean(self) -> "Block":
        self.text = self.text.strip()
        return self


# --------------------------------------------------------------------------- #
# Legacy-format conversion (.doc -> .docx, .ppt -> .pptx) via LibreOffice.
# These old binary formats have no reliable pure-Python parser, so we convert
# them first and then fall through to the modern parser.
# --------------------------------------------------------------------------- #
def _convert_legacy(path: str, target_ext: str) -> str:
    """Convert .doc/.ppt to .docx/.pptx using headless LibreOffice."""
    out_dir = tempfile.mkdtemp()
    subprocess.run(
        ["libreoffice", "--headless", "--convert-to", target_ext,
         "--outdir", out_dir, path],
        check=True, timeout=120,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    base = os.path.splitext(os.path.basename(path))[0]
    return os.path.join(out_dir, f"{base}.{target_ext}")


# --------------------------------------------------------------------------- #
# Per-format parsers
# --------------------------------------------------------------------------- #
def parse_pdf(path: str) -> list[Block]:
    """PDF: extract text per page, keep page numbers for citations."""
    import fitz  # PyMuPDF

    blocks: list[Block] = []
    doc = fitz.open(path)
    for page_index, page in enumerate(doc, start=1):
        text = page.get_text("text")
        if not text.strip():
            # Likely a scanned page -> OCR fallback.
            blocks.extend(_ocr_pdf_page(page, page_index))
            continue
        # Split page text into paragraphs on blank lines. Heading detection is
        # heuristic here (short line, no terminal period); real docs vary.
        for para in _split_paragraphs(text):
            btype = BlockType.HEADING if _looks_like_heading(para) else BlockType.PARAGRAPH
            blocks.append(Block(text=para, type=btype, page=page_index).clean())
    doc.close()
    return blocks


def _ocr_pdf_page(page, page_index: int) -> list[Block]:
    """OCR a scanned PDF page by rasterizing then running Tesseract."""
    import fitz
    import pytesseract
    from PIL import Image

    pix = page.get_pixmap(dpi=200)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    text = pytesseract.image_to_string(img)
    if not text.strip():
        return []
    return [Block(text=text, type=BlockType.PARAGRAPH, page=page_index,
                  meta={"ocr": True}).clean()]


def parse_docx(path: str) -> list[Block]:
    """DOCX: walk paragraphs and tables in document order, keep heading styles."""
    from docx import Document
    from docx.document import Document as _Doc
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(path)
    blocks: list[Block] = []
    current_section: Optional[str] = None

    # Iterate body children in order so tables stay positioned correctly.
    for child in doc.element.body.iterchildren():
        if child.tag.endswith("}p"):
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name or "").lower()
            if style.startswith("heading"):
                level = _heading_level_from_style(style)
                current_section = text
                blocks.append(Block(text=text, type=BlockType.HEADING,
                                    heading_level=level, section=current_section))
            else:
                btype = BlockType.LIST_ITEM if style.startswith("list") else BlockType.PARAGRAPH
                blocks.append(Block(text=text, type=btype, section=current_section))
        elif child.tag.endswith("}tbl"):
            table = Table(child, doc)
            blocks.append(_docx_table_to_block(table, current_section))

    return [b.clean() for b in blocks if b.text.strip()]


def _docx_table_to_block(table, section: Optional[str]) -> Block:
    rows = []
    for row in table.rows:
        cells = [c.text.strip() for c in row.cells]
        rows.append(" | ".join(cells))
    return Block(text="\n".join(rows), type=BlockType.TABLE, section=section)


def parse_pptx(path: str) -> list[Block]:
    """PPTX: one block per slide, concatenating its text frames."""
    from pptx import Presentation

    prs = Presentation(path)
    blocks: list[Block] = []
    for slide_index, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    line = "".join(run.text for run in para.runs).strip()
                    if line:
                        parts.append(line)
        if parts:
            blocks.append(Block(text="\n".join(parts), type=BlockType.SLIDE,
                                page=slide_index,
                                section=f"Slide {slide_index}").clean())
    return blocks


def parse_xlsx(path: str) -> list[Block]:
    """
    XLSX: emit one TABLE block per group of rows, repeating the header in each
    group so every chunk is self-contained. Spreadsheets are NOT prose -- don't
    let them be chunked like paragraphs.
    """
    from openpyxl import load_workbook

    wb = load_workbook(path, read_only=True, data_only=True)
    blocks: list[Block] = []
    ROWS_PER_BLOCK = 40

    for sheet_index, ws in enumerate(wb.worksheets):
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            continue
        header = rows[0]
        header_line = " | ".join("" if c is None else str(c) for c in header)
        body = rows[1:]
        for start in range(0, len(body), ROWS_PER_BLOCK):
            group = body[start:start + ROWS_PER_BLOCK]
            lines = [header_line]
            for r in group:
                lines.append(" | ".join("" if c is None else str(c) for c in r))
            blocks.append(Block(
                text="\n".join(lines),
                type=BlockType.TABLE,
                page=sheet_index + 1,
                section=ws.title,
                meta={"sheet": ws.title, "row_start": start + 2},
            ).clean())
    wb.close()
    return blocks


def parse_csv(path: str) -> list[Block]:
    """CSV: same row-group strategy as xlsx, header repeated per block."""
    blocks: list[Block] = []
    ROWS_PER_BLOCK = 40
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = list(csv.reader(f))
    if not reader:
        return blocks
    header = reader[0]
    header_line = " | ".join(header)
    body = reader[1:]
    for start in range(0, len(body), ROWS_PER_BLOCK):
        group = body[start:start + ROWS_PER_BLOCK]
        lines = [header_line] + [" | ".join(r) for r in group]
        blocks.append(Block(text="\n".join(lines), type=BlockType.TABLE,
                            meta={"row_start": start + 2}).clean())
    return blocks


def parse_markdown(path: str) -> list[Block]:
    """Markdown: headings become HEADING blocks, everything else PARAGRAPH."""
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()

    blocks: list[Block] = []
    current_section: Optional[str] = None
    in_code = False
    buf: list[str] = []

    def flush():
        nonlocal buf
        joined = "\n".join(buf).strip()
        if joined:
            blocks.append(Block(text=joined, type=BlockType.PARAGRAPH,
                                section=current_section).clean())
        buf = []

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            buf.append(line)
            if not in_code:  # closing fence
                joined = "\n".join(buf).strip()
                blocks.append(Block(text=joined, type=BlockType.CODE,
                                    section=current_section).clean())
                buf = []
            continue
        if not in_code and line.lstrip().startswith("#"):
            flush()
            level = len(line) - len(line.lstrip("#"))
            heading = line.lstrip("#").strip()
            current_section = heading
            blocks.append(Block(text=heading, type=BlockType.HEADING,
                                heading_level=level, section=heading))
            continue
        buf.append(line)
    flush()
    return blocks


def parse_txt(path: str) -> list[Block]:
    """Plain text: split on blank lines into paragraph blocks."""
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    return [Block(text=p, type=BlockType.PARAGRAPH).clean()
            for p in _split_paragraphs(text)]


def parse_image(path: str) -> list[Block]:
    """
    Image: extract text two ways and keep both, because they answer different
    questions. OCR gives literal text (good for 'what does the label say');
    a vision caption (optional, via an LLM) describes charts/diagrams.
    Here we do OCR only; wire the vision call in if you want richer captions.
    """
    import pytesseract
    from PIL import Image

    img = Image.open(path)
    ocr_text = pytesseract.image_to_string(img).strip()
    blocks: list[Block] = []
    if ocr_text:
        blocks.append(Block(text=ocr_text, type=BlockType.IMAGE,
                            meta={"source": "ocr"}).clean())
    # Optional: append a vision-model caption block here.
    # caption = vision_caption(path)
    # blocks.append(Block(text=caption, type=BlockType.IMAGE,
    #                     meta={"source": "vision"}))
    return blocks


# --------------------------------------------------------------------------- #
# Dispatch
# --------------------------------------------------------------------------- #
_PARSERS = {
    "pdf": parse_pdf,
    "txt": parse_txt,
    "md": parse_markdown,
    "csv": parse_csv,
    "docx": parse_docx,
    "xlsx": parse_xlsx,
    "pptx": parse_pptx,
    "jpg": parse_image,
    "jpeg": parse_image,
    "png": parse_image,
    "webp": parse_image,
}


def parse(path: str, file_type: str) -> list[Block]:
    """Entry point: route a file to its parser, converting legacy formats first."""
    ft = file_type.lower().lstrip(".")

    if ft == "doc":
        path = _convert_legacy(path, "docx")
        ft = "docx"
    elif ft == "ppt":
        path = _convert_legacy(path, "pptx")
        ft = "pptx"

    if ft not in _PARSERS:
        raise ValueError(f"Unsupported file type: {file_type}")

    blocks = _PARSERS[ft](path)
    return [b for b in blocks if b.text.strip()]


# --------------------------------------------------------------------------- #
# Small heuristics shared across parsers
# --------------------------------------------------------------------------- #
def _split_paragraphs(text: str) -> list[str]:
    """Split on one-or-more blank lines."""
    parts, buf = [], []
    for line in text.splitlines():
        if line.strip():
            buf.append(line.strip())
        elif buf:
            parts.append(" ".join(buf))
            buf = []
    if buf:
        parts.append(" ".join(buf))
    return parts


def _looks_like_heading(line: str) -> bool:
    """Cheap heading heuristic for formats without style info (e.g. PDF)."""
    words = line.split()
    return (
        len(words) <= 12
        and not line.endswith((".", ",", ";", ":"))
        and (line.istitle() or line.isupper() or len(words) <= 6)
    )


def _heading_level_from_style(style: str) -> int:
    for ch in style:
        if ch.isdigit():
            return int(ch)
    return 1