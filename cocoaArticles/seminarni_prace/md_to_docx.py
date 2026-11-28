"""Convert seminarni_prace.md → seminarni_prace.docx with embedded images and tables."""
import re
from pathlib import Path

from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

HERE = Path(__file__).resolve().parent
MD = HERE / "seminarni_prace.md"
OUT = HERE / "seminarni_prace.docx"


def add_inline_formatting(paragraph, text: str):
    """Convert **bold**, *italic*, `code`, and [text](url) to runs."""
    pattern = re.compile(
        r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[[^\]]+\]\([^)]+\))"
    )
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            paragraph.add_run(text[pos:m.start()])
        token = m.group()
        if token.startswith("**") and token.endswith("**"):
            r = paragraph.add_run(token[2:-2]); r.bold = True
        elif token.startswith("*") and token.endswith("*"):
            r = paragraph.add_run(token[1:-1]); r.italic = True
        elif token.startswith("`") and token.endswith("`"):
            r = paragraph.add_run(token[1:-1])
            r.font.name = "Consolas"; r.font.size = Pt(10)
        elif token.startswith("["):
            m2 = re.match(r"\[([^\]]+)\]\(([^)]+)\)", token)
            if m2:
                r = paragraph.add_run(m2.group(1))
                r.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
                r.font.underline = True
        pos = m.end()
    if pos < len(text):
        paragraph.add_run(text[pos:])


def parse_table_block(lines: list[str]) -> list[list[str]]:
    """Parse pipe-table lines into rows of cells."""
    rows = []
    for ln in lines:
        s = ln.strip()
        if not s.startswith("|"):
            continue
        # skip separator |---|---|
        cells = [c.strip() for c in s.strip("|").split("|")]
        if all(re.match(r"^:?-+:?$", c) for c in cells):
            continue
        rows.append(cells)
    return rows


def main():
    doc = Document()
    # base style
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    lines = MD.read_text(encoding="utf-8").splitlines()
    i = 0
    in_code_block = False
    code_buffer: list[str] = []

    while i < len(lines):
        line = lines[i]

        # code fences
        if line.strip().startswith("```"):
            if in_code_block:
                p = doc.add_paragraph()
                r = p.add_run("\n".join(code_buffer))
                r.font.name = "Consolas"; r.font.size = Pt(9)
                code_buffer = []
                in_code_block = False
            else:
                in_code_block = True
            i += 1
            continue

        if in_code_block:
            code_buffer.append(line); i += 1
            continue

        stripped = line.strip()

        # headings
        m = re.match(r"^(#{1,6})\s+(.+)$", line)
        if m:
            level = len(m.group(1))
            doc.add_heading(m.group(2).strip(), level=min(level, 4))
            i += 1
            continue

        # horizontal rule
        if stripped in ("---", "***", "___"):
            doc.add_paragraph("─" * 60).alignment = WD_ALIGN_PARAGRAPH.CENTER
            i += 1
            continue

        # image ![alt](path)
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", stripped)
        if m:
            alt, path = m.group(1), m.group(2)
            img_path = HERE / path if not Path(path).is_absolute() else Path(path)
            if img_path.exists():
                try:
                    doc.add_picture(str(img_path), width=Cm(16))
                    cap = doc.add_paragraph(alt)
                    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for r in cap.runs:
                        r.italic = True; r.font.size = Pt(9)
                except Exception as e:
                    doc.add_paragraph(f"[nelze vložit obrázek {path}: {e}]")
            else:
                doc.add_paragraph(f"[chybějící obrázek {path}]")
            i += 1
            continue

        # pipe table
        if stripped.startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i]); i += 1
            rows = parse_table_block(tbl_lines)
            if rows:
                table = doc.add_table(rows=len(rows), cols=len(rows[0]))
                table.style = "Light Grid Accent 1"
                for ri, row in enumerate(rows):
                    for ci, cell in enumerate(row):
                        if ci >= len(table.rows[ri].cells): continue
                        tc = table.rows[ri].cells[ci]
                        tc.text = ""
                        p = tc.paragraphs[0]
                        add_inline_formatting(p, cell)
                        if ri == 0:
                            for r in p.runs: r.bold = True
                doc.add_paragraph("")
            continue

        # unordered list
        if re.match(r"^\s*[-*]\s+", line):
            while i < len(lines) and re.match(r"^\s*[-*]\s+", lines[i]):
                text = re.sub(r"^\s*[-*]\s+", "", lines[i])
                p = doc.add_paragraph(style="List Bullet")
                add_inline_formatting(p, text)
                i += 1
            continue

        # ordered list
        if re.match(r"^\s*\d+\.\s+", line):
            while i < len(lines) and re.match(r"^\s*\d+\.\s+", lines[i]):
                text = re.sub(r"^\s*\d+\.\s+", "", lines[i])
                p = doc.add_paragraph(style="List Number")
                add_inline_formatting(p, text)
                i += 1
            continue

        # empty line
        if not stripped:
            i += 1; continue

        # normal paragraph (may span multiple lines before blank)
        buf = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and \
              not re.match(r"^(#{1,6}\s|\s*[-*]\s|\s*\d+\.\s|!\[|\||```|---)", lines[i]):
            buf.append(lines[i]); i += 1
        p = doc.add_paragraph()
        add_inline_formatting(p, " ".join(ln.strip() for ln in buf))

    doc.save(str(OUT))
    print(f"saved: {OUT}  size={OUT.stat().st_size//1024}KB")


if __name__ == "__main__":
    main()
