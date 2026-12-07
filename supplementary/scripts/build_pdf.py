"""Typeset the editable Markdown supplement as a two-page PDF."""

import argparse
import os
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "potrochemical-supplement-mpl"))

import matplotlib
from markdown_it import MarkdownIt
from markdown_it.token import Token
from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle


SUPPLEMENT = Path(__file__).resolve().parents[1]
WIDTHS = [
    (0.385, 0.135, 0.12, 0.09, 0.09, 0.18),
    (0.14, 0.27, 0.22, 0.12, 0.13, 0.12),
    (0.45, 0.34, 0.105, 0.105),
    (0.22, 0.17, 0.21, 0.16, 0.24),
]
MARGIN = 48
TEXT = colors.HexColor("#202020")
LINK = colors.HexColor("#194f78")


def _styles() -> dict[str, ParagraphStyle]:
    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name, filename in [("STIX", "STIXGeneral.ttf"), ("STIX-Bold", "STIXGeneralBol.ttf")]:
        pdfmetrics.registerFont(TTFont(name, str(font_dir / filename)))
    pdfmetrics.registerFontFamily("STIX", normal="STIX", bold="STIX-Bold")
    base = ParagraphStyle("base", fontName="STIX", fontSize=10.5, leading=13.5,
                          textColor=TEXT, spaceAfter=8)
    left = ParagraphStyle("cell", parent=base, fontSize=9.5, leading=11.3)
    bold = ParagraphStyle("header", parent=left, fontName="STIX-Bold")
    return {
        "h1": ParagraphStyle("title", parent=base, fontName="STIX-Bold",
                             fontSize=22, leading=25, spaceAfter=6),
        "h2": ParagraphStyle("heading", parent=base, fontName="STIX-Bold",
                             fontSize=11.5, leading=13.5, spaceBefore=9, keepWithNext=True),
        "h3": ParagraphStyle("subheading", parent=base, fontName="STIX-Bold",
                             fontSize=10.2, leading=12, spaceBefore=2, keepWithNext=True),
        "body": base,
        "caption": ParagraphStyle("caption", parent=base, fontSize=10, leading=12.2, spaceBefore=7),
        "left": left,
        "right": ParagraphStyle("right", parent=left, alignment=TA_RIGHT),
        "left_header": bold,
        "right_header": ParagraphStyle("right_header", parent=bold, alignment=TA_RIGHT),
    }


def _inline(token: Token) -> str:
    fragments = []
    for child in token.children or ():
        if child.type == "text":
            fragments.append(escape(child.content))
        elif child.type == "strong_open":
            fragments.append("<b>")
        elif child.type == "strong_close":
            fragments.append("</b>")
        elif child.type == "link_open":
            href = quoteattr(child.attrGet("href"))
            fragments.append(f'<a href={href} color="{LINK.hexval()}">')
        elif child.type == "link_close":
            fragments.append("</a>")
        else:
            raise ValueError(f"Unsupported inline Markdown token: {child.type}")
    return "".join(fragments)


def _table(tokens: list[Token], styles: dict[str, ParagraphStyle], widths: list[float]) -> Table:
    rows = []
    for index, token in enumerate(tokens):
        if token.type == "tr_open":
            rows.append([])
        elif token.type in ("th_open", "td_open"):
            right = (token.attrGet("style") or "").endswith("right")
            style = ("right" if right else "left") + ("_header" if token.type == "th_open" else "")
            rows[-1].append(Paragraph(_inline(tokens[index + 1]), styles[style]))
    table = Table(rows, colWidths=widths, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, TEXT),
        ("LINEBELOW", (0, 0), (-1, 0), 0.4, TEXT),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, TEXT),
    ]))
    table.spaceAfter = 6
    return table


def _page_number(canvas, document) -> None:
    canvas.setFont("STIX", 9)
    canvas.setFillColor(TEXT)
    canvas.drawCentredString(A4[0] / 2, 27, str(document.page))


def _render(image_dir: Path, output: Path) -> None:
    styles = _styles()
    source = (SUPPLEMENT / "Supplementary_Material.md").read_text(encoding="utf-8")
    tokens = MarkdownIt("commonmark").enable("table").parse(source)
    story = []
    rl_config.useA85 = 0
    doc = SimpleDocTemplate(
        str(output), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=39, bottomMargin=42, invariant=1,
        title="Supplementary Material | Regime-Aware Sensor Trust Scores",
    )
    width = doc.width - 12
    next_table = 0
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.type in ("heading_open", "paragraph_open"):
            inline = tokens[index + 1]
            children = inline.children or []
            if len(children) == 1 and children[0].type == "image":
                chart_path = image_dir / children[0].attrGet("src")
                img_width, img_height = ImageReader(chart_path).getSize()
                chart = Image(chart_path, width=width, height=width * img_height / img_width)
                chart.hAlign = "CENTER"
                caption = Paragraph(_inline(tokens[index + 4]), styles["caption"])
                story.append(KeepTogether([chart, caption]))
                index += 6
                continue
            style = styles[token.tag] if token.type == "heading_open" else styles["body"]
            story.append(Paragraph(_inline(inline), style))
            index += 3
        elif token.type == "table_open":
            end = next(end for end in range(index + 1, len(tokens)) if tokens[end].type == "table_close")
            widths = [fraction * width for fraction in WIDTHS[next_table]]
            story.append(KeepTogether([_table(tokens[index + 1:end], styles, widths)]))
            next_table += 1
            index = end + 1
        elif token.type == "html_block" and token.content.strip() == "<!-- pagebreak -->":
            story.append(PageBreak())
            index += 1
        else:
            raise ValueError(f"Unsupported block Markdown token: {token.type}")
    doc.build(story, onFirstPage=_page_number, onLaterPages=_page_number)


def main() -> None:
    """Build the PDF using the checked-in heatmap or one rebuilt locally."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=SUPPLEMENT)
    args = parser.parse_args()
    _render(args.output_dir, args.output_dir / "Supplementary_Material.pdf")


if __name__ == "__main__":
    main()
