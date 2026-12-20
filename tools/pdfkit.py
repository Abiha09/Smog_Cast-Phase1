"""Small helper layer over ReportLab: Times-style fonts, black headings, plain-text cover page."""
import json, os, sys
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, Preformatted)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _register_fonts():
    cands = [
        ("/usr/share/fonts/truetype/liberation/LiberationSerif-%s.ttf", ("Regular", "Bold", "Italic", "BoldItalic")),
        ("C:/Windows/Fonts/%s", ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf")),
        ("/Library/Fonts/%s", ("Times New Roman.ttf", "Times New Roman Bold.ttf", "Times New Roman Italic.ttf", "Times New Roman Bold Italic.ttf")),
    ]
    for pattern, names in cands:
        paths = [pattern % n for n in names]
        if all(os.path.exists(p) for p in paths):
            for fname, p in zip(("Serif", "Serif-Bold", "Serif-Italic", "Serif-BoldItalic"), paths):
                pdfmetrics.registerFont(TTFont(fname, p))
            pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-Bold", italic="Serif-Italic", boldItalic="Serif-BoldItalic")
            return "Serif", True
    return "Times-Roman", False          # built-in fallback: no Greek / math glyphs


BODY_FONT, UNICODE_OK = _register_fonts()
BOLD = "Serif-Bold" if UNICODE_OK else "Times-Bold"
ITAL = "Serif-Italic" if UNICODE_OK else "Times-Italic"
_ASCII = {"≤": "<=", "≥": ">=", "Δ": "Delta ", "λ": "lambda", "∂": "d", "∇": "grad", "²": "^2", "³": "^3", "≈": "~", "→": "->", "−": "-",
          "×": "x", "µ": "u", "∞": "inf", "≪": "<<", "≫": ">>", "√": "sqrt", "·": "*", "±": "+-", "✓": "yes", "–": "-", "—": "-", "’": "'", "“": '"', "”": '"', "α": "alpha", "β": "beta", "σ": "sigma", "Σ": "sum", "∑": "sum", "ε": "eps"}


def fix(s):
    if UNICODE_OK:
        return s
    for k, v in _ASCII.items():
        s = s.replace(k, v)
    return s


def styles():
    base = dict(fontName=BODY_FONT, fontSize=11, leading=14, textColor=colors.black)
    S = {
        "body": ParagraphStyle("body", alignment=TA_JUSTIFY, spaceAfter=6, **base),
        "left": ParagraphStyle("left", alignment=TA_LEFT, spaceAfter=4, **base),
        "h1": ParagraphStyle("h1", keepWithNext=1, fontName=BOLD, fontSize=15, leading=18, spaceBefore=14, spaceAfter=6, textColor=colors.black),
        "h2": ParagraphStyle("h2", keepWithNext=1, fontName=BOLD, fontSize=12.5, leading=15, spaceBefore=10, spaceAfter=4, textColor=colors.black),
        "h3": ParagraphStyle("h3", keepWithNext=1, fontName=BOLD, fontSize=11, leading=14, spaceBefore=6, spaceAfter=2, textColor=colors.black),
        "cell": ParagraphStyle("cell", fontName=BODY_FONT, fontSize=9, leading=11, textColor=colors.black),
        "cellb": ParagraphStyle("cellb", fontName=BOLD, fontSize=9, leading=11, textColor=colors.black),
        "cap": ParagraphStyle("cap", fontName=ITAL, fontSize=9.5, leading=12, alignment=TA_CENTER, spaceAfter=8, textColor=colors.black),
        "code": ParagraphStyle("code", fontName="Courier", fontSize=8.5, leading=10.5, leftIndent=10, spaceAfter=6, textColor=colors.black),
        "bullet": ParagraphStyle("bullet", leftIndent=16, bulletIndent=4, alignment=TA_JUSTIFY, spaceAfter=3, **base),
        "title": ParagraphStyle("title", fontName=BOLD, fontSize=22, leading=27, alignment=TA_LEFT, spaceAfter=10, textColor=colors.black),
        "sub": ParagraphStyle("sub", fontName=BODY_FONT, fontSize=13, leading=17, alignment=TA_LEFT, spaceAfter=6, textColor=colors.black),
        "cover": ParagraphStyle("cover", fontName=BODY_FONT, fontSize=12, leading=18, alignment=TA_LEFT, textColor=colors.black),
        "note": ParagraphStyle("note", fontName=ITAL, fontSize=9.5, leading=12, alignment=TA_JUSTIFY, spaceAfter=6, textColor=colors.black),
    }
    return S


S = styles()


def P(t, st="body"):
    return Paragraph(fix(t), S[st])


def H1(t): return Paragraph(fix(t), S["h1"])
def H2(t): return Paragraph(fix(t), S["h2"])
def H3(t): return Paragraph(fix(t), S["h3"])


def bullets(items, st="bullet"):
    return [Paragraph(fix(i), S[st], bulletText="•") for i in items]


def numbered(items):
    return [Paragraph(fix(i), S["bullet"], bulletText=f"{k}.") for k, i in enumerate(items, 1)]


def code(text):
    return Preformatted(text, S["code"])


def table(rows, widths, header=True, font=9, zebra=True, align_right_cols=()):
    """rows: list of lists of str; first row is the header.  Cells wrap automatically."""
    cs = ParagraphStyle("c", parent=S["cell"], fontSize=font, leading=font + 2)
    cb = ParagraphStyle("cb", parent=S["cellb"], fontSize=font, leading=font + 2)
    data = []
    for r, row in enumerate(rows):
        data.append([Paragraph(fix(str(c)), cb if (header and r == 0) else cs) for c in row])
    tw = sum(widths)
    t = Table(data, colWidths=[w / tw * 16.6 * cm for w in widths], repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.5, colors.black), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.88, 0.88, 0.88)))
    t.setStyle(TableStyle(st))
    return t


def figure(path, width_cm, caption):
    from PIL import Image as PI
    w, h = PI.open(path).size
    img = Image(path, width=width_cm * cm, height=width_cm * cm * h / w)
    return KeepTogether([img, Paragraph(fix(caption), S["cap"])])


def team_info():
    p = os.path.join(ROOT, "team_info.json")
    d = {"group_name": "[Group Name]", "members": [{"name": "[Member 1 name]", "roll": "[Roll no.]"}, {"name": "[Member 2 name]", "roll": "[Roll no.]"}],
         "leader": "[Group leader]", "instructor": "[Instructor name]", "date": "[Submission date]", "repo": "[Git repository URL]"}
    if os.path.exists(p):
        d.update(json.load(open(p, encoding="utf-8")))
    return d


def cover(title, subtitle, deliverable):
    T = team_info()
    out = [Spacer(1, 3.5 * cm), P("University of Management and Technology, Lahore", "sub"), P("CC425 - Parallel and Distributed Computing, Fall 2026", "sub"),
           Spacer(1, 1.2 * cm), P(title, "title"), P(subtitle, "sub"), Spacer(1, 0.5 * cm), P(deliverable, "sub"), Spacer(1, 2.2 * cm)]
    lines = []
    if T.get("group_name"): lines.append(f"<b>Group:</b> {T['group_name']}")
    if T.get("leader"): lines.append(f"<b>Group leader:</b> {T['leader']}")
    lines.append("<b>Members:</b>")
    for m in T["members"]:
        lines.append(f"&nbsp;&nbsp;&nbsp;&nbsp;{m['name']} &nbsp;({m['roll']})")
    if T.get("instructor"): lines.append(f"<b>Instructor:</b> {T['instructor']}")
    if T.get("repo"): lines.append(f"<b>Git repository:</b> {T['repo']}")
    if T.get("date"): lines.append(f"<b>Date:</b> {T['date']}")
    for l in lines:
        out.append(Paragraph(fix(l), S["cover"]))
    out.append(PageBreak())
    return out


def build(path, story, title, footer):
    def deco(canvas, doc):
        canvas.saveState()
        canvas.setFont(BODY_FONT, 9)
        canvas.drawString(2 * cm, 1.2 * cm, fix(footer))
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.restoreState()
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2 * cm, bottomMargin=2 * cm, title=title, author="SmogCast group")
    doc.build(story, onLaterPages=deco)
