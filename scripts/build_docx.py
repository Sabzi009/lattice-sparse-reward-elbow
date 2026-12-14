"""Build the paper as a Word file on the module's official Word template.

    python scripts/build_docx.py            # writes paper/Saba_Martin.docx

Source of truth: paper/main.tex (text), paper/numbers.tex (every number), paper/tables/*_tabular.tex (tables),
figures/*.png (figures), paper/references.bib (references). Run scripts/build_paper_assets.py first so those
are current. The Word template must be at paper/template_word.docx (git-ignored with the rest of paper/).

What it does: keeps the template's page setup, styles and two-column layout; numbers sections (I, II, ...),
subsections (A, B, ...), figures, tables (I, II, ...), equations and references (IEEE order of first citation);
turns every equation into a native Word equation (via pandoc); puts full-width figures and tables in a
one-column band; shows every unwritten section as the template's grey guidance text.
Needs: pandoc on the PATH, and Pillow.
"""
from __future__ import annotations

import argparse
import copy
import html
import re
import os
import shutil
import struct
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WIDE_MODE = "bands"
NEW_PAGE: set[str] = set()   # full-width floats that must start on a fresh page (see --paginate)

# page geometry from the template (twips): A4, margins 907, column gap 283
PAGE_W, MARGIN, GAP = 11906, 907, 283
FULL_W = PAGE_W - 2 * MARGIN            # 10092
COL_W = (FULL_W - GAP) // 2            # 4904
EMU_PER_TWIP = 635

ROMAN = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV"]
SIMPLE_MATH = {r"^\circ": "°", r"\times": "×", r"\pm": "±", "-": "−", r"\ge": "≥", r"\le": "≤", r"\ast": "*",
               r"\sim": "~", r"\approx": "≈", r"\to": "→", r"\infty": "∞"}


# ---------------------------------------------------------------------------- small LaTeX helpers
def strip_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in tex.split("\n"))


def braced(s: str, i: int) -> tuple[str, int]:
    """Content of the {...} group starting at s[i] == '{', and the index after it."""
    assert s[i] == "{", s[i:i + 30]
    depth, j = 0, i
    while j < len(s):
        if s[j] == "\\":
            j += 2
            continue
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced braces near: " + s[i:i + 60])


def skip_ws(s, i):
    while i < len(s) and s[i] in " \t\n":
        i += 1
    return i


def bracket_opt(s, i):
    i = skip_ws(s, i)
    if i < len(s) and s[i] == "[":
        j = s.index("]", i)
        return s[i + 1:j], j + 1
    return None, i


def esc(t: str) -> str:
    return html.escape(t, quote=False)


# ---------------------------------------------------------------------------- inputs
def load_numbers(path: Path) -> dict:
    out = {}
    if path.exists():
        for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", path.read_text(), re.M):
            out[m.group(1)] = m.group(2)
    return out


def parse_bib(path: Path) -> dict:
    s = path.read_text()
    entries = {}
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", s):
        kind, key = m.group(1).lower(), m.group(2)
        i, fields = m.end(), {}
        # parse until the entry's closing brace
        depth, j = 1, m.end() - 1
        j = s.index("{", m.start())
        body, _ = braced(s, j)
        body = body[len(key) + 1:] if body.lstrip().startswith(key) else body
        for fm in re.finditer(r"(\w+)\s*=\s*", body):
            k = fm.group(1).lower()
            v0 = fm.end()
            if v0 < len(body) and body[v0] == "{":
                v, _ = braced(body, v0)
            else:
                v = re.match(r"[^,\n]*", body[v0:]).group(0)
            fields.setdefault(k, v.strip())
        entries[key] = (kind, fields)
    return entries


def tex_to_plain(t: str) -> str:
    """For bibliography fields: drop braces and simple commands."""
    t = re.sub(r"\\url\{([^}]*)\}", r"\1", t)
    t = re.sub(r'\{\\"(\w)\}|\\"\{?(\w)\}?', lambda m: {"a": "ä", "o": "ö", "u": "ü"}.get(m.group(1) or m.group(2), ""), t)
    t = t.replace("--", "–").replace("{", "").replace("}", "").replace("\\&", "&")
    return re.sub(r"\s+", " ", t).strip()


def fmt_authors(a: str) -> str:
    names = []
    for n in [x.strip() for x in tex_to_plain(a).split(" and ")]:
        if "," in n:
            last, first = [x.strip() for x in n.split(",", 1)]
        else:
            parts = n.split()
            last, first = parts[-1], " ".join(parts[:-1])
        initials = " ".join(p[0] + "." for p in re.split(r"[\s]+", first.replace(".", ". ")) if p and p[0].isalpha())
        names.append(f"{initials} {last}".strip())
    if len(names) <= 2:
        return " and ".join(names)
    return ", ".join(names[:-1]) + ", and " + names[-1]


def fmt_reference(kind: str, f: dict) -> list[tuple[str, str]]:
    """IEEE-style reference as runs [(text, fmt)] with fmt in {'', 'i'}."""
    au = fmt_authors(f.get("author", ""))
    title = tex_to_plain(f.get("title", ""))
    year = f.get("year", "")
    runs = [(au + ", ", "")]
    if kind == "book":
        runs += [(title, "i"), (", " + (tex_to_plain(f["edition"]) + " ed. " if "edition" in f else ""), "")]
        place = ", ".join(x for x in (tex_to_plain(f.get("address", "")), tex_to_plain(f.get("publisher", ""))) if x)
        runs.append((f"{place}, {year}.".replace(" ed. ,", " ed."), ""))
        return runs
    runs.append((f"\u201c{title},\u201d ", ""))
    if kind == "inproceedings":
        runs += [("in ", ""), (tex_to_plain(f.get("booktitle", "")), "i")]
        if "series" in f and "volume" in f:
            runs.append((f", {tex_to_plain(f['series'])}, vol. {f['volume']}", ""))
        elif "volume" in f:
            runs.append((f", vol. {f['volume']}", ""))
        if "number" in f:
            runs.append((f", no. {f['number']}", ""))
        if "pages" in f:
            runs.append((f", pp. {tex_to_plain(f['pages'])}", ""))
        runs.append((f", {year}.", ""))
    elif kind == "article":
        runs.append((tex_to_plain(f.get("journal", "")), "i"))
        for k, lab in (("volume", "vol."), ("number", "no."), ("pages", "pp.")):
            if k in f:
                runs.append((f", {lab} {tex_to_plain(f[k])}", ""))
        runs.append((f", {year}.", ""))
    else:  # misc
        runs.append((f"{year}.", ""))
        if "howpublished" in f:
            runs.append((f" [Online]. Available: {tex_to_plain(f['howpublished'])}", ""))
    if "note" in f:
        runs.append((f" {tex_to_plain(f['note'])}.", ""))
    if "doi" in f:
        runs.append((f" doi: {f['doi']}.", ""))
    return runs


# ---------------------------------------------------------------------------- document model
class Doc:
    def __init__(self, numbers, bib):
        self.numbers, self.bib = numbers, bib
        self.labels: dict[str, str] = {}
        self.bands: list[dict] = []        # full-width floats, for --paginate
        self.cite_order: list[str] = []
        self.math: list[str] = []          # latex snippets; index -> OMML
        self.omml: list[str] = []
        self.images: list[Path] = []
        self.missing: set[str] = set()

    # -- inline LaTeX -> runs ---------------------------------------------------------------
    def cite(self, keys: str) -> str:
        out = []
        for k in [k.strip() for k in keys.split(",")]:
            if k not in self.cite_order:
                self.cite_order.append(k)
            out.append(f"[{self.cite_order.index(k) + 1}]")
        return ", ".join(out)

    def inline(self, t: str, fmt: str = "") -> list:
        """Runs: ('t', text, fmt) or ('m', math_index)."""
        runs, i, buf = [], 0, []

        def flush():
            if buf:
                runs.append(("t", "".join(buf), fmt))
                buf.clear()

        while i < len(t):
            c = t[i]
            if c == "$":
                j = i + 1
                while t[j] != "$" or t[j - 1] == "\\":
                    j += 1
                m = t[i + 1:j].strip()
                if m in SIMPLE_MATH:
                    buf.append(SIMPLE_MATH[m])
                elif re.fullmatch(r"-?[\d.,]+", m):
                    buf.append(m.replace("-", "−"))
                else:
                    flush()
                    runs.append(("m", self.add_math(m)))
                i = j + 1
                continue
            if c == "\\":
                m = re.match(r"\\([A-Za-z]+)\*?|\\(.)", t[i:])
                name = m.group(1) or m.group(2)
                j = i + m.end()
                if name in ("res",):
                    arg, j = braced(t, skip_ws(t, j))
                    if arg in self.numbers:
                        v = self.numbers[arg].replace("--", "–")
                        buf.append(re.sub(r"(^|[\s\[(,])-(?=\d)", "\\1\u2212", v))
                    else:
                        self.missing.add(arg)
                        buf.append(f"??{arg}")
                elif name == "cite":
                    arg, j = braced(t, skip_ws(t, j))
                    buf.append(self.cite(arg))
                elif name == "ref":
                    arg, j = braced(t, skip_ws(t, j))
                    buf.append(self.labels.get(arg, f"??{arg}"))
                elif name in ("emph", "textit", "textbf", "texttt", "url", "mbox", "text"):
                    arg, j = braced(t, skip_ws(t, j))
                    f = {"emph": "i", "textit": "i", "textbf": "b", "texttt": "c"}.get(name, fmt)
                    flush()
                    runs += self.inline(arg, (fmt + f) if f != fmt else fmt)
                elif name in ("label",):
                    _, j = braced(t, skip_ws(t, j))
                elif name in ("ldots", "dots"):
                    buf.append("…")
                elif name in (",", ";", " "):
                    buf.append("\u2009" if name == "," else " ")
                elif name in ("%", "&", "#", "$", "_", "{", "}"):
                    buf.append(name)
                elif name == "\\":
                    buf.append(" ")
                elif name in ("centering", "noindent", "small", "footnotesize", "scriptsize"):
                    pass
                else:
                    buf.append("")  # unknown command: drop
                i = j
                continue
            if c == "~":
                buf.append("\u00a0")
            elif c in "{}":
                pass
            elif t.startswith("---", i):
                buf.append("—"); i += 3; continue
            elif t.startswith("--", i):
                buf.append("–"); i += 2; continue
            elif t.startswith("``", i):
                buf.append("\u201c"); i += 2; continue
            elif t.startswith("''", i):
                buf.append("\u201d"); i += 2; continue
            elif c == "\n":
                buf.append(" ")
            else:
                buf.append(c)
            i += 1
        flush()
        # collapse whitespace inside text runs
        out = []
        for r in runs:
            if r[0] == "t":
                r = ("t", re.sub(r"[ \t]+", " ", r[1]), r[2])
            out.append(r)
        return out

    def add_math(self, latex: str) -> int:
        latex = re.sub(r"\\label\{[^}]*\}", "", latex).strip()
        self.math.append(latex)
        return len(self.math) - 1


# ---------------------------------------------------------------------------- XML writers
def rpr(fmt: str, extra: str = "") -> str:
    p = ""
    if "b" in fmt:
        p += "<w:b/>"
    if "i" in fmt:
        p += "<w:i/>"
    if "c" in fmt:
        p += '<w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" w:cs="Courier New"/>'
    p += extra
    return f"<w:rPr>{p}</w:rPr>" if p else ""


def runs_xml(doc: Doc, runs: list, guidance=False, size=None) -> str:
    out = []
    for r in runs:
        if r[0] == "t":
            if not r[1]:
                continue
            extra = '<w:rStyle w:val="Guidance"/>' if guidance else ""
            pr = rpr(r[2], (f'<w:sz w:val="{size}"/>' if size else ""))
            if extra:
                pr = pr.replace("<w:rPr>", "<w:rPr>" + extra) if pr else f"<w:rPr>{extra}</w:rPr>"
            out.append(f'<w:r>{pr}<w:t xml:space="preserve">{esc(r[1])}</w:t></w:r>')
        else:
            out.append(f"@@MATH{r[1]}@@")
    return "".join(out)


PPR_ORDER = ["pStyle", "keepNext", "keepLines", "pageBreakBefore", "framePr", "widowControl", "numPr",
             "suppressLineNumbers", "pBdr", "shd", "tabs", "suppressAutoHyphens", "kinsoku", "wordWrap",
             "overflowPunct", "topLinePunct", "autoSpaceDE", "autoSpaceDN", "bidi", "adjustRightInd", "snapToGrid",
             "spacing", "ind", "contextualSpacing", "mirrorIndents", "suppressOverlap", "jc", "textDirection",
             "textAlignment", "textboxTightWrap", "outlineLvl", "divId", "cnfStyle", "rPr", "sectPr", "pPrChange"]


def _top_elements(x: str) -> list[str]:
    """Split a run of sibling w: elements into a list (self-closing or with children)."""
    out, i = [], 0
    while i < len(x):
        m = re.match(r"\s*<w:(\w+)", x[i:])
        if not m:
            break
        name = m.group(1)
        start = i + m.start(0) + (len(m.group(0)) - len(m.group(0).lstrip()))
        gt = x.index(">", start)
        if x[gt - 1] == "/":
            out.append(x[start:gt + 1]); i = gt + 1
            continue
        depth, j = 1, gt + 1
        while depth:
            o = re.compile(r"<w:%s[ >/]" % name).search(x, j)
            c = x.index("</w:%s>" % name, j)
            if o and o.start() < c and not x[x.index(">", o.start()) - 1] == "/":
                depth += 1; j = x.index(">", o.start()) + 1
            elif o and o.start() < c:
                j = x.index(">", o.start()) + 1
            else:
                depth -= 1; j = c + len("</w:%s>" % name)
        out.append(x[start:j]); i = j
    return out


def para(style: str | None, inner: str, ppr_extra: str = "") -> str:
    st = f'<w:pStyle w:val="{style}"/>' if style else ""
    els = _top_elements(st + ppr_extra)
    els.sort(key=lambda e: PPR_ORDER.index(re.match(r"<w:(\w+)", e).group(1)))
    return f"<w:p><w:pPr>{''.join(els)}</w:pPr>{inner}</w:p>"


def png_size(path: Path):
    with open(path, "rb") as f:
        head = f.read(24)
    w, h = struct.unpack(">II", head[16:24])
    return w, h


def _blip(png: Path, n: int) -> str:
    """The picture reference: the PNG, plus the vector SVG beside it when there is one (Word 2016 and later show
    the SVG and keep it as vectors in a PDF export; older viewers fall back to the PNG)."""
    if not png.with_suffix(".svg").exists():
        return f'<a:blip r:embed="rIdImg{n}"/>'
    return (f'<a:blip r:embed="rIdImg{n}"><a:extLst><a:ext uri="{{96DAC541-7B7A-43D3-8B79-37D633B846F1}}">'
            f'<asvg:svgBlip xmlns:asvg="http://schemas.microsoft.com/office/drawing/2016/SVG/main" '
            f'r:embed="rIdSvg{n}"/></a:ext></a:extLst></a:blip>')


def image_xml(doc: Doc, path: Path, width_twips: int) -> str:
    doc.images.append(path)
    n = len(doc.images)
    w, h = png_size(path)
    cx = width_twips * EMU_PER_TWIP
    cy = int(cx * h / w)
    return (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
            f'<wp:docPr id="{100 + n}" name="Picture {n}"/><wp:cNvGraphicFramePr><a:graphicFrameLocks '
            f'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData '
            f'uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic '
            f'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr><pic:cNvPr id="{n}" '
            f'name="{esc(path.name)}"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill>{_blip(path, n)}'
            f'<a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/>'
            f'<a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            f'</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>')


def parse_tabular(tex: str) -> list[list[str]]:
    tex = strip_comments(tex)
    b = tex.find("\\begin{tabular}")
    if b >= 0:
        _, after_spec = braced(tex, b + len("\\begin{tabular}"))   # skip the column spec, which may nest braces
        body = tex[after_spec:tex.index("\\end{tabular}")]
    else:
        body = tex
    body = re.sub(r"\\(toprule|midrule|bottomrule|hline)", "", body)
    rows = []
    for row in re.split(r"\\\\", body):
        if not row.strip():
            continue
        rows.append([c.strip() for c in re.split(r"(?<!\\)&", row)])
    minus = re.compile(r"(^|[\s\[(,])-(?=\d)")
    rows = [[minus.sub("\\1\u2212", c) if isinstance(c, str) else c for c in r] for r in rows]
    return rows


def table_xml(doc: Doc, rows: list[list[str]], total_w: int, size: int = 16) -> str:
    ncol = max(len(r) for r in rows)
    cells = [[doc.inline(c) for c in r] + [[]] * (ncol - len(r)) for r in rows]
    plain = [["".join(x[1] for x in c if x[0] == "t") for c in r] for r in cells]
    lens = [max(8, min(60, max(len(r[k]) for r in plain))) for k in range(ncol)]
    widths = [max(500, int(total_w * L / sum(lens))) for L in lens]
    widths[-1] += total_w - sum(widths)
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    out = [f'<w:tbl><w:tblPr><w:tblW w:type="dxa" w:w="{total_w}"/><w:jc w:val="center"/><w:tblBorders>'
           f'<w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/><w:bottom w:val="single" w:sz="8" '
           f'w:space="0" w:color="000000"/></w:tblBorders><w:tblLayout w:type="fixed"/><w:tblCellMar>'
           f'<w:left w:w="28" w:type="dxa"/><w:right w:w="28" w:type="dxa"/></w:tblCellMar><w:tblLook '
           f'w:firstColumn="1" w:firstRow="1" w:lastColumn="0" w:lastRow="0" w:noHBand="0" w:noVBand="1" '
           f'w:val="04A0"/></w:tblPr><w:tblGrid>{grid}</w:tblGrid>']
    for ri, r in enumerate(cells):
        out.append("<w:tr>" + ('<w:trPr><w:tblHeader/></w:trPr>' if ri == 0 else ""))
        for k, c in enumerate(r):
            border = ('<w:tcBorders><w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/></w:tcBorders>'
                      if ri == 0 else "")
            jc = "left" if k == 0 or ncol > 6 and k < 2 else "center"
            out.append(f'<w:tc><w:tcPr><w:tcW w:type="dxa" w:w="{widths[k]}"/>{border}</w:tcPr><w:p><w:pPr>'
                       f'<w:ind w:firstLine="0"/><w:jc w:val="{jc}"/></w:pPr>{runs_xml(doc, c, size=size)}</w:p></w:tc>')
        out.append("</w:tr>")
    out.append("</w:tbl>")
    return "".join(out)


def sect_break(cols: int, start: str = "continuous") -> str:
    """Paragraph that ends the current section; the ended section has `cols` columns and starts `start`
    ("continuous", or "nextPage" to begin on a fresh page)."""
    c = f'<w:cols w:space="{GAP}" w:num="2"/>' if cols == 2 else '<w:cols w:space="720"/>'
    return (f'<w:p><w:pPr><w:spacing w:before="0" w:after="0"/><w:sectPr><w:type w:val="{start}"/>'
            f'<w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1077" w:right="907" w:bottom="1361" w:left="907" '
            f'w:header="720" w:footer="720" w:gutter="0"/>{c}<w:docGrid w:linePitch="360"/></w:sectPr></w:pPr></w:p>')


# ---------------------------------------------------------------------------- algorithm
def algorithm_lines(tex: str) -> tuple[str, list[tuple[int, str, str]]]:
    tex = strip_comments(tex)
    cap = ""
    m = re.search(r"\\caption", tex)
    if m:
        cap, _ = braced(tex, m.end())
    body = tex[tex.index("\\begin{algorithmic}"):tex.index("\\end{algorithmic}")]
    body = re.sub(r"\\begin\{algorithmic\}(\[\d+\])?", "", body)
    toks = re.split(r"(\\State|\\For|\\EndFor|\\If|\\Else|\\EndIf|\\Comment)", body)
    lines, level, i = [], 0, 1
    cur = None
    while i < len(toks):
        cmd, rest = toks[i], toks[i + 1] if i + 1 < len(toks) else ""
        i += 2
        if cmd == "\\Comment":
            arg, after = braced(rest, skip_ws(rest, 0))
            if lines:
                lv, txt, com = lines[-1]
                lines[-1] = (lv, txt, arg)
            continue
        if cmd == "\\State":
            lines.append((level, rest.strip(), ""))
        elif cmd in ("\\For", "\\If"):
            arg, after = braced(rest, skip_ws(rest, 0))
            word = "for" if cmd == "\\For" else "if"
            lines.append((level, f"\\textbf{{{word}}} {arg} \\textbf{{{'do' if word == 'for' else 'then'}}}", ""))
            level += 1
        elif cmd == "\\Else":
            lines.append((level - 1, "\\textbf{else}", ""))
        elif cmd in ("\\EndFor", "\\EndIf"):
            level -= 1
            word = "for" if cmd == "\\EndFor" else "if"
            lines.append((level, "\\textbf{end " + word + "}", ""))
    return cap, lines


def _fix_math_rpr(m):
    """m:rPr schema: lit?, (nor | (scr?, sty?)), brk?, aln?. pandoc can write sty before scr, or nor with sty."""
    x = m.group(1)
    els = re.findall(r"<m:(\w+)[^>]*/>", x)
    tags = {n: re.search(r"<m:%s[^>]*/>" % n, x).group(0) for n in els}
    if "nor" in tags:
        tags.pop("sty", None); tags.pop("scr", None)
    order = ["lit", "nor", "scr", "sty", "brk", "aln"]
    return "<m:rPr>" + "".join(tags[n] for n in order if n in tags) + "</m:rPr>"


# ---------------------------------------------------------------------------- main conversion
def convert(tex_path: Path, out_path: Path, template: Path, fig_root: Path):
    paper_dir = tex_path.parent
    raw = tex_path.read_text()
    numbers = load_numbers(paper_dir / "numbers.tex")
    bib = parse_bib(paper_dir / "references.bib")
    doc = Doc(numbers, bib)

    title_m = re.search(r"\\title\{", raw)
    title, _ = braced(raw, title_m.end() - 1)
    author_m = re.search(r"\\author\{", raw)
    author, _ = braced(raw, author_m.end() - 1)
    body = raw[raw.index("\\maketitle") + len("\\maketitle"):raw.index("\\end{document}")]

    # ---- pass 1: blocks ------------------------------------------------------------------
    blocks = []  # (kind, data)
    lines = body.split("\n")
    pending_comments: list[str] = []
    i = 0
    text = "\n".join(lines)
    pos = 0
    para_buf: list[str] = []

    def flush_para():
        t = "\n".join(para_buf).strip()
        para_buf.clear()
        if t:
            if re.match(r"TO WRITE", t):
                rest = re.sub(r"^TO WRITE\.?", "", t).strip()
                guide = " ".join(pending_comments).strip()
                guide = re.sub(r"\\cite\{([^}]*)\}", lambda m: "[" + m.group(1).replace(",", ", ") + "]", guide)
                guide = re.sub(r"\[(\w[\w-]*(, \w[\w-]*)*)\]", lambda m: "[" + m.group(1) + "]", guide)
                guide = re.sub(r"(Table|Fig\.|Section)~?\\ref\{[^}]*\}", r"the \1", guide)
                guide = guide.replace("~", " ").replace("\\", "")
                blocks.append(("todo", (rest + " " + guide).strip()))
            else:
                blocks.append(("p", t))
        pending_comments.clear()

    env_re = re.compile(r"\\begin\{(abstract|IEEEkeywords|enumerate|equation|figure\*?|table\*?)\}")
    while pos < len(text):
        nl = text.find("\n", pos)
        nl = len(text) if nl < 0 else nl
        line = text[pos:nl]
        stripped = line.strip()
        cm = re.match(r"^\s*%(.*)$", line)
        if cm:
            c = cm.group(1).strip()
            if c and not c.startswith("----") and not c.startswith("DRAFT"):
                pending_comments.append(re.sub(r"\\res\{(\w+)\}", r"\1", c))
            if c.startswith("----"):
                pending_comments.clear()
            pos = nl + 1
            continue
        if not stripped:
            flush_para()
            pos = nl + 1
            continue
        m = re.match(r"\s*\\(sub)?section(\*?)\{", line)
        if m:
            flush_para()
            pending_comments.clear()
            start = pos + line.index("{", m.start())
            name, end = braced(text, start)
            blocks.append(("h2" if m.group(1) else "h1", (name, m.group(2) == "*")))
            lab = re.match(r"\s*\\label\{([^}]*)\}", text[end:])
            if lab:
                blocks.append(("label", lab.group(1)))
                end += lab.end()
            pos = end
            continue
        m = env_re.match(line.strip())
        if m:
            flush_para()
            env = m.group(1)
            start = text.index("\\begin{" + env + "}", pos)
            end_tok = "\\end{" + env + "}"
            end = text.index(end_tok, start)
            inner = strip_comments(text[start + len("\\begin{" + env + "}"):end])
            blocks.append((env.rstrip("*") + ("*" if env.endswith("*") else ""), inner))
            pending_comments.clear()
            pos = end + len(end_tok)
            continue
        m = re.match(r"\s*\\restab\{(algorithm[^}]*)\}", line)
        if m:
            flush_para()
            blocks.append(("algorithm", (paper_dir / m.group(1)).read_text()))
            pos = nl + 1
            continue
        m = re.match(r"\s*\\(bibliographystyle|bibliography)\{", line)
        if m:
            flush_para()
            if m.group(1) == "bibliography":
                blocks.append(("refs", None))
            pos = nl + 1
            continue
        para_buf.append(strip_comments(line))
        pos = nl + 1
    flush_para()

    # ---- float placement: like LaTeX, never put two full-width floats back to back. A full-width float that
    # directly follows another is deferred until after the next paragraph of text (within the same section).
    placed, queue = [], []
    for kind, data in blocks:
        wide = kind in ("figure*", "table*")
        if wide:
            last = next((k for k, _ in reversed(placed) if k != "label"), None)
            # a full-width band goes after running text, never straight after another float, a heading or an
            # equation: a band that follows a column table or figure can strand that float on a page of its own
            if queue or last not in ("p", "todo", "enumerate"):
                queue.append((kind, data))
            else:
                placed.append((kind, data))
            continue
        if queue and kind in ("figure", "table"):
            queue.append((kind, data))      # keep floats in source order, so numbers follow the text's order
            continue
        if kind == "refs" and queue:       # last chance: before the references, one per paragraph-like gap
            while queue:
                placed.append(queue.pop(0))
                if queue:
                    placed.append(("spacer", None))
        placed.append((kind, data))
        if kind in ("p", "todo", "enumerate") and queue:
            placed.append(queue.pop(0))
            while queue and queue[0][0] in ("figure", "table"):   # column floats queued behind it follow at once
                placed.append(queue.pop(0))
    while queue:
        placed.append(("spacer", None))
        placed.append(queue.pop(0))
    blocks = placed

    # ---- pass 2: numbering (labels) -------------------------------------------------------
    sec_n = sub_n = fig_n = tab_n = eq_n = alg_n = 0
    for kind, data in blocks:
        if kind == "h1" and not data[1]:
            sec_n += 1; sub_n = 0
            last_label_target = ROMAN[sec_n]
        elif kind == "h2":
            sub_n += 1
            last_label_target = f"{ROMAN[sec_n]}-{chr(64 + sub_n)}"
        elif kind == "label":
            doc.labels[data] = last_label_target
        elif kind.startswith("figure"):
            fig_n += 1
            for lab in re.findall(r"\\label\{([^}]*)\}", data):
                doc.labels[lab] = str(fig_n)
        elif kind.startswith("table"):
            tab_n += 1
            for lab in re.findall(r"\\label\{([^}]*)\}", data):
                doc.labels[lab] = ROMAN[tab_n]
        elif kind == "equation":
            eq_n += 1
            for lab in re.findall(r"\\label\{([^}]*)\}", data):
                doc.labels[lab] = str(eq_n)
        elif kind == "algorithm":
            alg_n += 1
            for lab in re.findall(r"\\label\{([^}]*)\}", data):
                doc.labels[lab] = str(alg_n)

    # ---- pass 3: XML ------------------------------------------------------------------------
    xml: list[str] = []
    float_buf: list[str] | None = None   # paragraphs of the full-width float being built

    def emit(x):
        (float_buf if float_buf is not None else xml).append(x)

    emit(para("PaperTitle", runs_xml(doc, doc.inline(title.replace("\\\\", " ")))))
    name = re.search(r"\\IEEEauthorblockN\{([^}]*)\}", author)
    aff_m = re.search(r"\\IEEEauthorblockA\{", author)
    aff, _ = braced(author, aff_m.end() - 1)
    emit(para("Author", runs_xml(doc, doc.inline(name.group(1)))))
    for part in aff.split("\\\\"):
        emit(para("Author", runs_xml(doc, doc.inline(part.strip()))))
    emit(para("Author", ""))

    section_cols = 1     # the title block is one column
    wide_open = False
    sec_n = sub_n = fig_n = tab_n = eq_n = alg_n = 0

    band_label = ["", ""]

    def open_wide(label="", caption=""):
        nonlocal float_buf, wide_open
        band_label[0], band_label[1] = label, caption
        if float_buf is None:
            float_buf = []
            wide_open = True

    def close_wide():
        """Full-width floats: by default a one-column band between continuous section breaks, the method the IEEE
        Word guidelines describe; with --float-boxes, a floating full-width box the columns wrap around."""
        nonlocal float_buf, wide_open
        if float_buf is not None:
            inner = "".join(float_buf) or para(None, "")
            if WIDE_MODE == "bands":
                band_id = band_label[0]
                prev = ""
                for x_ in reversed(xml):
                    t_ = "".join(re.findall(r"<w:t[^>]*>([^<]*)", x_))
                    if len(re.sub(r"[^A-Za-z]", "", t_)) > 20:
                        prev = t_; break
                caps = re.findall(r'<w:pStyle w:val="(?:Caption|TableTitle)"/>.*?</w:p>', inner, flags=re.S)
                cap_t = "".join(re.findall(r"<w:t[^>]*>([^<]*)", caps[-1])) if caps else band_label[1]
                last_t = ""
                trs = re.findall(r"<w:tr\b.*?</w:tr>", inner, flags=re.S)
                if trs:   # a table: its last row's first two cells (text that reads the same in a PDF)
                    cells = re.findall(r"<w:tc>.*?</w:tc>", trs[-1], flags=re.S)[:2]
                    last_t = " ".join("".join(re.findall(r"<w:t[^>]*>([^<]*)", c)) for c in cells)
                for para_ in ([] if last_t else reversed(re.findall(r"<w:p\b.*?</w:p>", inner, flags=re.S))):
                    t_ = "".join(re.findall(r"<w:t[^>]*>([^<]*)", para_))
                    if len(re.sub(r"[^A-Za-z]", "", t_)) > 12:
                        last_t = t_; break
                doc.bands.append({"id": band_id, "prev": prev, "caption": cap_t, "last": last_t})
                xml.append(sect_break(2))
                xml.append(inner)
                xml.append(sect_break(1, "nextPage" if band_id in NEW_PAGE else "continuous"))
            else:
                if not inner.rstrip().endswith("</w:p>"):
                    inner += para(None, "", '<w:spacing w:before="0" w:after="0"/>')
                xml.append(
                    f'<w:tbl><w:tblPr><w:tblpPr w:leftFromText="0" w:rightFromText="0" w:topFromText="100" '
                    f'w:bottomFromText="160" w:vertAnchor="text" w:horzAnchor="margin" w:tblpXSpec="center" w:tblpY="1"/>'
                    f'<w:tblOverlap w:val="never"/><w:tblW w:w="{FULL_W}" w:type="dxa"/><w:tblLayout w:type="fixed"/>'
                    f'<w:tblCellMar><w:left w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/></w:tblCellMar>'
                    f'</w:tblPr><w:tblGrid><w:gridCol w:w="{FULL_W}"/></w:tblGrid><w:tr><w:tc><w:tcPr>'
                    f'<w:tcW w:w="{FULL_W}" w:type="dxa"/></w:tcPr>{inner}</w:tc></w:tr></w:tbl>')
            float_buf = None
            wide_open = False

    for kind, data in blocks:
        is_wide = kind in ("figure*", "table*")
        if kind not in ("label",):
            close_wide()   # every full-width float is its own floating box
        if kind == "abstract":
            t = data.strip()
            lead = '<w:r><w:rPr><w:i/></w:rPr><w:t xml:space="preserve">Abstract. </w:t></w:r>'
            if t.startswith("TO WRITE"):
                guide = ("150 to 250 words: the problem, your coursework task, the method, your contribution, the "
                         "experimental setting, the headline quantitative result and the conclusion.")
                emit(para("Abstract", lead + runs_xml(doc, [("t", "[To write] " + guide, "")], guidance=True)))
            else:
                emit(para("Abstract", lead + runs_xml(doc, doc.inline(t))))
        elif kind == "IEEEkeywords":
            lead = '<w:r><w:rPr><w:i/></w:rPr><w:t xml:space="preserve">Keywords. </w:t></w:r>'
            emit(para("Abstract", lead + runs_xml(doc, doc.inline(data.strip()))))
            # end of the one-column title section
            emit('<w:p><w:pPr><w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1077" w:right="907" '
                       'w:bottom="1361" w:left="907" w:header="720" w:footer="720" w:gutter="0"/><w:cols w:space="720"/>'
                       '<w:docGrid w:linePitch="360"/></w:sectPr></w:pPr></w:p>')
        elif kind == "h1":
            name_, star = data
            if not star:
                sec_n += 1; sub_n = 0
                txt = f"{ROMAN[sec_n]}. {name_}"
            else:
                txt = name_
            emit(para("Heading1", runs_xml(doc, doc.inline(txt))))
        elif kind == "h2":
            sub_n += 1
            emit(para("Heading2", runs_xml(doc, doc.inline(f"{chr(64 + sub_n)}. {data[0]}"))))
        elif kind == "p":
            emit(para(None, runs_xml(doc, doc.inline(data))))
        elif kind == "spacer":
            emit(para(None, ""))
        elif kind == "todo":
            emit(para(None, runs_xml(doc, [("t", "[To write] " + data, "")], guidance=True)))
        elif kind == "enumerate":
            for item in [x.strip() for x in re.split(r"\\item", data) if x.strip()]:
                emit(para("ListNumber", runs_xml(doc, doc.inline(item))))
        elif kind == "equation":
            eq_n += 1
            k = doc.add_math(data)
            tabs = (f'<w:tabs><w:tab w:val="center" w:pos="{COL_W // 2}"/><w:tab w:val="right" w:pos="{COL_W}"/>'
                    f'</w:tabs><w:spacing w:before="60" w:after="60"/><w:ind w:firstLine="0"/>')
            emit(para(None, f'<w:r><w:tab/></w:r>@@MATH{k}@@<w:r><w:tab/><w:t>({eq_n})</w:t></w:r>', tabs))
        elif kind == "algorithm":
            alg_n += 1
            cap, alines = algorithm_lines(data)
            rows = []
            head = (f'<w:r><w:rPr><w:b/><w:sz w:val="18"/></w:rPr><w:t xml:space="preserve">Algorithm {alg_n} </w:t></w:r>'
                    + runs_xml(doc, doc.inline(cap), size=18))
            rows.append(para(None, head, '<w:pBdr><w:top w:val="single" w:sz="8" w:space="1" w:color="000000"/>'
                                         '<w:bottom w:val="single" w:sz="4" w:space="1" w:color="000000"/></w:pBdr>'
                                         '<w:spacing w:before="120" w:after="40"/><w:ind w:firstLine="0"/><w:keepNext/>'))
            for n, (lv, txt, com) in enumerate(alines, 1):
                inner = (f'<w:r><w:rPr><w:sz w:val="18"/></w:rPr><w:t xml:space="preserve">{n}:</w:t></w:r><w:r><w:tab/></w:r>'
                         + runs_xml(doc, doc.inline(txt), size=18))
                if com:
                    inner += ('<w:r><w:rPr><w:sz w:val="18"/></w:rPr><w:t xml:space="preserve">  \u25b7 </w:t></w:r>'
                              + runs_xml(doc, doc.inline(com), size=18))
                last = n == len(alines)
                bdr = ('<w:pBdr><w:bottom w:val="single" w:sz="8" w:space="1" w:color="000000"/></w:pBdr>'
                       '<w:spacing w:after="120"/>' if last else '<w:keepNext/>')
                rows.append(para(None, inner, f'<w:tabs><w:tab w:val="left" w:pos="{300 + 280 * lv}"/></w:tabs>'
                                              f'<w:ind w:left="{300 + 280 * lv}" w:hanging="{300 + 280 * lv}"/>{bdr}'))
            xml += rows
        elif kind.startswith("figure"):
            fig_n += 1
            if is_wide:
                open_wide(f"fig{fig_n}")
            width = FULL_W if is_wide else COL_W
            for fm in re.finditer(r"\\resfig(\[[^\]]*\])?\{([^}]*)\}", data):
                png = fig_root / Path(fm.group(2)).with_suffix(".png")
                if png.exists():
                    emit(para("Figure", image_xml(doc, png, width), "<w:keepNext/>"))
                else:
                    emit(para("Figure", runs_xml(doc, [("t", f"[Missing figure: {png.name}]", "")], guidance=True)))
            cm = re.search(r"\\caption\{", data)
            cap, _ = braced(data, cm.end() - 1)
            emit(para("Caption", runs_xml(doc, [("t", f"Fig. {fig_n}. ", "")] + doc.inline(cap))))
        elif kind.startswith("table"):
            tab_n += 1
            if is_wide:
                open_wide(f"tab{tab_n}")
            cm = re.search(r"\\caption\{", data)
            cap, _ = braced(data, cm.end() - 1)
            emit(para("TableTitle", f'<w:r><w:t>Table {ROMAN[tab_n]}</w:t></w:r>', "<w:keepNext/>"))
            emit(para("TableTitle", runs_xml(doc, doc.inline(cap)), '<w:spacing w:before="0"/><w:keepNext/>'))
            tm = re.search(r"\\restab\{([^}]*)\}", data)
            tpath = paper_dir / tm.group(1)
            if tpath.exists():
                rows = parse_tabular(tpath.read_text())
                size = 13 if len(rows[0]) > 7 else 16
                emit(table_xml(doc, rows, (FULL_W if is_wide else COL_W) - 40, size=size))
                emit(para(None, "", '<w:spacing w:after="120"/>'))
            else:
                emit(para(None, runs_xml(doc, [("t", f"[Missing table: {tpath.name}]", "")], guidance=True)))
        elif kind == "refs":
            xml.append(para("Heading1", runs_xml(doc, [("t", "References", "")])))
            for n, key in enumerate(doc.cite_order, 1):
                if key not in doc.bib:
                    xml.append(para("Reference", f'<w:r><w:t>[{n}]</w:t><w:tab/><w:t>??{esc(key)}</w:t></w:r>'))
                    continue
                k, f = doc.bib[key]
                rs = "".join(f'<w:r>{rpr(fm)}<w:t xml:space="preserve">{esc(t)}</w:t></w:r>' for t, fm in fmt_reference(k, f))
                xml.append(para("Reference", f'<w:r><w:t>[{n}]</w:t><w:tab/></w:r>' + rs))
    close_wide()

    # ---- math via pandoc --------------------------------------------------------------------
    omml = []
    if doc.math:
        with tempfile.TemporaryDirectory() as td:
            md = Path(td) / "m.md"
            md.write_text("\n\n".join(f"${m}$" for m in doc.math) + "\n")
            subprocess.run(["pandoc", str(md), "-o", str(Path(td) / "m.docx")], check=True)
            d = zipfile.ZipFile(Path(td) / "m.docx").read("word/document.xml").decode()
            paras_ = re.findall(r"<w:p>.*?</w:p>|<w:p [^>]*>.*?</w:p>", d, re.S)
            for p in paras_:
                ms = re.findall(r"<m:oMath>.*?</m:oMath>", p, re.S)
                o = "".join(ms)
                # schema order inside m:dPr is begChr, sepChr, endChr: pandoc writes sepChr after endChr
                o = re.sub(r"(<m:endChr [^>]*/>)(<m:sepChr [^>]*/>)", r"\2\1", o)
                o = re.sub(r"<m:rPr>(.*?)</m:rPr>", _fix_math_rpr, o, flags=re.S)
                omml.append(o)
        if len(omml) != len(doc.math):
            raise RuntimeError(f"math conversion mismatch: {len(omml)} vs {len(doc.math)}")
    body_xml = "".join(xml)
    body_xml = re.sub(r"@@MATH(\d+)@@", lambda m: omml[int(m.group(1))], body_xml)

    # ---- assemble on the template -----------------------------------------------------------
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        with zipfile.ZipFile(template) as z:
            z.extractall(td)
        docxml = (td / "word/document.xml").read_text()
        head = docxml[:docxml.index("<w:body>") + len("<w:body>")]
        final_sect = re.findall(r"<w:sectPr[^>]*>.*?</w:sectPr>", docxml, re.S)[-1]
        if 'xmlns:m=' not in head:
            head = head.replace("<w:document ", '<w:document xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" ', 1)
        for ns, uri in (("wp", "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"),
                        ("r", "http://schemas.openxmlformats.org/officeDocument/2006/relationships")):
            if f"xmlns:{ns}=" not in head:
                head = head.replace("<w:document ", f'<w:document xmlns:{ns}="{uri}" ', 1)
        (td / "word/document.xml").write_text(head + body_xml + final_sect + "</w:body></w:document>")
        # images
        rels = (td / "word/_rels/document.xml.rels").read_text()
        rels = re.sub(r'<Relationship [^>]*Target="media/[^"]*"/>', "", rels)
        media = td / "word/media"
        if media.exists():
            shutil.rmtree(media)
        media.mkdir()
        add = []
        for n, p in enumerate(doc.images, 1):
            shutil.copy(p, media / f"fig{n}.png")
            add.append(f'<Relationship Id="rIdImg{n}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                       f'relationships/image" Target="media/fig{n}.png"/>')
            if p.with_suffix(".svg").exists():
                shutil.copy(p.with_suffix(".svg"), media / f"fig{n}.svg")
                add.append(f'<Relationship Id="rIdSvg{n}" Type="http://schemas.openxmlformats.org/officeDocument/'
                           f'2006/relationships/image" Target="media/fig{n}.svg"/>')
        rels = rels.replace("</Relationships>", "".join(add) + "</Relationships>")
        (td / "word/_rels/document.xml.rels").write_text(rels)
        ct = (td / "[Content_Types].xml").read_text()
        for ext, mime in (("png", "image/png"), ("svg", "image/svg+xml")):
            if f'Extension="{ext}"' not in ct:
                ct = ct.replace("</Types>", f'<Default Extension="{ext}" ContentType="{mime}"/></Types>')
        (td / "[Content_Types].xml").write_text(ct)
        # subsection heading style: IEEE-like italic, left, Times 10 pt
        st = (td / "word/styles.xml").read_text()
        h2 = ('<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/>'
              '<w:next w:val="Normal"/><w:uiPriority w:val="9"/><w:unhideWhenUsed/><w:qFormat/><w:pPr><w:keepNext/>'
              '<w:keepLines/><w:spacing w:before="120" w:after="40" w:line="240" w:lineRule="auto"/><w:ind w:firstLine="0"/>'
              '<w:jc w:val="left"/><w:outlineLvl w:val="1"/></w:pPr><w:rPr><w:rFonts w:ascii="Times New Roman" '
              'w:hAnsi="Times New Roman" w:cs="Times New Roman" w:eastAsia="Times New Roman"/><w:i/><w:sz w:val="20"/>'
              '</w:rPr></w:style>')
        st = re.sub(r'<w:style w:type="paragraph" w:styleId="Heading2">.*?</w:style>', h2, st, flags=re.S)
        (td / "word/styles.xml").write_text(st)
        # document properties: the paper's own title and author (Word copies these into the PDF it saves),
        # not the template's, and no template preview picture
        plain = lambda t: html.escape(re.sub(r"\s+", " ", re.sub(r"\\\\|[{}]", " ", t)).strip())
        core = td / "docProps/core.xml"
        if core.exists():
            c = core.read_text()
            c = re.sub(r"<dc:title>.*?</dc:title>|<dc:title/>", f"<dc:title>{plain(title)}</dc:title>", c, flags=re.S)
            c = re.sub(r"<dc:creator>.*?</dc:creator>|<dc:creator/>", f"<dc:creator>{plain(name.group(1))}</dc:creator>", c, flags=re.S)
            c = re.sub(r"<cp:lastModifiedBy>.*?</cp:lastModifiedBy>|<cp:lastModifiedBy/>",
                       f"<cp:lastModifiedBy>{plain(name.group(1))}</cp:lastModifiedBy>", c, flags=re.S)
            c = re.sub(r"<dc:description>.*?</dc:description>", "<dc:description/>", c, flags=re.S)
            core.write_text(c)
        thumb = td / "docProps/thumbnail.jpeg"
        if thumb.exists():
            thumb.unlink()
            rr = td / "_rels/.rels"
            rr.write_text(re.sub(r'<Relationship [^>]*Target="docProps/thumbnail\.jpeg"/>', "", rr.read_text()))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:   # "w" overwrites in place
            for f in sorted(td.rglob("*")):
                if f.is_file():
                    z.write(f, f.relative_to(td).as_posix())
    return doc


def _find_soffice():
    for c in (os.environ.get("SOFFICE"), shutil.which("soffice"), shutil.which("libreoffice"),
              "/Applications/LibreOffice.app/Contents/MacOS/soffice"):
        if c and Path(c).exists():
            return c
    return None


def _pdf_pages(pdf: Path) -> list[str]:
    if shutil.which("pdftotext"):
        n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(pdf)], capture_output=True,
                                                             text=True).stdout).group(1))
        return [subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), str(pdf), "-"], capture_output=True,
                               text=True).stdout for i in range(1, n + 1)]
    from pypdf import PdfReader          # pip install pypdf
    return [pg.extract_text() or "" for pg in PdfReader(str(pdf)).pages]


def _norm(t: str) -> str:
    return re.sub(r"[^a-z]", "", t.lower())


def _page_of(pages: list[str], text: str, from_end: bool, start: int = 0) -> int | None:
    key = _norm(text)
    key = key[-30:] if from_end else key[:30]
    if len(key) < 12:
        return None
    for i, pg in enumerate(pages):
        if i < start:
            continue
        if key in _norm(pg.replace("-\n", "")):
            return i
    return None


def paginate(args, soffice: str, max_rounds: int = 8):
    """Word moves a full-width band that does not fit to the next page; LibreOffice and some other viewers draw it
    over the following text instead. Lay the document out with LibreOffice, find each band that would not fit
    where it stands, and start it on a fresh page explicitly. Same result in Word, correct everywhere else."""
    out = Path(args.out)
    for _ in range(max_rounds):
        doc = convert(Path(args.tex), out, Path(args.template), Path(args.figures_root))
        with tempfile.TemporaryDirectory() as td:
            subprocess.run([soffice, "--headless", f"-env:UserInstallation=file://{td}/profile", "--convert-to",
                            "pdf", "--outdir", td, str(out)], capture_output=True, timeout=300)
            pdfs = list(Path(td).glob("*.pdf"))
            if not pdfs:
                print("paginate: LibreOffice produced no PDF; leaving bands continuous")
                return doc
            pages = _pdf_pages(pdfs[0])
        moved = None
        for b in doc.bands:
            if b["id"] in NEW_PAGE:
                continue
            pp, pc = _page_of(pages, b["prev"], True), _page_of(pages, b["caption"], False)
            pl = _page_of(pages, b["last"], False, start=pc) if (b.get("last") and pc is not None) else None
            # moved: it did not fit after the text before it; split: it runs over a page break
            if pc is not None and ((pp is not None and pc > pp) or (pl is not None and pl > pc)):
                moved = b["id"]
                break
        if moved is None:
            return doc
        NEW_PAGE.add(moved)
        print(f"paginate: {moved} does not fit where it stands; starting it on a new page")
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", default=str(ROOT / "paper" / "main.tex"))
    ap.add_argument("--template", default=str(ROOT / "paper" / "template_word.docx"))
    ap.add_argument("--figures-root", default=str(ROOT), help="folder containing figures/ with the PNG versions")
    ap.add_argument("--out", default=str(ROOT / "paper" / "Saba_Martin.docx"))
    ap.add_argument("--float-boxes", action="store_true", help="full-width floats as floating boxes, not bands")
    ap.add_argument("--no-paginate", action="store_true", help="skip the LibreOffice layout check for wide floats")
    ap.add_argument("--new-page", default="", help="comma list of wide floats to start on a new page, e.g. fig7,tab7")
    a = ap.parse_args()
    global WIDE_MODE
    WIDE_MODE = "float" if a.float_boxes else "bands"
    NEW_PAGE.update(x.strip() for x in a.new_page.split(",") if x.strip())
    soffice = None if (a.no_paginate or a.float_boxes) else _find_soffice()
    if soffice:
        doc = paginate(a, soffice)
    else:
        if not a.no_paginate and not a.float_boxes:
            print("note: LibreOffice not found, so wide figures were not checked for page fit "
                  "(fine in Word; use --new-page to force any by hand)")
        doc = convert(Path(a.tex), Path(a.out), Path(a.template), Path(a.figures_root))
    print(f"wrote {a.out}: {len(doc.images)} figures, {len(doc.math)} equations, {len(doc.cite_order)} references")
    if NEW_PAGE:
        print("wide floats started on a new page:", ", ".join(sorted(NEW_PAGE)))
    if doc.missing:
        print("MISSING NUMBERS (rebuild with scripts/build_paper_assets.py):", ", ".join(sorted(doc.missing)))


if __name__ == "__main__":
    main()
