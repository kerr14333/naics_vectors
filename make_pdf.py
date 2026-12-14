"""Render GUIDE.md to GUIDE.pdf in the style of an academic paper.

Markdown -> HTML (Python-Markdown) -> PDF (headless Chrome or Edge).
The page layout comes from the CSS below: serif type, justified text, a centered
title block with an abstract, a table of contents, tables with horizontal rules only,
and page numbers.

The first paragraph of GUIDE.md becomes a note under the title, and the paragraph that
starts with "**Summary.**" becomes the abstract.

Run: uv run python make_pdf.py
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent
SRC, OUT = ROOT / "GUIDE.md", ROOT / "GUIDE.pdf"
SHORT_TITLE = "Embedding NAICS codes"  # running header on every page but the first

BROWSERS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "google-chrome", "chromium", "chromium-browser", "microsoft-edge",
]

CSS = """
/* ---------- page: US Letter, 1-inch margins, page number at the bottom ---------- */
@page {
  size: Letter; margin: 1in 1in 0.9in;
  @top-right { content: "%(short)s"; font: italic 9pt Cambria, Georgia, serif; color: #555; }
  @bottom-center { content: counter(page); font: 10pt Cambria, Georgia, serif; }
}
@page :first { @top-right { content: none; } }

/* ---------- body text ---------- */
body { font-family: Cambria, Georgia, "Times New Roman", serif; font-size: 11pt;
       line-height: 1.42; color: #000; }
p { margin: 0 0 0.55em; text-align: justify; hyphens: auto; orphans: 3; widows: 3; }
li { text-align: justify; hyphens: auto; margin-bottom: 0.15em; }
li:has(code), p:has(code) { text-align: left; }  /* long code paths stretch justified lines */
ul, ol { margin: 0.2em 0 0.6em; padding-left: 1.6em; }
strong { font-weight: bold; }
a { color: inherit; text-decoration: none; }

/* ---------- title block ---------- */
.titleblock { text-align: center; margin: 0.6in 0 0.25in; }
.titleblock h1 { font-size: 19pt; font-weight: bold; line-height: 1.25; margin: 0 0 0.35em; border: none; }
.titleblock .sub { font-size: 11.5pt; font-style: italic; margin: 0 0 0.2em; text-align: center; }
.titleblock .date { font-size: 10.5pt; margin: 0; text-align: center; }

.abstract { margin: 0.3in 0.55in 0.2in; font-size: 10pt; }
.abstract h2 { font-size: 10.5pt; text-align: center; margin: 0 0 0.4em; font-variant: small-caps;
               letter-spacing: 0.04em; counter-increment: none; }
.abstract p { text-align: justify; margin-bottom: 0.5em; }
.abstract .note { font-style: italic; }

/* ---------- contents ---------- */
.contents { margin: 0.15in 0.55in 0; font-size: 10pt; page-break-after: always; }
.contents h2 { font-size: 10.5pt; text-align: center; font-variant: small-caps; letter-spacing: 0.04em;
               margin: 0 0 0.4em; }
.contents ul { list-style: none; padding: 0; margin: 0; column-count: 2; column-gap: 0.4in; }
.contents li { text-align: left; margin: 0 0 0.2em; }
.contents ul ul { display: none; }   /* top-level sections only */

/* ---------- headings ---------- */
h2 { font-size: 13pt; font-weight: bold; margin: 1.5em 0 0.5em; page-break-after: avoid; }
h3 { font-size: 11pt; font-weight: bold; font-style: italic; margin: 1.1em 0 0.35em;
     page-break-after: avoid; }

/* ---------- tables: horizontal rules only, like LaTeX booktabs ---------- */
table { border-collapse: collapse; margin: 0.8em auto 1em; font-size: 9.5pt; line-height: 1.3;
        page-break-inside: avoid; border-top: 1.4px solid #000; border-bottom: 1.4px solid #000; }
thead th { border-bottom: 0.8px solid #000; font-weight: bold; }
th, td { padding: 0.28em 0.7em; vertical-align: top; text-align: left; }
td { text-align: left; }

/* ---------- code ---------- */
code { font-family: Consolas, "Courier New", monospace; font-size: 9pt; }
pre { margin: 0.5em 0 0.8em; padding: 0.45em 0.7em; background: #f6f6f6;
      border-top: 0.6px solid #999; border-bottom: 0.6px solid #999;
      white-space: pre-wrap; overflow-wrap: anywhere; page-break-inside: avoid; }
pre code { font-size: 8.6pt; line-height: 1.35; }
img { max-width: 100%%; display: block; margin: 0.6em auto; break-inside: avoid; }
"""


def find_browser() -> str:
    for b in BROWSERS:
        path = shutil.which(b) or (b if Path(b).exists() else None)
        if path:
            return path
    sys.exit("no Chrome or Edge found; install one or add it to BROWSERS in make_pdf.py")


LIST_ITEM = re.compile(r"^\s*(?:[-*]|\d+\.)\s")


def blank_line_before_lists(text: str) -> str:
    """GitHub starts a list right after a paragraph line; Python-Markdown needs a blank line first."""
    out, in_code, prev = [], False, ""
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        if not in_code and LIST_ITEM.match(line) and prev.strip() and not LIST_ITEM.match(prev) \
                and not prev.startswith("  "):
            out.append("")
        out.append(line)
        prev = line
    return "\n".join(out)


def front_matter(body: str, toc: str) -> str:
    """Replace the title and the two opening paragraphs with a paper-style front page:
    title block, abstract (the "Summary." paragraph plus the reader note), contents."""
    m = re.match(r"\s*<h1[^>]*>(.*?)</h1>\s*<p>(.*?)</p>\s*<p><strong>Summary\.</strong>\s*(.*?)</p>",
                 body, flags=re.S)
    if not m:
        sys.exit("GUIDE.md must start with a title, a reader-note paragraph and a **Summary.** paragraph")
    title, note, summary = m.groups()
    main_title, _, subtitle = title.partition(": ")
    main_title = main_title if subtitle else title
    if main_title.lower() == "guide":  # "Guide: embedding NAICS codes, ..." -> title + subtitle
        main_title, subtitle = subtitle[:1].upper() + subtitle[1:], "A guide to the naics_vectors scripts"
    front = (
        f'<div class="titleblock"><h1>{main_title}</h1>'
        f'<p class="sub">{subtitle}</p>'
        f'<p class="date">{date.today():%B %Y}</p></div>'
        f'<div class="abstract"><h2>Abstract</h2><p>{summary}</p><p class="note">{note}</p></div>'
        f'<div class="contents"><h2>Contents</h2>{toc}</div>'
    )
    return front + body[m.end():]


def main() -> None:
    md = markdown.Markdown(extensions=["tables", "fenced_code", "sane_lists", "toc"],
                           extension_configs={"toc": {"toc_depth": "2-3"}})
    body = md.convert(blank_line_before_lists(SRC.read_text(encoding="utf-8")))
    body = front_matter(body, md.toc)
    # A "|" inside a table cell is written "\|" in Markdown so it doesn't end the cell;
    # inside code the backslash survives conversion, so remove it here.
    body = body.replace("\\|", "|")
    html = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
            f'<base href="{ROOT.as_uri()}/">'
            f"<title>NAICS embeddings guide</title><style>{CSS % {'short': SHORT_TITLE}}</style>"
            f"</head><body>{body}</body></html>")
    before = OUT.stat().st_mtime if OUT.exists() else 0
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "guide.html"
        page.write_text(html, encoding="utf-8")
        subprocess.run([find_browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={OUT}", page.as_uri()],
                       check=True, capture_output=True, timeout=120)
    if not OUT.exists() or OUT.stat().st_mtime == before:
        sys.exit(f"{OUT} was not updated; is it open in a PDF viewer? Close it and run again.")
    print(f"written: {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
