"""Render report/report.html to report/technical_report.pdf with headless Chrome.

    python report/build.py

Two passes: the first finds on which page each heading, figure and table lands
(invisible markers read back with pypdf), the second writes those page numbers
into the table of contents and the lists of figures and tables.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
SRC = HERE / "report.html"
TMP = HERE / "_render.html"
PDF = HERE / "technical_report.pdf"
PROFILE = Path(tempfile.gettempdir()) / "landcover-report-chrome"

# entries: (kind, id, number, title); kinds: h1, h2, fig, tab
H1 = re.compile(r'<h1 id="(c\d+)"[^>]*><span class="num">([^<]*)</span>(.*?)</h1>', re.S)
H2 = re.compile(r'<h2 id="(c\d+-\d+)"[^>]*><span class="num">([^<]*)</span>(.*?)</h2>', re.S)
CAP = re.compile(r'<figcaption id="((?:fig|tab)\d+)"><b>([^<]*)</b>(.*?)</figcaption>', re.S)


def strip(s: str) -> str:
    return re.sub(r"<[^>]+>", "", s).strip()


def entries(html: str):
    out = []
    for m in re.finditer(r'<h1 id="c|<h2 id="c|<figcaption id="', html):
        pos = m.start()
        for rx, kind in ((H1, "h1"), (H2, "h2"), (CAP, None)):
            mm = rx.match(html, pos)
            if mm:
                k = kind or ("fig" if mm.group(1).startswith("fig") else "tab")
                out.append((k, mm.group(1), mm.group(2).strip(), strip(mm.group(3))))
                break
    return out


def with_markers(html: str, ents) -> str:
    for _, i, _, _ in ents:
        tag = f'id="{i}"'
        at = html.index(tag)
        close = html.index(">", at) + 1
        html = html[:close] + f'<span class="mk">QQ{i.replace("-", "x")}QQ</span>' + html[close:]
    return html


def lists_html(ents, pages) -> dict:
    def row(cls, num, title, i):
        p = pages.get(i, "")
        return (f'<a class="toc-row {cls}" href="#{i}"><span class="tn">{num}</span>'
                f'<span class="tt">{title}</span><span class="dots"></span><span class="tp">{p}</span></a>')

    toc = "".join(row(k, n, t, i) for k, i, n, t in ents if k in ("h1", "h2"))
    figs = "".join(row("lf", n, t.rstrip("."), i) for k, i, n, t in ents if k == "fig")
    tabs = "".join(row("lf", n, t.rstrip("."), i) for k, i, n, t in ents if k == "tab")
    return {"<!--TOC-->": toc, "<!--LOF-->": figs, "<!--LOT-->": tabs}


def render(html: str) -> None:
    TMP.write_text(html, encoding="utf-8")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--user-data-dir={PROFILE}", "--virtual-time-budget=20000",
                    f"--print-to-pdf={PDF}", TMP.as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def find_pages(ents) -> dict:
    reader = PdfReader(str(PDF))
    text = [p.extract_text() or "" for p in reader.pages]
    pages = {}
    for _, i, _, _ in ents:
        token = f"QQ{i.replace('-', 'x')}QQ"
        for n, t in enumerate(text, start=1):
            if token in t.replace(" ", ""):
                pages[i] = n
                break
    return pages, len(reader.pages)


def main() -> None:
    src = SRC.read_text(encoding="utf-8")
    ents = entries(src)
    marked = with_markers(src, ents)
    placeholder = {i: "00" for _, i, _, _ in ents}
    html = marked
    for k, v in lists_html(ents, placeholder).items():
        html = html.replace(k, v)
    render(html)
    pages, n = find_pages(ents)
    missing = [i for _, i, _, _ in ents if i not in pages]
    html = marked
    for k, v in lists_html(ents, pages).items():
        html = html.replace(k, v)
    render(html)
    pages2, n2 = find_pages(ents)
    moved = [i for i in pages if pages2.get(i) != pages[i]]
    TMP.unlink()
    print(f"{PDF.name}: {n2} pages, {len(ents)} entries, missing markers {missing}, moved after pass 2 {moved}")


if __name__ == "__main__":
    main()
