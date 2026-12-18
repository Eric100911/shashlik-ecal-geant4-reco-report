"""Assemble the reviewed Markdown chapters and embed every figure for offline use."""

import base64
from html import escape
from html.parser import HTMLParser
from pathlib import Path
import re
from urllib.parse import unquote

import markdown


DOCS = Path(__file__).resolve().parents[1] / "docs" / "reco"
CHAPTERS = (
    ("overview", "结果与约定"),
    ("energy", "能量刻度与粒子鉴别"),
    ("position", "位置与角度刻度"),
    ("pi0", "π⁰ 双光子重建"),
    ("collaboration", "合作者对照与交接"),
)

STYLE = """
* { box-sizing:border-box }
html { color:#172f40; background:#eef3f5; font:17px/1.8 system-ui,"Noto Sans CJK SC",sans-serif }
body { margin:0 auto; max-width:1120px; background:white }
header { background:#10304a; color:white; padding:3em 6% 2em }
header small { color:#99e2d3; letter-spacing:.13em }
header h1 { font-size:clamp(26px,4vw,42px); margin:.4em 0; line-height:1.35 }
nav { display:flex; flex-wrap:wrap; gap:1em; padding:1em 6%; background:#dceae9 }
nav a { color:#10304a; text-decoration:none; font-size:.92em; font-weight:600 }
section { margin:0 6%; padding:2.5em 0; border-bottom:1px solid #c5d3da }
section>small { font-weight:bold; color:#006e68; letter-spacing:.1em }
section h1 { margin:.3em 0 1em; font-size:1.65em }
h2,h3 { line-height:1.45; margin-top:1.7em; color:#174668 }
h2 { font-size:1.32em; border-left:.22em solid #10877d; padding-left:.55em }
h3 { font-size:1.1em }
a {color:#006e68}
img { display:block; margin:1.4em auto; max-width:100%; height:auto }
code { font-size:.9em; background:#edf3f5; padding:.08em .24em; overflow-wrap:anywhere }
pre { padding:1em; background:#edf3f5; white-space:pre-wrap }
blockquote { margin:1em 0; padding:.3em 1em; background:#eef8f6 }
.table { overflow:auto; margin:1.5em 0 }
table { border-collapse:collapse; width:100%; font-size:.88em; font-variant-numeric:tabular-nums }
th,td { text-align:right; border-bottom:1px solid #dae4e8; padding:.44em .62em }
th:first-child,td:first-child { text-align:left }
th { background:#16455b; color:white; white-space:nowrap }
tr:nth-child(even) { background:#f2f7f8 }
@media print {
  html { background:white; font-size:10pt }
  section { margin:0; break-before:page }
  nav { display:none }
  .table { overflow:visible }
  img { max-height:75vh; object-fit:contain }
  table,img,pre,tr { break-inside:avoid }
  h1,h2,h3 { break-after:avoid }
  th { color:black }
}
"""


class ImageCheck(HTMLParser):
    def __init__(self):
        super().__init__()
        self.count = 0

    def handle_starttag(self, tag, attrs):
        if tag == "img":
            if not dict(attrs).get("src", "").startswith("data:image/png;base64,"):
                raise ValueError("Found a figure without embedded PNG data")
            self.count += 1


def main():
    sections, links, figures = [], [], set()

    def embed(match):
        path = (DOCS / unquote(match.group(1))).resolve()
        if path.parent != DOCS / "figures" or path.suffix != ".png":
            raise ValueError(f"Invalid figure path: {path}")
        data = path.read_bytes()
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Invalid PNG: {path}")
        figures.add(path)
        return 'src="data:image/png;base64,' + base64.b64encode(data).decode("ascii") + '"'

    for index, (stem, label) in enumerate(CHAPTERS):
        source = (DOCS / f"{stem}.md").read_text(encoding="utf-8")
        body = markdown.markdown(source, extensions=["tables", "fenced_code", "sane_lists"])
        body = re.sub(r'src="([^"]+)"', embed, body)
        body = body.replace("<table>", '<div class="table"><table>').replace("</table>", "</table></div>")
        title = f"{index:02d} · {escape(label)}"
        links.append(f'<a href="#{stem}">{title}</a>')
        sections.append(f'<section id="{stem}"><small>{title}</small>{body}</section>')

    missing = set((DOCS / "figures").glob("*.png")) - figures
    if missing:
        raise ValueError(f"Figures absent from the report: {missing}")
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>采样量能器 · 刻度、粒子鉴别与双光子重建</title>
<style>{STYLE}</style></head><body>
<header><small>GEANT4　 /　 SHASHLIK ECAL　 /　 v01</small>
<h1>采样量能器的刻度与事例重建</h1>
光子与带电粒子的响应　·　入射点与方向　·　π⁰ 不变质量</header>
<nav>{''.join(links)}</nav><main>{''.join(sections)}</main></body></html>"""
    check = ImageCheck()
    check.feed(html)
    if check.count < len(figures) or not figures:
        raise ValueError("Check figure embedding")
    target = DOCS / "report.html"
    target.write_text(html, encoding="utf-8")
    print(f"{target}: {check.count} embedded images, {target.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
