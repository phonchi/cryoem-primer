#!/usr/bin/env python3
"""把影像處理四章從 Jupyter Book 的輸出搬進新版型（內容不改）。

先用 make legacy-book 建出 book/_build/html，再跑這支。
"""
import re
import shutil
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
HTML, DEST = ROOT / "book/_build/html", ROOT / "content/legacy"
STEMS = ["01_image_basics", "02_filter_segment", "03_fourier", "04_wavelet"]
OLD2NEW = {"00_intro": "index", "05_background": "spa_overview", "05_image_formation": "image_formation",
           "07_synthetic_data": "synthetic_data", "08_resources": "tools_data", "appendix_conventions": "conventions"}

static = DEST / "static"
shutil.rmtree(DEST, ignore_errors=True)
static.mkdir(parents=True)
for s in STEMS:
    soup = BeautifulSoup((HTML / f"{s}.html").read_text(encoding="utf-8"), "html.parser")
    art = soup.select_one("article.bd-article") or soup.select_one("article")
    top = art.find("section")
    h1 = top.find("h1")
    for a in h1.select(".headerlink"):
        a.decompose()
    title = h1.get_text().strip()
    h1.decompose()
    for t in top.select("a.headerlink, .copybtn, script[src*=thebe]"):
        t.decompose()
    for img in top.select("img[src], source[src], video[src]"):
        src = img["src"]
        if src.startswith(("http", "data:")):
            continue
        f = (HTML / src).resolve()
        shutil.copyfile(f, static / f.name)
        img["src"] = f"legacy/{f.name}"
    for a in top.select("a[href]"):
        h = a["href"]
        if h.startswith(("http", "#", "mailto")):
            continue
        stem, _, frag = h.partition("#")
        base = stem[:-5] if stem.endswith(".html") else None
        if base:
            a["href"] = OLD2NEW.get(base, base) + ".html" + (f"#{frag}" if frag and base not in OLD2NEW else "")
        elif (HTML / stem).exists():
            f = (HTML / stem).resolve()
            shutil.copyfile(f, static / f.name)
            a["href"] = f"legacy/{f.name}"
    intro = [c for c in top.children if getattr(c, "name", None) and c.name != "section"]
    secs = top.find_all("section", recursive=False)
    out = ['<div class="legacy">'] + [str(c) for c in intro] + [str(x) for x in secs] + ["</div>"]
    (DEST / f"{s}.html").write_text("\n".join(out), encoding="utf-8")
    print(s, title, len(secs), "節", len("".join(out)) // 1024, "KB")
