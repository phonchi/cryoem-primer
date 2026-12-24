#!/usr/bin/env python3
"""python tools/fetch_bib.py <名稱>：由 content/bib/<名稱>.txt（每行「鍵 DOI」）向 Crossref 取得書目，
寫進 content/bib/<名稱>.bib。任何 .bib 已有的鍵不重抓；印出的題名要逐一確認是不是想引用的那一篇。

arXiv 的 DOI 不在 Crossref，改向 doi.org 逐筆取得。
"""
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "content/bib"
NAME = sys.argv[1]
BIB = R / f"{NAME}.bib"
UA = {"User-Agent": "bib-fetch/1.0"}


def fetch(url, headers=UA):
    for i in range(4):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=40).read().decode("utf-8")
        except Exception as e:                       # noqa: BLE001
            err = e
            time.sleep(2 * (i + 1))
    print("  ", err, url[:80])


def clean(s):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html.unescape(s))).replace("{", "").replace("}", "").replace("&", "\\&").strip()


def entry(key, m):
    j = (m.get("container-title") or [m.get("institution", [{}])[0].get("name", "") if m.get("institution") else m.get("publisher", "")])[0:1]
    title = clean((m.get("title") or [""])[0])
    au = " and ".join(clean(f"{a['family']}, {a.get('given', '')}") for a in m.get("author", []) if "family" in a)
    y = (m.get("published-print") or m.get("issued"))["date-parts"][0][0]
    f = {"title": "{" + title + "}", "author": au, "journal": clean(j[0]) if j else "", "year": y, "volume": m.get("volume"),
         "number": m.get("issue"), "pages": (m.get("page") or m.get("article-number") or "").replace("-", "--"), "doi": m["DOI"]}
    return f"@article{{{key},\n" + ",\n".join(f"  {k} = {{{v}}}" for k, v in f.items() if v) + "\n}\n"


old = BIB.read_text(encoding="utf-8") if BIB.exists() else ""
have = {k for f in [*R.glob("*.bib"), R.parents[1] / "book/references.bib"] for k in re.findall(r"^\s*@\w+\{([^,]+),", f.read_text(encoding="utf-8"), re.M)}
todo = [ln.split()[:2] for ln in (R / f"{NAME}.txt").read_text().splitlines() if ln.strip() and not ln.startswith("#")]
todo = [(k, d) for k, d in todo if k not in have]
arx, cr = [t for t in todo if "arxiv" in t[1].lower()], [t for t in todo if "arxiv" not in t[1].lower()]
new, miss = [], []
for i in range(0, len(cr), 25):
    q = ",".join("doi:" + d for _, d in cr[i:i + 25])
    t = fetch("https://api.crossref.org/works?rows=25&filter=" + urllib.parse.quote(q, safe=":,"))
    got = {m["DOI"].lower(): m for m in json.loads(t)["message"]["items"]} if t else {}
    for k, d in cr[i:i + 25]:
        m = got.get(d.lower())
        if m:
            new.append(entry(k, m)); print("✓", k, "|", clean((m.get("title") or ["?"])[0])[:90])
        else:
            miss.append(k); print("✗", k, d)
for k, d in arx:
    t = fetch(f"https://doi.org/{d}", {**UA, "Accept": "application/x-bibtex"})
    if t:
        t = re.sub(r"^\s*@(\w+)\{[^,]*,", f"@article{{{k},", t.strip(), count=1)
        t = re.sub(r"(copyright|keywords|url)\s*=\s*\{.*?\},?\n?", "", t).replace("publisher", "journal")
        new.append(t + "\n"); print("✓", k, re.search(r"title\s*=\s*\{(.*?)\}", t).group(1)[:80])
    else:
        miss.append(k)
BIB.write_text(old.rstrip() + "\n\n" + "\n".join(new), encoding="utf-8")
sys.exit(bool(miss))
