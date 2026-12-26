"""流程圖、章首定位條與概念圖。

  pipeline_html(r)       單粒子分析全流程（資料在 tools/pipeline.yml）
  locator_html(p, by)    「你在這一步」定位條
  flow_html(r, spec)     演算法流程圖（資料在 content/figs/flows.yml）
  concept(name)          概念圖的面板（tools/concepts.py）

文字與公式都是 HTML，SVG 只畫幾何，所以手機上字級不會跟著縮小。
"""
import html
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PIPE = yaml.safe_load((ROOT / "tools/pipeline.yml").read_text(encoding="utf-8"))
STEP = {s["n"]: s for s in PIPE["steps"]}
FLOWS = yaml.safe_load((ROOT / "content/figs/flows.yml").read_text(encoding="utf-8"))
ARROW = ('<svg class="ar" viewBox="0 0 28 12" aria-hidden="true"><path d="M1 6H20"/>'
         '<path class="hd" d="M19 1.5 27 6 19 10.5z"/></svg>')


def url(ref):
    stem, _, frag = ref.partition("#")
    return f"{stem}.html" + (f"#{frag}" if frag else "")


# ── 全流程圖 ────────────────────────────────────────────────────────────
def _card(r, s, site):
    src = ROOT / f"out/spa_overview/tile-{s['tile']}.webp"
    dest = site / "img/spa_overview" / src.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    photo = " photo" if s["tile"] in ("movie", "motion", "ctf", "pick", "class2d") else ""
    back = f'<span class="p-back">↩ {s["back"]}</span>' if s.get("back") else ""
    return (f'<li class="p-card" data-n="{s["n"]}"><div class="p-img{photo}"><img src="img/spa_overview/{src.name}" alt="{s["name"]}示意" loading="lazy"></div>'
            f'<div class="p-txt"><a class="p-name" href="{url(s["to"])}"><span class="p-no">{s["n"]}</span>{s["name"]}</a>'
            f'<span class="p-io">{r.fill(r.inline(s["io"]))}</span>'
            f'<span class="p-est r-{s["role"]}">{r.fill(r.inline(s["est"]))}</span>'
            f'<span class="p-ch">第 {s["ch"]} 章</span>{back}</div></li>')


def _loops():
    """第二列回到第一列：一根主幹往上，分岔到第 2、3、4 步；另一條線是第 4 步換行到第 5 步。"""
    x = {1: 12.5, 2: 37.5, 3: 62.5, 4: 87.5}
    seg = []
    ln = lambda x1, y1, x2, y2, c="": seg.append(f'<line x1="{x1}%" y1="{y1}" x2="{x2}%" y2="{y2}"{f" class={chr(34)}{c}{chr(34)}" if c else ""}/>')
    ln(97, 0, 97, 78), ln(97, 78, x[1], 78), ln(x[1], 78, x[1], 100, "to")
    ln(x[3], 108, x[3], 44, "back"), ln(x[2], 44, x[4], 44, "back")
    for k in (2, 3, 4):
        ln(x[k], 44, x[k], 10, "back to-b")
    lab = "".join(f'<a class="p-lab" style="left:{x[q["to"]]}%" href="{url(q["link"])}">{q["text"]}</a>' for q in PIPE["loops"])
    return ('<div class="p-gut" aria-hidden="false"><svg aria-hidden="true"><defs>'
            '<marker id="pm-a" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" refX="8" refY="4.5" orient="auto"><path d="M0 0 9 4.5 0 9z" class="hd"/></marker>'
            '<marker id="pm-b" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" refX="8" refY="4.5" orient="auto"><path d="M0 0 9 4.5 0 9z" class="hb"/></marker></defs>'
            f'{"".join(seg)}</svg>{lab}</div>')


def pipeline_html(r, site, by, cap, uid="pipeline-map"):
    rows = []
    for k, b in enumerate(PIPE["bands"]):
        cards = "".join(_card(r, STEP[n], site) for n in b["steps"])
        side = ""
        if k == 2:
            chips = "".join(f'<a href="{t}.html">{by[t].num}　{html.escape(by[t].meta.get("short", by[t].title))}</a>' for t in PIPE["tools"])
            side = ('<div class="p-side"><p><b>兩半分開。</b>從第 7 步起把粒子分成兩半，各自精修，第 9 步才拿兩張半圖互相比對。</p>'
                    f'<div class="p-tools"><b>跨步驟的共用工具</b><div>{chips}</div></div></div>')
        rows.append(f'<div class="p-band b{k + 1}"><div class="p-bname"><b>{b["name"]}</b>{b["desc"]}</div>'
                    f'{side}<ol class="p-row" start="{b["steps"][0]}">{cards}</ol></div>')
        if k == 0:
            rows.append(_loops())
        if k == 1:
            rows.append('<div class="p-gut p-gut2"><svg aria-hidden="true"><line x1="62.5%" y1="0" x2="62.5%" y2="44" class="to"/></svg>'
                        '<span class="p-lab" style="left:62.5%">兩張半圖</span></div>')
    legend = ('<div class="p-leg"><span class="r-V">結構 $V$</span><span class="r-pose">位置與姿態</span><span class="r-H">顯微鏡 $H$</span>'
              '<span class="r-z">構形 $z$</span><span class="p-leg-b">虛線：有了好的 $V$ 之後，回頭改善前面的步驟</span></div>')
    return (f'<figure class="pipe" id="{uid}">{r.fill(r.inline(legend))}<div class="p-wrap">{"".join(rows)}</div>'
            f'<figcaption>{r.fill(r.inline(cap))}</figcaption></figure>')


# ── 章首定位條 ──────────────────────────────────────────────────────────
def locator_html(p, by):
    w = PIPE["where"].get(p.stem)
    if not w:
        return ""
    tool = isinstance(w, dict)
    on = [s["n"] for s in PIPE["steps"]] if w == "all" else (w["tool"] if tool else w)
    dots, last = [], None
    for b in PIPE["bands"]:
        for n in b["steps"]:
            s = STEP[n]
            c = ("tool" if tool else "on") if n in on and w != "all" else ("all" if w == "all" else "")
            cur = ' aria-current="step"' if c == "on" else ""
            dots.append(f'<li class="{c}{" cut" if n in (5, 9) else ""}"{cur}><a href="{url(s["to"])}"><i>{n}</i><span>{s["name"]}</span></a></li>')
    names = "、".join(STEP[n]["name"] for n in on)
    lab = p.group["id"] == "lab"
    txt = ("這一章看整條流程" if w == "all" and not lab else "我們的工作分布在整條流程" if w == "all" else
           f"共用工具，用在：{names}" if tool else f"這項研究對應的步驟：{names}" if lab else f"你在這一步：{names}")
    return (f'<nav class="loc" aria-label="這一頁在流程中的位置"><p>{txt}</p><ol>{"".join(dots)}</ol></nav>')


# ── 演算法流程圖 ────────────────────────────────────────────────────────
def flow_html(r, name):
    f = FLOWS[name]
    m = lambda s: r.fill(r.inline(str(s)))

    def node(q, last=False, first=False):
        if "loop" in q:
            z = q["loop"]
            return (f'<div class="fl-loop"><div class="fl-back"><span>{m(z["label"])}</span></div>{seq(z["items"])}'
                    f'<div class="fl-test"><b>{m(z["test"])}</b><span class="no">{m(z.get("no", "否：回到上面"))}</span>'
                    f'<span class="yes">{m(z.get("yes", "是：往下"))}</span></div></div>')
        if "lanes" in q:
            k = len(q["lanes"])
            return (f'<div class="fl-lanes{" end" if last else ""}{" start" if first else ""}" style="--k:{k}">' + (f'<div class="fl-alt">{m(q["alt"])}</div>' if q.get("alt") else "") + "".join(
                f'<div class="fl-lane"><div class="fl-ltitle">{m(z["title"])}</div>{seq(z["items"])}</div>' for z in q["lanes"]) + "</div>")
        kind = next(k for k in ("io", "op", "pick", "wall") if k in q)
        d = f'<div class="fl-d">{m(q["d"])}</div>' if q.get("d") else ""
        c = f' r-{q["c"]}' if q.get("c") else ""
        return f'<div class="fl-n fl-{kind}{c}"><b>{m(q[kind])}</b>{d}</div>'

    def seq(items):
        out = []
        for i, q in enumerate(items):
            if i:
                lab = items[i - 1].get("out", "")
                out.append(f'<div class="fl-e">{ARROW}<span>{m(lab) if lab else ""}</span></div>')
            out.append(node(q, i == len(items) - 1, i == 0))
        return "".join(out)

    note = f'<p class="fl-note">{m(f["note"])}</p>' if f.get("note") else ""
    return f'<div class="flow {"fl-row" if f.get("dir") == "row" and len(f["items"]) < 6 else ""}"><div class="fl-seq">{seq(f["items"])}</div>{note}</div>'
