#!/usr/bin/env python3
"""把 content/*.md 組成 site/*.html。

用法：python tools/build.py [頁名 ...]      不給頁名就建全站
內容寫在 content/<頁>.md（開頭是 YAML），順序在 tools/site.yml，樣式在 tools/template/。
site/ 是產物，不要手改。

Markdown 之外可用的寫法：
  ## 標題 {#id}                 一節；自動編號、進目錄
  ::: proof 標題 … :::          收合推導（detail、thm、info、key、warn 同理）
  $$ … $$ (eq:name)             編號公式；[[eq:name]] 引用
  [@key; @key2] 或 [-@key]      文獻（後者是敘述式）
  [[stem#id|文字]]              站內連結；[[stem]] 自動變成「第 N 章」，[[#id]] 變成「第 N.k 節」
  {{code 名稱}} {{out 名稱}}     src/<頁>/<名稱>.py 的程式與輸出
  {{run 名稱 | 標題}}           收合的程式＋輸出
  {{fig 名稱 | 圖說}}           程式產生的圖
  {{steps 名稱 | 標題}}         逐步動畫
  {{pipeline | 圖說}}            單粒子分析全流程（tools/pipeline.yml）
  {{flow 名稱 | 圖說}}          演算法流程圖（content/figs/flows.yml）
  {{concept 名稱 | 圖說}}       概念圖（tools/concepts.py）
  {{v 名稱.鍵:.2f}}             程式算出的數值，直接代入正文；陣列寫 {{v 名稱.鍵.0:.2f}}
"""
from __future__ import annotations

import html
import json
import re
import shutil
import sys
from pathlib import Path

import yaml
from markdown_it import MarkdownIt
from mdit_py_plugins.container import container_plugin
from mdit_py_plugins.deflist import deflist_plugin
from mdit_py_plugins.dollarmath import dollarmath_plugin
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bib import Bibliography  # noqa: E402
import concepts  # noqa: E402
import diagrams  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONTENT, SRC, OUT, SITE, TPL = (ROOT / d for d in
                                ("content", "src", "out", "site", "tools/template"))
CFG = yaml.safe_load((ROOT / "tools/site.yml").read_text(encoding="utf-8"))
BIB = Bibliography(ROOT / "book/references.bib", *sorted((CONTENT / "bib").glob("*.bib")))
BASE = CFG["base_url"].rstrip("/")


def h1(t):
    """標題裡帶連字號的英文名稱不拆行。"""
    return re.sub(r"[A-Za-zγ0-9]+(?:-[A-Za-z0-9]+)+|前向算子", r'<span class="nb">\g<0></span>', t)


class BuildError(SystemExit):
    pass


# ── 頁面表 ──────────────────────────────────────────────────────────────
class Page:
    def __init__(self, stem, group, num):
        self.stem, self.group, self.num = stem, group, num
        self.path = CONTENT / f"{stem}.md"
        self.meta, self.text, self.legacy = {}, "", None
        if self.path.exists():
            raw = self.path.read_text(encoding="utf-8")
            m = re.match(r"---\n(.*?)\n---\n", raw, re.S)
            if not m:
                raise BuildError(f"{self.path.name} 沒有 YAML 開頭")
            self.meta, self.text = yaml.safe_load(m.group(1)), raw[m.end():]
        legacy = CONTENT / "legacy" / f"{stem}.html"
        if legacy.exists():
            self.legacy = legacy.read_text(encoding="utf-8")

    @property
    def exists(self):
        return self.path.exists()

    @property
    def title(self):
        return self.meta.get("title", self.stem)

    @property
    def file(self):
        return f"{self.stem}.html"


def load_pages():
    pages = []
    for g in CFG["groups"]:
        for item in g["pages"]:
            pages.append(Page(item["stem"], g, str(item["num"])))
    return pages


PAGES = load_pages()
BY = {p.stem: p for p in PAGES}


# ── Markdown ────────────────────────────────────────────────────────────
KINDS = {"proof": ("details", "推導"), "detail": ("details", ""), "thm": ("box", ""),
         "info": ("box", ""), "win": ("box", ""), "key": ("box", ""), "warn": ("box", "")}


def _container(md, kind):
    mode, prefix = KINDS[kind]

    def render(self, tokens, idx, _opts, env):
        if tokens[idx].nesting != 1:
            return "</div></details>\n" if mode == "details" else "</div>\n"
        title = tokens[idx].info.strip()[len(kind):].strip()
        label = md.renderInline(title, env) if title else ""
        if mode == "details":
            tag = prefix or "補充"
            head = f'<span class="ftag">{tag}</span><span>{label}</span>'
            return (f'<details class="fold {kind}"><summary>{head}</summary>'
                    f'<div class="fold-body">\n')
        lab = f'<div class="box-label">{label}</div>' if label else ""
        return f'<div class="box {kind}">{lab}\n'

    md.use(container_plugin, kind, render=render)


def code_html(text, lang="python"):
    lang = lang or "text"
    if lang == "pseudo":
        return pseudo_html(text)
    body = highlight(text.rstrip("\n") + "\n", get_lexer_by_name(lang),
                     HtmlFormatter(nowrap=True))
    return f'<div class="code" tabindex="0"><pre><code>{body}</code></pre></div>'


PKW = r"\b(for|each|while|if|else|elseif|return|repeat|until|do|in|to|and|or|not|input|output)\b"


def inline_code_math(s):
    """pseudocode 內只跳脫 HTML；關鍵字上色。"""
    s = html.escape(s, quote=False)
    s = re.sub(PKW, r'<span class="kw">\1</span>', s)
    return re.sub(r"(//.*)$", r'<span class="com">\1</span>', s)


def pseudo_html(text, uid=""):
    lines = text.rstrip("\n").split("\n")
    title, body = "", lines
    if lines and lines[0].startswith("# "):
        title, body = lines[0][2:], lines[1:]
    out = [f'<div class="pseudo" tabindex="0"{f" id={chr(34)}{uid}{chr(34)}" if uid else ""}>']
    if title:
        out.append(f'<div class="ps-title">{html.escape(title)}</div>')
    for i, ln in enumerate(body, 1):
        ind = len(ln) - len(ln.lstrip(" "))
        out.append(f'<div class="ps-line" data-l="{i}"><span class="ps-no">{i}</span>'
                   f'<span class="ps-txt" style="--ind:{ind}ch">{inline_code_math(ln.strip())}</span></div>')
    return "".join(out) + "</div>"


def make_md():
    md = MarkdownIt("commonmark", {"html": True, "typographer": False}).enable(["table", "strikethrough"])
    md.use(dollarmath_plugin, allow_labels=True, allow_space=False, double_inline=True)
    md.use(deflist_plugin)
    for k in KINDS:
        _container(md, k)

    def esc(s):
        return html.escape(s.strip("\n"), quote=False)

    def math_inline(self, tokens, idx, *_):
        return f'<span class="math">\\({esc(tokens[idx].content)}\\)</span>'

    def math_block(self, tokens, idx, *_):
        return f'<div class="math-block" tabindex="0">\\[{esc(tokens[idx].content)}\\]</div>\n'

    def math_label(self, tokens, idx, _o, env):
        lab = tokens[idx].info
        n = env["eqs"][lab]
        return (f'<div class="math-block numbered" id="{lab.replace(":", "-")}" tabindex="0">'
                f'\\[{esc(tokens[idx].content)}\\]<span class="eqno">({n})</span></div>\n')

    md.add_render_rule("math_inline", math_inline)
    md.add_render_rule("math_inline_double", math_block)
    md.add_render_rule("math_block", math_block)
    md.add_render_rule("math_block_label", math_label)
    md.add_render_rule("fence", lambda self, t, i, *_: code_html(t[i].content, t[i].info.strip()) + "\n")
    md.add_render_rule("table_open", lambda *_: '<div class="table-wrap" tabindex="0"><table>\n')
    md.add_render_rule("table_close", lambda *_: "</table></div>\n")
    return md


# ── 程式與輸出 ──────────────────────────────────────────────────────────
def script_text(stem, name):
    f = SRC / stem / f"{name}.py"
    if not f.exists():
        raise BuildError(f"{stem}: 找不到程式 {f.relative_to(ROOT)}")
    return f.read_text(encoding="utf-8")


def visible_code(text):
    text = re.sub(r"^# hide\n.*?^# show\n", "", text, flags=re.S | re.M)
    text = re.sub(r"^# hide\n.*\Z", "", text, flags=re.S | re.M)
    text = re.sub(r"^from _lab import .*\n", "", text, flags=re.M)
    return text.strip("\n") + "\n"


def out_file(stem, name, suffix):
    f = OUT / stem / f"{name}{suffix}"
    if not f.exists():
        raise BuildError(f"{stem}: 缺少輸出 {f.relative_to(ROOT)}，先跑 tools/run_src.py {stem}")
    return f


def value(stem, ref):
    m = re.fullmatch(r"([\w-]+)\.([\w-]+)(?:\.(\d+))?(?::(.+))?", ref)
    if not m:
        raise BuildError(f"{stem}: 數值寫法錯誤 {ref}")
    name, key, idx, fmt = m.groups()
    vals = json.loads(out_file(stem, name, ".values.json").read_text(encoding="utf-8"))
    if key not in vals:
        raise BuildError(f"{stem}: {name} 沒有輸出數值 {key}")
    v = vals[key][int(idx)] if idx else vals[key]
    return format(v, fmt) if fmt else str(v)


def out_html(stem, name):
    txt = out_file(stem, name, ".txt").read_text(encoding="utf-8").rstrip()
    return (f'<div class="out" tabindex="0"><span class="out-tag">輸出</span>'
            f'<pre>{html.escape(txt, quote=False)}</pre></div>')


def fig_src(stem, name):
    for ext in (".svg", ".webp", ".png"):
        f = OUT / stem / f"{name}{ext}"
        if f.exists():
            dest = SITE / "img" / stem / f.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dest)
            return f"img/{stem}/{f.name}"
    f = CONTENT / "img" / stem / name
    if f.exists():
        dest = SITE / "img" / stem / f.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
        return f"img/{stem}/{f.name}"
    raise BuildError(f"{stem}: 找不到圖 {name}")


# ── 單頁轉換 ────────────────────────────────────────────────────────────
class Render:
    def __init__(self, page):
        self.p, self.md = page, make_md()
        self.slots, self.cited, self.figno, self.diano = [], [], 0, 0
        self.env = {"eqs": {}}
        self.sections = []
        self.suffix = self.disambiguate()

    def disambiguate(self):
        """同一頁有兩筆「作者＋年份」相同時，依出現順序加 a、b。"""
        groups = {}
        for k in dict.fromkeys(re.findall(r"@([\w:-]+)", self.p.text or "")):
            if k in BIB:
                groups.setdefault((BIB.author(k), BIB.year(k)), []).append(k)
        return {k: chr(97 + i) for ks in groups.values() if len(ks) > 1 for i, k in enumerate(ks)}

    def year(self, k):
        return BIB.year(k) + self.suffix.get(k, "")

    def slot(self, h, block=True):
        self.slots.append(self.polish(h) if 'class="dia ' in h else h)
        k = f"SLOT{len(self.slots) - 1}TOLS"
        return f"\n\n<div>{k}</div>\n\n" if block else k

    def inline(self, s):
        return self.md.renderInline(self.pre_inline(s), self.env)

    def cite(self, m):
        body = m.group(1)
        narrative = body.startswith("-")
        keys = re.findall(r"@([\w:-]+)", body)
        for k in keys:
            if k not in BIB:
                raise BuildError(f"{self.p.stem}: 書目沒有 {k}")
            if k not in self.cited:
                self.cited.append(k)
        if narrative:
            return "、".join(f'<a class="cite" href="#ref-{k}">{BIB.author(k)}（{self.year(k)}）</a>' for k in keys)
        return "（" + "；".join(f'<a class="cite" href="#ref-{k}">{BIB.author(k)}, {self.year(k)}</a>'
                               for k in keys) + "）"

    def link(self, m):
        tgt, txt = m.group(1), m.group(2)
        if tgt.startswith("eq:"):
            if tgt not in self.env["eqs"]:
                raise BuildError(f"{self.p.stem}: 沒有公式 {tgt}")
            return f'<a class="eqref" href="#{tgt.replace(":", "-")}">({self.env["eqs"][tgt]})</a>'
        stem, _, frag = tgt.partition("#")
        if stem and stem not in BY:
            raise BuildError(f"{self.p.stem}: 站內連結指向不存在的頁 {stem}")
        if not stem and not txt:
            if frag in self.subs:
                txt = f"「{self.subs[frag]}」"
            elif frag not in self.secno:
                raise BuildError(f"{self.p.stem}: 沒有這一節 #{frag}")
            else:
                txt = f"第 {self.secno[frag]} 節"
        text = txt or BY[stem].meta.get("short") or BY[stem].title
        if stem and not txt and BY[stem].num:
            text = f"第 {BY[stem].num} 章" if BY[stem].num.isdigit() else text
        tip = f' title="{html.escape(BY[stem].title)}"' if stem and not txt else ""
        return f'<a{tip} href="{stem + ".html" if stem else ""}{"#" + frag if frag else ""}">{text}</a>'

    def pre_inline(self, s):
        s = re.sub(r"\{\{v ([^}]+)\}\}", lambda m: value(self.p.stem, m.group(1).strip()), s)
        s = re.sub(r"\[(-?@[\w:-]+(?:; ?@[\w:-]+)*)\]", self.cite, s)
        return re.sub(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]", self.link, s)

    def directive(self, m):
        kind, rest = m.group(1), m.group(2).strip()
        name, _, cap = (x.strip() for x in rest.partition("|"))
        st = self.p.stem
        if kind == "code":
            return self.slot(code_html(visible_code(script_text(st, name))))
        if kind == "out":
            return self.slot(out_html(st, name))
        if kind == "run":
            body = code_html(visible_code(script_text(st, name)))
            if (OUT / st / f"{name}.txt").exists() and (OUT / st / f"{name}.txt").read_text().strip():
                body += out_html(st, name)
            return self.slot(f'<details class="fold codefold"><summary><span class="ftag">程式</span><span>{self.inline(cap or name)}</span>'
                             f'</summary><div class="fold-body">{body}</div></details>')
        if kind == "fig":
            self.figno += 1
            src = fig_src(st, name)
            alt = re.sub(r"[$\\*`{}]|<[^>]+>", "", cap)
            alt = re.sub(r"\[-?@[^\]]+\]", "", alt)
            return self.slot(f'<figure id="fig-{name}"><img src="{src}" alt="{html.escape(alt)}" loading="lazy">'
                             f'<figcaption><span class="tag solid">計算結果</span><b>圖 {self.p.num}.{self.figno}</b>　{self.inline(cap)}</figcaption></figure>')
        if kind == "steps":
            return self.slot(self.steps(name, cap))
        if kind == "pipeline":
            return self.slot(diagrams.pipeline_html(self, SITE, BY, cap or name))
        if kind in ("flow", "concept"):
            self.diano += 1
            what = "流程圖" if kind == "flow" else "示意圖"
            body = diagrams.flow_html(self, name) if kind == "flow" else concepts.html(self, name)
            return self.slot(f'<figure class="dia dia-{kind}" id="{kind}-{name}">{body}<figcaption><span class="tag">{what}</span>'
                             f'<b>{self.p.num}-{chr(64 + self.diano)}</b>　{self.inline(cap)}</figcaption></figure>')
        raise BuildError(f"{st}: 不認得 {kind}")

    def steps(self, name, cap):
        st = self.p.stem
        data = json.loads(out_file(st, name, ".steps.json").read_text(encoding="utf-8"))
        dest = SITE / "img" / st
        dest.mkdir(parents=True, exist_ok=True)
        for fr in data["frames"]:
            shutil.copyfile(OUT / st / fr["img"], dest / fr["img"])
            fr["text"] = self.inline(fr["text"])
            fr["img"] = f"img/{st}/{fr['img']}"
        uid = f"st-{name}"
        ps = pseudo_html(data["pseudo"], uid + "-ps") if data.get("pseudo") else ""
        first = data["frames"][0]
        js = json.dumps(data["frames"], ensure_ascii=False).replace("</", "<\\/")
        n = len(data["frames"])
        label = html.escape(re.sub(r"[$\\]", "", cap))
        alt = html.escape(re.sub(r"<[^>]+>", "", first["text"]))
        return f"""<div class="steps{'' if ps else ' nops'}" id="{uid}" role="group" aria-label="{label}">
<div class="st-title">{self.inline(cap)}</div>
<div class="st-main"><div class="st-stage"><img src="{first['img']}" alt="{alt}"></div>{ps}</div>
<div class="st-text" aria-live="polite">{first['text']}</div>
<div class="st-bar"><button type="button" class="st-prev">上一步</button><button type="button" class="st-play">播放</button><button type="button" class="st-next">下一步</button>
<input type="range" min="0" max="{n - 1}" value="0" aria-label="步驟"><span class="st-count">1 / {n}</span></div>
<script type="application/json">{js}</script></div>"""

    def run(self):
        text = self.p.text
        # 程式碼區塊先收起來，裡面的 $、{{ 不解讀
        text = re.sub(r"^```(\w*)\n(.*?)^```\s*$",
                      lambda m: self.slot(code_html(m.group(2), m.group(1))), text, flags=re.S | re.M)
        ids = [m.group(1) for m in re.finditer(r"^## .+? \{#([\w-]+)\}\s*$|^## .+$", text, re.M)]
        self.secno = {x: f"{self.p.num}.{i}" for i, x in enumerate(ids, 1) if x}
        self.subs = dict((b, a) for a, b in re.findall(r"^### (.+?) \{#([\w-]+)\}\s*$", text, re.M))
        n = 0
        for m in re.finditer(r"\$\$ *\((eq:[\w-]+)\)", text):
            n += 1
            if m.group(1) in self.env["eqs"]:
                raise BuildError(f"{self.p.stem}: 公式標籤重複 {m.group(1)}")
            self.env["eqs"][m.group(1)] = f"{self.p.num}.{n}"
        text = re.sub(r"^\{\{(code|out|run|fig|steps|pipeline|flow|concept) (.*?)\}\}\s*$", self.directive, text, flags=re.M)
        text = self.pre_inline(text)
        left = re.search(r"\{\{(?:code|out|run|fig|steps|pipeline|flow|concept|v)\b[^}]*", text)
        if left:
            raise BuildError(f"{self.p.stem}: 未處理的指令 {left.group(0)}")

        parts = re.split(r"^## (.+?)(?: \{#([\w-]+)\})?\s*$", text, flags=re.M)
        intro = self.md.render(parts[0], self.env)
        body, seen = [], set()
        for i in range(1, len(parts), 3):
            title, sid, src = parts[i], parts[i + 1] or f"s{i // 3 + 1}", parts[i + 2]
            if sid in seen:
                raise BuildError(f"{self.p.stem}: 節 id 重複 {sid}")
            seen.add(sid)
            k = i // 3 + 1
            num = f"{self.p.num}.{k}"
            t = self.md.renderInline(title, self.env)
            self.sections.append((sid, num, t))
            h = self.md.render(re.sub(r"^### (.+?) \{#([\w-]+)\}\s*$", r'<h3 id="\2">\1</h3>' + "\n", src, flags=re.M), self.env)
            body.append(f'<section id="{sid}"><h2><span class="sec-num">{num}</span>{t}</h2>\n{h}</section>')
        out = intro, "\n".join(body)
        return tuple(self.fill(self.polish(x)) for x in out)

    @staticmethod
    def polish(h):
        """公式與緊接的標點不分行；中文與全形括號之間不留空白。"""
        h = re.sub(r'(<span class="math">[^<]{1,90}</span>)([，。、；：）」])', r'<span class="nb">\1\2</span>', h)
        return re.sub(r"(?<=[\u4e00-\u9fff，。」]) (?=（)|(?<=）) (?=[\u4e00-\u9fff])", "", h)

    def fill(self, h):
        for _ in range(4):
            h = re.sub(r"(?:<div>)?SLOT(\d+)TOLS(?:</div>)?", lambda m: self.slots[int(m.group(1))], h)
        return h

    def references(self):
        if not self.cited:
            return ""
        keys = sorted(self.cited, key=lambda k: (BIB.author(k).lower(), self.year(k)))
        li = "".join(f'<li id="ref-{k}">{BIB.entry(k).replace(f"({BIB.year(k)})", f"({self.year(k)})", 1)}</li>' for k in keys)
        return f'<section id="refs"><h2>參考文獻</h2><ol class="refs">{li}</ol></section>'


# ── 版面 ────────────────────────────────────────────────────────────────
def head(title, desc, mathjax=True):
    mj = """<script>window.MathJax={tex:{inlineMath:[['\\\\(','\\\\)']],displayMath:[['\\\\[','\\\\]']],macros:{R:'\\\\mathbb{R}',C:'\\\\mathbb{C}',E:'\\\\mathbb{E}',T:'^{\\\\mathsf T}',tr:'\\\\operatorname{tr}',vec:'\\\\operatorname{vec}',Var:'\\\\operatorname{Var}',Cov:'\\\\operatorname{Cov}',argmin:'\\\\operatorname*{arg\\\\,min}',argmax:'\\\\operatorname*{arg\\\\,max}',SO:'\\\\mathrm{SO}',F:'\\\\mathcal{F}',diag:'\\\\operatorname{diag}',rank:'\\\\operatorname{rank}'}},options:{ignoreHtmlClass:'no-math',processHtmlClass:'math'},chtml:{displayAlign:'center'}};</script>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-mml-chtml.js"></script>""" if mathjax else ""
    return f"""<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title><meta name="description" content="{html.escape(desc)}">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Noto+Sans+TC:wght@400;500;700&family=Noto+Serif+TC:wght@700;900&display=swap" rel="stylesheet">
<link rel="stylesheet" href="assets/site.css">{mj}
</head>"""


def sidebar(cur, secs=()):
    out = ['<nav class="side" id="side" aria-label="全站目錄"><a class="brand" href="index.html">Cryo-EM<span>計算與統計自學</span></a>']
    for g in CFG["groups"]:
        items = [BY[i["stem"]] for i in g["pages"] if BY[i["stem"]].exists]
        if not items:
            continue
        op = " open" if cur in items or (cur is None and g["id"] == "spa") else ""
        out.append(f'<details{op}><summary>{g["name"]}</summary>')
        for q in items:
            a = ' aria-current="page"' if q is cur else ""
            out.append(f'<a href="{q.file}"{a}><span>{q.num}</span>{html.escape(q.meta.get("short", q.title))}</a>')
            if q is cur and secs:
                out.append('<div class="side-secs">' + "".join(f'<a href="#{s}">{t}</a>' for s, _, t in secs) + "</div>")
        out.append("</details>")
    return "".join(out) + "</nav>"


def pager(p):
    live = [q for q in PAGES if q.exists]
    i = live.index(p)
    a = live[i - 1] if i else None
    b = live[i + 1] if i + 1 < len(live) else None
    cell = lambda q, c, t: (f'<a class="{c}" href="{q.file}"><small>{t}</small>{html.escape(q.title)}</a>' if q else "<span></span>")
    return f'<nav class="pager" aria-label="上一章與下一章">{cell(a, "prev", "上一章")}{cell(b, "next", "下一章")}</nav>'


def layout(p, title, inner, desc, secs=()):
    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
{head(title, desc)}
<body class="z-{p.group['id'] if p else 'home'}"><a class="skip" href="#main">跳到內容</a>
<button class="menu" id="menu" type="button" aria-expanded="false" aria-controls="side">目錄</button>
{sidebar(p, secs)}
<main id="main">{inner}
<footer>國立中山大學應用數學系　鍾思齊　·　<a href="https://github.com/phonchi/cryoem-primer">原始碼</a></footer></main>
<script src="assets/site.js"></script></body></html>
"""


def notebook_link(p):
    f = OUT / p.stem / f"{p.stem}.ipynb"
    if not f.exists():
        return ""
    dest = SITE / "notebooks" / f.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(f, dest)
    return (f'<a class="btn" href="notebooks/{f.name}" download>下載本章 notebook</a>'
            f'<a class="btn" href="https://colab.research.google.com/github/phonchi/cryoem-primer/blob/main/site/notebooks/{f.name}">在 Colab 開啟</a>')


def build(p):
    r = Render(p)
    m = p.meta
    if p.legacy is not None:
        intro, body = r.run()
        body = intro + p.legacy + body
        r.sections = [(a, "", b) for a, b in re.findall(r'<section id="([^"]+)"[^>]*>\s*<h2>(.*?)</h2>', p.legacy, re.S)] + r.sections
        intro = ""
    else:
        intro, body = r.run()
    win = re.search(r'<div class="box win">\s*<div class="box-label">.*?</div>.*?</div>\s*', intro, re.S)   # 核心優勢放到章首
    if win:
        intro = intro.replace(win[0], "")
    refs = r.references()
    toc = "".join(f'<a href="#{s}"><span>{n}</span>{t}</a>' for s, n, t in r.sections)
    hero_f = f'<div class="hero-f">{r.fill(r.inline(m["formula"]))}</div>' if m.get("formula") else ""
    label = f'{p.group["name"]}　{p.num}'
    nb = notebook_link(p) + "".join(f'<a class="btn" href="{u}">{t}</a>' for t, u in (m.get("links") or {}).items())
    inner = f"""<header class="hero"><div class="kicker">{label}</div><h1>{h1(html.escape(p.title))}</h1>
<p class="sub">{r.fill(r.inline(m.get('subtitle', '')))}</p>{win[0] if win else ''}{hero_f}{diagrams.locator_html(p, BY)}{f'<div class="btns">{nb}</div>' if nb else ''}</header>
<article>{f'<div class="intro">{intro}</div>' if intro.strip() else ''}
<nav class="toc" aria-label="本章目錄"><b>本章內容</b><div>{toc}</div></nav>
{body}
{refs}{pager(p)}</article>"""
    desc = re.sub(r"[$\\{}*]", "", m.get("subtitle", p.title))
    page = layout(p, f"{p.title}｜Cryo-EM 計算與統計自學", inner, desc, r.sections)
    (SITE / p.file).write_text(page, encoding="utf-8")
    n = len(re.findall(r"[\u4e00-\u9fff]", re.sub(r"<script.*?</script>|<[^>]+>", "", body, flags=re.S)))
    print(f"  {p.file:34s} {n:6d} 字  {len(r.sections):2d} 節  圖 {r.figno}")
    return n


def home(r, meta, intro, body):
    """首頁：觀測模型、全流程圖、分階段的章節列表、研究專區。"""
    m = lambda s: r.fill(r.inline(s))
    out = []
    for g in CFG["groups"]:
        have = {i["stem"] for i in g["pages"] if BY[i["stem"]].exists}
        row = lambda q: (f'<a class="row" href="{q.file}"><span class="n">{q.num}</span><span><b>{html.escape(q.title)}</b>'
                         f'<small>{m(q.meta.get("card", q.meta.get("subtitle", "")))}</small></span></a>')
        parts = g.get("parts") or [{"name": "", "pages": [i["stem"] for i in g["pages"]]}]
        assert sum((q["pages"] for q in parts), []) == [i["stem"] for i in g["pages"]], g["id"]
        blocks = "".join('<div class="part">' + (f'<h3>{q["name"]}</h3>' if q["name"] else "") + '<div class="rows">'
                         + "".join(row(BY[s]) for s in q["pages"] if s in have) + "</div></div>" for q in parts)
        out.append(f'<section class="deck d-{g["id"]}" id="g-{g["id"]}"><h2>{g["name"]}</h2><p>{g["desc"]}</p>{blocks}</section>')
    term = "".join(f'<li class="r-{c}"><b>{m(s)}</b>{t}</li>' for s, t, c in meta["terms"])
    return f"""<header class="hero home"><div class="home-l"><div class="kicker">{meta['kicker']}</div><h1>{h1(html.escape(meta['title']))}</h1>
<p class="sub">{m(meta['subtitle'])}</p><div class="btns"><a class="btn main" href="spa_overview.html">從第 1 章開始</a><a class="btn" href="prereq_stats.html">先補統計</a><a class="btn" href="lab_map.html">看我們的研究</a></div></div>
<div class="home-r"><div class="hero-f">{m(meta['formula'])}</div><ul class="terms">{term}</ul></div></header>
<article class="wide">{diagrams.pipeline_html(r, SITE, BY, meta['pipeline'])}<div class="intro">{intro}</div>{body}{''.join(out[k] for k in (1, 2, 0, 3))}</article>"""


def build_index():
    idx = CONTENT / "index.md"
    raw = idx.read_text(encoding="utf-8")
    m = re.match(r"---\n(.*?)\n---\n", raw, re.S)
    meta = yaml.safe_load(m.group(1))
    p = Page.__new__(Page)
    p.stem, p.num, p.group, p.meta, p.text, p.legacy, p.path = "index", "0", {"name": ""}, meta, raw[m.end():], None, idx
    r = Render(p)
    intro, body = r.run()
    inner = home(r, meta, intro, body)
    (SITE / "index.html").write_text(layout(None, meta["title"], inner, meta["subtitle"]), encoding="utf-8")


def redirects():
    for old, new in (CFG.get("redirects") or {}).items():
        stem = new.split("#")[0]
        if stem not in BY and stem != "index":
            raise BuildError(f"轉址目標不存在 {new}")
        tgt = stem + ".html" + (("#" + new.split("#")[1]) if "#" in new else "")
        (SITE / f"{old}.html").write_text(
            f'<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><title>頁面已搬移</title>'
            f'<link rel="canonical" href="{BASE}/{tgt}"><meta http-equiv="refresh" content="0; url={tgt}"></head>'
            f'<body><p>這一頁已搬到 <a href="{tgt}">新位置</a>。</p></body></html>\n', encoding="utf-8")


def main(argv):
    SITE.mkdir(exist_ok=True)
    (SITE / "assets").mkdir(exist_ok=True)
    (SITE / ".nojekyll").touch()
    css = (TPL / "site.css").read_text() + "\n" + HtmlFormatter(style="friendly").get_style_defs(".code")
    (SITE / "assets/site.css").write_text(css, encoding="utf-8")
    shutil.copyfile(TPL / "site.js", SITE / "assets/site.js")
    if (CONTENT / "legacy/static").exists():
        shutil.copytree(CONTENT / "legacy/static", SITE / "legacy", dirs_exist_ok=True)
    targets = [BY[a] for a in argv] if argv else [p for p in PAGES if p.exists]
    total = sum(build(p) for p in targets)
    if (CONTENT / "index.md").exists():
        build_index()
    if not argv:
        redirects()
    print(f"共 {len(targets)} 頁，{total} 字；尚缺：{[p.stem for p in PAGES if not p.exists]}")


if __name__ == "__main__":
    main(sys.argv[1:])
