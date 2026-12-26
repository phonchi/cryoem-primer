#!/usr/bin/env python3
"""檢查 site/：連結、錨點、圖片、標題、殘留標記、用語。有 local/forbidden.txt 時一併搜尋禁用詞。"""
import re
import sys
from collections import defaultdict
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
LEGACY = {"01_image_basics", "02_filter_segment", "03_fourier", "04_wavelet"}
QUIZ = re.compile(r"quiz|練習題|習題|思考題|自我檢查|自我檢測|小測驗|試著回答|動手做做看|課後")
MAINLAND = re.compile(r"信息(?!準則)|數據集|視頻|軟件|硬件|網絡|默認|質量(?!分數|數|守恆)|優化器|程序員|函數庫調用|矢量|魯棒|協方差|標籤頁|內存|服務器|噪聲|噪音|圖像|概率|採樣率|採集|支持向量|範式|泛化|梯度下降法優化")
# 全站統一用語：左邊是淘汰的寫法，右邊是現行寫法
RETIRED = {
    r"(?<![操製寫工])作法|泛化|\$[kK]\$ 平均|(?<![（\w])q-Gaussian(?!）)": "做法／推廣／$k$-means／q-高斯",
    r"蘭德|貝氏公式|整箱|愈(?!合)|粒子拋光|老師|視角(?!編碼)": "Rand／貝氏定理／整個方框／越／polishing／教師模型／投影方向",
    r"取向": "角度／旋轉／投影方向", r"對位(?![置移])": "對齊", r"觀看方向": "投影方向", r"冷凍(電鏡|電顯|電子)|(?<!\d )電鏡": "低溫電子顯微鏡／低溫電顯",
    r"(?<!件)事後(?!都可以|面)|事前": "後驗／先驗", r"訊噪比|訊號雜訊比": "訊雜比", r"去噪(?!的潛力)": "去雜訊", r"過擬合|過度配[適合]|配適": "過度擬合／擬合",
    r"無偏|擾攘|型一誤差|零均值|歸一|求和(?! ?公式)|換元|坐標": "不偏／干擾參數／第一類錯誤／平均為 0／正規化／加總／變數變換／座標",
    r"隱藏變數|隱變數|潛(?![在力])": "潛在", r"[一二三四統計]階?矩(?![陣形])|矩方法": "動差", r"占比(?!例)": "比例", r"回歸": "迴歸",
    r"幀": "影格", r"交互相關": "互相關", r"共通線|公共線": "共同線", r"散光|鏡頭": "像散／透鏡", r"(動作|運動|電影)校正": "位移校正",
    r"投影匹配|模板匹配|樣板": "投影比對／模板比對", r"傾轉|頂視圖": "傾斜／俯視圖", r"盒子|箱子": "方框", r"半組|免參考": "第一組、第二組／無參考",
    r"傅立葉|摺積|捲積|(?<!內)插值|閾值|Fourier 變換|Hartley 變換": "Fourier 轉換／卷積／內插／門檻", r"核醣體|氣液界面|雙面角|誤差棒": "核糖體／氣水界面／二面角／誤差線",
    r"(?<!一)(?<!每)(?<!正)(?<!負)(?<!兩)(?<!整)(?<!這)(?<!同)(?<!異)(?<!\d )(?<=[\u4e00-\u9fff　 ])類平均": "類別平均", r"特徵體積|初始體積|參考體積|重建體積|解碼出體積": "密度圖",
}
RETIRED = {re.compile(k): v for k, v in RETIRED.items()}
PRIVATE = re.compile(r"/home/\w+|(?<![\w.])(?!\d+@)[\w.]+@(?!\w+\.(?:mrcs?|star)\b)[\w-]+\.[\w.]+")
err, warn = [], []
pages = {p.name: BeautifulSoup(p.read_text(encoding="utf-8"), "html.parser") for p in sorted(SITE.glob("*.html"))}
ids = {n: {t["id"] for t in s.select("[id]")} for n, s in pages.items()}
forb = ROOT / "local/forbidden.txt"
words = [w for w in forb.read_text().splitlines() if w.strip()] if forb.exists() else []

for n, s in pages.items():
    stem = n[:-5]
    dup = defaultdict(int)
    for t in s.select("[id]"):
        dup[t["id"]] += 1
    if stem not in LEGACY and (d := [k for k, v in dup.items() if v > 1]):
        err.append(f"{n}: id 重複 {d[:4]}")
    for a in s.select("a[href]"):
        h = a["href"]
        if h.startswith(("http", "mailto")):
            continue
        f, _, frag = h.partition("#")
        f = f or n
        if f.endswith(".html") and f not in pages:
            err.append(f"{n}: 連結不存在 {h}")
        elif f.endswith(".html") and frag and frag not in ids[f]:
            err.append(f"{n}: 錨點不存在 {h}")
        elif not f.endswith(".html") and not (SITE / f).exists():
            err.append(f"{n}: 檔案不存在 {h}")
    for i in s.select("img"):
        if not i["src"].startswith(("data:", "http")) and not (SITE / i["src"]).exists():
            err.append(f"{n}: 缺圖 {i['src']}")
        if not (i.get("alt") or "").strip():
            (warn if stem in LEGACY else err).append(f"{n}: 圖沒有 alt {i['src'][:60]}")
    if "http-equiv" in str(s.head) and "refresh" in str(s.head):
        continue
    if len(s.select("h1")) != 1:
        err.append(f"{n}: h1 數量 {len(s.select('h1'))}")
    body = s.select_one("main")
    text = body.get_text(" ") if body else ""
    for pat, what in ((re.compile(r"SLOT\d+TOLS|\{\{|\}\}(?=\s*[^\\$}])|:::|\*\*"), "殘留標記"),):
        if stem not in LEGACY:
            plain = " ".join(t for t in body.find_all(string=True) if t.parent.name not in ("script",) and not t.find_parent(class_=["math", "math-block", "code", "out", "pseudo"]))
            for m in pat.finditer(plain):
                err.append(f"{n}: {what} …{plain[max(0, m.start() - 20):m.end() + 20]!r}")
    if stem not in LEGACY:
        for m in QUIZ.finditer(text):
            err.append(f"{n}: 疑似習題 …{text[max(0, m.start() - 15):m.end() + 15]!r}")
        for m in MAINLAND.finditer(text):
            warn.append(f"{n}: 用語 …{text[max(0, m.start() - 10):m.end() + 8]!r}")
    for m in PRIVATE.finditer(text):
        err.append(f"{n}: 路徑或信箱 {m.group(0)}")
for f in [p for d in ("site", "content", "src", "out", "tools") for p in (ROOT / d).rglob("*") if p.suffix in {".html", ".md", ".py", ".ipynb", ".txt", ".json", ".bib", ".yml", ".css", ".js"}]:
    if f.stem in LEGACY or "legacy" in f.parts:
        continue
    t = f.read_text(encoding="utf-8", errors="ignore")
    if f.name not in {"check.py", "references.bib", "theses.bib"}:
        for pat, new in RETIRED.items():
            if m := pat.search(t):
                err.append(f"{f.relative_to(ROOT)}: 淘汰用語（改用 {new}）…{t[max(0, m.start() - 12):m.end() + 12]!r}")
    for w in words:
        if m := re.search(w, t, re.I):
            err.append(f"{f.relative_to(ROOT)}: 禁用詞 …{t[max(0, m.start() - 30):m.end() + 30]!r}")
    if f.suffix in {".md", ".html"} and (m := re.search(r"@@\w+@@", t)):
        err.append(f"{f.relative_to(ROOT)}: 未填的段落 {m.group(0)}")
    if f.name.endswith(".values.json") and re.search(r"\b(NaN|Infinity)\b", t):
        err.append(f"{f.relative_to(ROOT)}: 數值是 NaN 或無限大")
    if f.suffix in {".md", ".py", ".ipynb"} and f.parent.name != "tools" and re.search(r"/home/phonchi|/tmp/claude", t):
        err.append(f"{f.relative_to(ROOT)}: 本機路徑")
for w in warn[:40]:
    print("提醒", w)
for e in err:
    print("錯誤", e)
print(f"{len(pages)} 頁，錯誤 {len(err)}，提醒 {len(warn)}")
sys.exit(bool(err))
