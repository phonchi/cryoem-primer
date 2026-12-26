"""概念圖：每張圖是幾個小面板（SVG 只畫幾何，說明文字是 HTML）。

面板寬 300 個單位，桌機排成一列、手機一到兩欄，字級不會縮到看不清。
三維幾何都由同一個相機與旋轉矩陣計算；顏色依觀測模型的角色。
"""
import re
from math import atan2, cos, degrees, exp, log, pi, sin, sqrt

import numpy as np

V, POSE, H, Z, NOISE, INK, BAD, LINE = ("var(--c-V)", "var(--c-pose)", "var(--c-H)", "var(--c-z)", "var(--c-noise)",
                                        "var(--ink)", "var(--red)", "#c3cede")
REG = {}


def fig(cols=None):
    def deco(f):
        REG[f.__name__] = (f, cols)
        return f
    return deco


def mathy(r, s):
    """清單是手寫的 HTML，只轉其中的公式。"""
    return s if s.startswith("<svg") else re.sub(r"\$[^$]+\$", lambda q: r.fill(r.inline(q[0])), s)


def html(r, name):
    f, cols = REG[name]
    ps = f()
    if isinstance(ps, str):
        return ps
    cap = lambda t: f'<div class="cp-t">{r.fill(r.inline(t))}</div>' if t else ""
    body = "".join(f'<div class="cp">{mathy(r, s)}{cap(t)}</div>' for s, t in ps)
    return f'<div class="cps" style="--n:{cols or len(ps)}">{body}</div>'


# ── 畫圖工具 ────────────────────────────────────────────────────────────
def svg(*parts, h=200, w=300):
    return f'<svg viewBox="0 0 {w} {h}" aria-hidden="true">{"".join(parts)}</svg>'


def ln(x1, y1, x2, y2, c=INK, w=2, dash="", head=False):
    s = f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}"{f" stroke-dasharray={chr(34)}{dash}{chr(34)}" if dash else ""}/>'
    if head:
        a = atan2(y2 - y1, x2 - x1)
        p = [(x2, y2)] + [(x2 - 10 * cos(a + t), y2 - 10 * sin(a + t)) for t in (.42, -.42)]
        s = ln(x1, y1, x2 - 7 * cos(a), y2 - 7 * sin(a), c, w, dash) + poly(p, c, "none")
    return s


def poly(pts, fill="none", stroke=INK, w=2, op=1, close=True, dash=""):
    d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    return (f'<{"polygon" if close else "polyline"} points="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{w}" fill-opacity="{op}"'
            f'{f" stroke-dasharray={chr(34)}{dash}{chr(34)}" if dash else ""} stroke-linejoin="round"/>')


def circ(x, y, r, fill="none", stroke="none", w=2, op=1, dash=""):
    return (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{w}" fill-opacity="{op}"'
            f'{f" stroke-dasharray={chr(34)}{dash}{chr(34)}" if dash else ""}/>')


def rect(x, y, w, h, fill="none", stroke=INK, sw=2, op=1, rx=0, dash=""):
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" fill-opacity="{op}" stroke="{stroke}" '
            f'stroke-width="{sw}"{f" stroke-dasharray={chr(34)}{dash}{chr(34)}" if dash else ""}/>')


def tx(x, y, s, c=INK, a="middle", m=False, size=16, b=False):
    return (f'<text x="{x:.1f}" y="{y:.1f}" fill="{c}" text-anchor="{a}" font-size="{size}"{" class=m" if m else ""}'
            f'{" font-weight=700" if b else ""}>{s}</text>')


def sub(a, b):
    return f'{a}<tspan font-size="70%" dy="4">{b}</tspan>'


def arc(cx, cy, r, a0, a1, c=INK, w=2, head=True):
    """角度以度計，y 往下，a 增加為順時針。"""
    p = [(cx + r * cos(t), cy + r * sin(t)) for t in np.radians(np.linspace(a0, a1, 40))]
    s = poly(p[:-2] if head else p, "none", c, w, close=False)
    if head:
        (x1, y1), (x2, y2) = p[-5], p[-1]
        t = atan2(y2 - y1, x2 - x1)
        s += poly([(x2, y2)] + [(x2 - 10 * cos(t + q), y2 - 10 * sin(t + q)) for q in (.45, -.45)], c, "none")
    return s


# 六顆球的不對稱模擬分子
SWIPE = '<p class="swipe">左右滑動看完整張圖</p>'
BALLS = np.array([[-.55, -.1, .1, .30], [-.2, .28, -.1, .27], [.18, .22, .15, .27], [.5, -.02, 0, .24], [.62, -.42, -.15, .19], [-.42, -.5, .1, .19]])


def blob(cx, cy, s, c=V, rot=0.0, op=.85, balls=BALLS):
    a, b = cos(rot), sin(rot)
    return f'<g opacity="{op}">' + "".join(circ(cx + s * (a * x - b * y), cy + s * (b * x + a * y), s * q, c) for x, y, _, q in balls) + "</g>"


def noise(x, y, w, h, n=170, seed=0, c=NOISE):
    g = np.random.default_rng(seed)
    p = g.random((n, 2)) * [w - 4, h - 4] + [x + 2, y + 2]
    return f'<g fill="{c}" opacity=".75">' + "".join(f'<circle cx="{u:.0f}" cy="{v:.0f}" r="1.5"/>' for u, v in p) + "</g>"


# 相機：從右前上方看，z 往上
CA, CE = np.radians(-32), np.radians(22)


def cam(p, cx=150, cy=100, s=80):
    p = np.asarray(p, float)
    x = p[..., 0] * cos(CA) - p[..., 1] * sin(CA)
    y = p[..., 0] * sin(CA) + p[..., 1] * cos(CA)
    return np.stack([cx + s * x, cy - s * (p[..., 2] * cos(CE) + y * sin(CE))], -1)


def frame(tilt, az):
    """R 的三列：影像 x 軸、y 軸、投影方向在結構座標裡的方向。"""
    t, a = np.radians([tilt, az])
    return np.array([[cos(t) * cos(a), cos(t) * sin(a), -sin(t)], [-sin(a), cos(a), 0], [sin(t) * cos(a), sin(t) * sin(a), cos(t)]])


def disc(R, rad=1.0, **k):
    t = np.linspace(0, 2 * pi, 72, endpoint=False)
    return cam(rad * (np.cos(t)[:, None] * R[0] + np.sin(t)[:, None] * R[1]), **k)


def ball(cx=150, cy=100, s=80):
    e = np.eye(3)
    return circ(cx, cy, s, "#f5f8fc", LINE, 1.5) + poly(disc(e, cx=cx, cy=cy, s=s), "none", LINE, 1.2, dash="4 4")


# ── 各圖 ────────────────────────────────────────────────────────────────
@fig()
def adjoint():
    """投影、反投影與多方向相加。"""
    def rays(x0, x1, back=False):
        return "".join(ln(x, 128 if back else 20, x, 24 if back else 126, POSE, 1.5, "" if not back else "5 4", True) for x in np.linspace(x0, x1, 5))
    a = svg(blob(150, 72, 62), rays(85, 215), ln(70, 142, 230, 142, INK, 3), poly([(70 + 4 * i, 188 - q) for i, q in enumerate(_shadow())] + [(230, 188), (70, 188)], V, V, 1.5, .25))
    b = svg(rect(70, 18, 160, 112, "#eef4fd", LINE, 1.5), "".join(rect(70 + 4 * i, 18, 4, 112, V, "none", 0, q / 60) for i, q in enumerate(_shadow())), rays(85, 215, True), ln(70, 142, 230, 142, INK, 3))
    cs = "".join(f'<g transform="rotate({t} 150 98)">' + "".join(rect(94 + 2.8 * i, 14, 2.8, 168, V, "none", 0, q / 330) for i, q in enumerate(_shadow())) + "</g>" for t in range(0, 180, 30))
    c = svg(circ(150, 98, 86, "#f5f8fc", LINE, 1.5), cs, blob(150, 98, 40, V, 0, .0))
    return [(a, "**投影 $A$。** 沿著投影方向把密度加起來，深度的資訊消失。"),
            (b, "**反投影 $A^*$。** 把影像的值沿同一個方向塗回去。反投影是伴隨，不是反運算。"),
            (c, "**很多方向相加。** 中心附近被每個方向塗到，低頻重複計算。所以還要除以取樣密度。")]


def _shadow():
    g = np.linspace(-1.29, 1.29, 40)
    s = sum(2 * np.sqrt(np.clip(q * q - (g - x) ** 2, 0, None)) for x, _, _, q in BALLS)
    return 38 * s / s.max()


@fig()
def nuisance():
    x = np.linspace(0, 1, 90)
    bowl = [(30 + 240 * t, 165 - 118 * (1 - 4 * (t - .5) ** 2)) for t in x]
    bowl = [(a, 212 - b) for a, b in bowl]
    wavy = 60 * (2 * x - 1.1) ** 2 + 26 * np.cos(27 * x + 1.2) + 16 * np.sin(15 * x) + 52
    w = [(30 + 240 * t, 190 - q) for t, q in zip(x, wavy)]
    w = [(a, 210 - (b - 20) * 1.0 if False else b) for a, b in w]
    k = int(np.argmin(wavy)); loc = [i for i in range(1, 89) if wavy[i] < wavy[i - 1] and wavy[i] < wavy[i + 1] and i != k]
    ax = ln(26, 194, 278, 194, INK, 1.5) + ln(26, 194, 26, 14, INK, 1.5)
    a = svg(ax, poly(bowl, "none", V, 3, close=False), circ(150, max(b for _, b in bowl), 6, V), tx(150, 30, "只有一個谷底", V))
    b = svg(ax, poly(w, "none", V, 3, close=False), "".join(circ(*w[i], 5, "#fff", BAD) for i in loc), circ(*w[k], 6, V), tx(150, 26, "很多個谷底", BAD))
    return [(a, "**姿態已知。** $\\|y-AV\\|^2$ 是 $V$ 的二次函數。解線性方程，從哪裡出發都到同一個答案。"),
            (b, "**姿態未知。** 每張影像都要對所有姿態加總，目標不再是凸的。起點決定停在哪裡，所以需要初始模型。")]


@fig(3)
def slice():
    return """<div class="ifig" data-fig="slice"><div class="cps" style="--n:3">
<div class="cp"><svg viewBox="0 0 300 220" data-p="real" role="img" aria-label="結構與投影方向"></svg><div class="cp-t"><b>實空間。</b>紫色箭頭是投影方向。</div></div>
<div class="cp"><canvas width="120" height="120" data-p="proj" role="img" aria-label="沿投影方向的投影"></canvas><div class="cp-t"><b>投影。</b>沿著箭頭把密度加起來。</div></div>
<div class="cp"><svg viewBox="0 0 300 220" data-p="four" role="img" aria-label="Fourier 空間的切面"></svg><div class="cp-t"><b>Fourier 空間。</b>這張投影的頻譜，就是垂直箭頭的那一片。</div></div></div>
<div class="if-bar"><label>傾角 <input type="range" min="0" max="180" value="55" data-k="tilt"><output></output></label><label>方位角 <input type="range" min="0" max="360" value="60" data-k="az"><output></output></label>
<span><button type="button" data-b="keep">留下這一片</button><button type="button" data-b="clear">清除</button></span></div><p class="if-read" aria-live="polite"></p></div>"""


@fig(1)
def crowther():
    return """<div class="ifig two" data-fig="crowther"><svg viewBox="0 0 300 300" data-p="disc" role="img" aria-label="頻率平面上的取樣線"></svg>
<div><div class="if-bar col"><label>角度數 N <input type="range" min="6" max="120" value="36" data-k="N"><output></output></label><label>物體直徑 D（像素） <input type="range" min="10" max="60" value="30" data-k="D"><output></output></label>
<label class="chk"><input type="checkbox" data-k="lim"> 只能傾斜 ±50°</label></div><p class="if-read" aria-live="polite"></p>
<p>每張投影在頻率平面上是一條通過中心的線。半徑 k 處相鄰兩條線相距 πk/N。間距小於 1/D，中間的係數才補得起來，所以藍色圓的半徑是 N/(πD)。</p></div></div>"""


@fig(1)
def hardsoft():
    return """<div class="ifig two" data-fig="hardsoft"><div><svg viewBox="0 0 420 330" data-p="plot" role="img" aria-label="觀測、後驗權重與對齊結果"></svg></div>
<div><div class="if-bar col"><label>雜訊 σ <input type="range" min="0.2" max="4" step="0.1" value="1.2" data-k="s"><output></output></label><span><button type="button" data-b="new">換一組雜訊</button></span></div>
<p class="if-read" aria-live="polite"></p><p>上：一筆觀測。中：64 個可能位移的後驗權重，紅色是硬指派選中的那一個，三角形是真正的位移。下：灰線是真訊號，紅線是硬指派轉正後的觀測，藍線是用全部權重加權的平均。</p></div></div>"""


@fig(2)
def plate():
    n = lambda x, y, t, c, dash="", fill="#fff": circ(x, y, 25, fill, c, 2.5, 1, dash) + tx(x, y + 5, t, c, m=True, size=19)
    s = svg(rect(96, 18, 278, 228, "#f6f8fb", "#8fa0b8", 1.5, 1, 14), tx(364, 236, "i = 1, …, n", NOISE, "end", True),
            ln(68, 174, 205, 174, INK, 2, "", True), ln(402, 174, 265, 174, INK, 2, "", True), ln(163, 80, 217, 151, INK, 2, "", True), ln(235, 87, 235, 144, INK, 2, "", True), ln(306, 82, 253, 151, INK, 2, "", True),
            rect(18, 153, 50, 42, "#fff", V, 2.5, 1, 6), tx(43, 180, "V", V, m=True, size=20), rect(402, 153, 50, 42, "#fff", NOISE, 2.5, 1, 6), tx(427, 180, "σ²", NOISE, m=True, size=19),
            n(148, 60, sub("φ", "i"), POSE, "5 4"), n(235, 60, sub("z", "i"), Z, "5 4"), rect(298, 39, 48, 42, "#fff", H, 2, 1, 6), tx(322, 65, sub("H", "i"), H, m=True, size=19),
            circ(235, 174, 28, "#dfe5ee", INK, 2.5), tx(235, 179, sub("y", "i"), INK, m=True, size=20), h=262, w=470)
    return [(s, "箭頭指向被決定的量。灰底圓是看得到的資料，虛線圓是潛在變數，方塊是參數或已經估好的量。"),
            ('<ul class="cp-list"><li class="r-V"><b>共同參數 $V,\\sigma^2$</b>所有影像共用一份。影像越多，估得越準。</li><li class="r-pose"><b>潛在變數 $\\phi_i,z_i$</b>每張影像各有一份。多一張影像就多一組未知數，所以要加總掉，不要逐一固定成單一估計值。</li>'
             '<li class="r-H"><b>$H_i$</b>也是每張一份，但可以由功率譜先估好，這裡當成已知。</li></ul>', "")]


@fig()
def commonline():
    Ri, Rj = frame(38, 20), frame(72, 118)
    q = np.cross(Ri[2], Rj[2]); q /= np.linalg.norm(q)
    a, b = cam(-q), cam(q)
    A = svg(ball(), poly(disc(Ri), V, V, 2, .22), poly(disc(Rj), Z, Z, 2, .22), ln(*a, *b, BAD, 4), tx(b[0] + (14 if b[0] > 150 else -14), b[1] - 4, sub("q", "ij"), BAD, "start" if b[0] > 150 else "end", True, 18))

    def flat(R, c, lab, al):
        u, v = R[0] @ q, R[1] @ q
        return svg(circ(150, 100, 80, c, c, 2, .13), ln(150 - 80 * u, 100 - 80 * v, 150 + 80 * u, 100 + 80 * v, BAD, 4), ln(150, 100, 236, 100, NOISE, 1.2, "4 4"),
                   arc(150, 100, 34, 0, degrees(atan2(v, u)) % 180, INK, 1.8), tx(196, 122 if degrees(atan2(v, u)) % 180 < 90 else 128, al, INK, "start", True, 17), tx(40, 32, lab, c, "start"))
    return [(A, "**三維 Fourier 空間。** 兩張影像各是一片過原點的切面，相交在一條線上，方向是 $q_{ij}\\propto\\nu_i\\times\\nu_j$。"),
            (flat(Ri, V, "影像 i", sub("α", "ij")), "**在影像 $i$ 裡**，這條線的角度是 $\\alpha_{ij}$。"),
            (flat(Rj, Z, "影像 j", sub("α", "ji")), "**在影像 $j$ 裡**，角度通常不同，線上的數值卻完全相同。兩張影像只差雜訊。")]


@fig(1)
def fscruler():
    x = lambda r: 170 + 520 * r
    out, rows = [], [("半圖 FSC", [0, .143, .333, .5, .7, .9, 1], lambda r: r, INK), ("全圖 FSC", [0, .25, .5, .667, .8, .9, 1], lambda f: f / (2 - f), V),
                     ("對真值的相關", [0, .3, .5, .7, .816, .9, 1], lambda c: c * c / (2 - c * c), Z), ("半圖 SSNR", [0, "1/6", "1/2", 1, 2, 4, 9], lambda s: s / (1 + s), H)]
    for r, t in ((1 / 7, "0.143"), (.5, "0.5")):
        out.append(ln(x(r), 26, x(r), 230, BAD, 1.8, "5 4") + tx(x(r), 18, "門檻 " + t, BAD, size=15))
    for i, (name, ticks, inv, c) in enumerate(rows):
        y = 48 + 58 * i
        out += [tx(150, y + 5, name, c, "end", b=True), ln(x(0), y, x(1), y, c, 2.5)]
        for t in ticks:
            v = {"1/6": 1 / 6, "1/2": .5}.get(t, t)
            out += [ln(x(inv(v)), y - 6, x(inv(v)), y + 6, c, 2), tx(x(inv(v)), y + 24, str(t), INK, size=14)]
    return f'<div class="scrollx" tabindex="0">{SWIPE}{svg(*out, h=256, w=720)}</div>'


@fig()
def variance():
    f = lambda a, b, c: svg(a, b, tx(150, 105, c, INK, size=26))
    A = svg(blob(88, 95, 58, Z), blob(212, 95, 58, Z, 0, .85, BALLS * [1, 1, 1, 1] + [[0, 0, 0, 0]] * 3 + [[.0, .35, 0, 0], [-.05, .62, 0, 0], [0, 0, 0, 0]] if False else np.where(np.arange(6)[:, None] == 4, [[.35, .52, 0, .19]], np.where(np.arange(6)[:, None] == 3, [[.42, .28, 0, .24]], BALLS))), arc(212, 95, 58, -28, 42, INK, 2))
    B = svg(blob(75, 95, 46, V), blob(152, 95, 46, V, 1.5), blob(230, 95, 46, V, 0, .85, BALLS * [.45, 1, 1, 1]), "".join(ln(x, 22, x, 40, POSE, 2, "", True) for x in (75, 152, 230)))
    C = svg(rect(80, 25, 140, 140, "#fff", INK), noise(80, 25, 140, 140, 420, 3))
    return [(A, "**構形** $\\E_A[A\\Sigma_VA\\T]$。同一個方向看，分子的形狀不同。這是想找的變異。"),
            (B, "**投影方向與 CTF** $\\Cov_A(A\\mu)$。結構完全相同，從不同方向看，影像也不同。通常最大。"),
            (C, "**雜訊** $\\sigma^2I$。每個像素都有，和結構無關。")]


@fig(4)
def hetmodels():
    g = np.random.default_rng(5)
    ax = ln(30, 172, 276, 172, LINE, 1.5) + ln(30, 172, 30, 16, LINE, 1.5)
    dots = lambda p, r=3.6: "".join(circ(x, y, r, Z, op=.65) for x, y in p)
    c = np.array([[90, 62], [208, 60], [150, 135]])
    A = svg(ax, dots(np.repeat(c, 26, 0) + 11 * g.normal(size=(78, 2))), "".join(circ(*q, 7, "#fff", INK) + tx(q[0] + 18, q[1] - 18, k + 1, INK) for k, q in enumerate(c)))
    t = np.sort(g.random(75)); L = np.stack([55 + 195 * t, 150 - 110 * t], 1)
    B = svg(ax, ln(42, 157, 262, 33, INK, 2), dots(L + 5 * g.normal(size=L.shape)))
    cur = lambda t: np.stack([150 + 100 * np.cos(pi * (1.0 - 1.0 * t)), 164 - 122 * np.sin(pi * (1.0 - 1.0 * t)) * (.9 + .1 * t)], 1)
    C = svg(ax, poly(cur(np.linspace(0, 1, 50)), "none", INK, 2, close=False), dots(cur(t) + 5 * g.normal(size=(75, 2))))
    D = svg(ln(24, 100, 104, 100, Z, 3), dots([(34 + 62 * q, 100) for q in np.linspace(0, 1, 6)], 5), tx(64, 76, "z", Z, m=True, size=20), poly([(124, 80), (176, 52), (176, 148), (124, 120)], "#fff", INK), tx(150, 105, "D", INK, m=True, size=20), ln(180, 100, 204, 100, INK, 2, "", True), blob(248, 100, 44, V), tx(248, 164, sub("V", "z"), V, m=True, size=19))
    return [(A, "**分類。** $z\\in\\{1,\\dots,K\\}$，是編號，每一類各有自己的 $V_k$。"), (B, "**線性。** $V=\\mu+Wz$，$z$ 是主成分的係數。"),
            (C, "**流形。** 點落在一條彎曲的線上，$z$ 是沿著線的座標，刻度可以任意選。"), (D, "**生成模型。** 解碼器 $D$ 學會從 $z$ 產生 $V_z$，曲線的形狀由網路決定。")]


@fig(2)
def optics():
    wave = lambda y, amp: poly([(60 + 2 * i, y + amp * exp(-((i - 45) / 16) ** 2) * sin(i / 3.2)) for i in range(91)], "none", INK, 1.8, close=False)
    col = [tx(262, 24, "平面波", INK, "start"), wave(18, 0), wave(34, 0), rect(80, 48, 140, 13, "#dcebfd", V, 1.5), tx(262, 60, "樣品：只改相位", V, "start"), wave(80, 5), wave(96, 5),
           f'<ellipse cx="150" cy="122" rx="92" ry="11" fill="#eef2f8" stroke="{INK}" stroke-width="1.8"/>', tx(262, 128, "物鏡", INK, "start"), ln(62, 134, 146, 172, NOISE, 1.2), ln(238, 134, 154, 172, NOISE, 1.2),
           ln(100, 174, 200, 174, H, 4), tx(262, 180, "後焦面：乘上相位", H, "start"), ln(146, 178, 66, 222, NOISE, 1.2), ln(154, 178, 234, 222, NOISE, 1.2), rect(60, 226, 180, 11, INK, "none"), tx(262, 237, "偵測器：只記強度", INK, "start")]
    A = svg(*col, h=250, w=430)

    def phasor(t):
        o, u = (70, 150), 118
        e = (o[0] + u, o[1]); w = 62; d = (e[0] + w * cos(-pi / 2 + t) , e[1] + w * sin(-pi / 2 + t))
        d = (e[0] - w * sin(t), e[1] - w * cos(t))
        R = sqrt((d[0] - o[0]) ** 2 + (d[1] - o[1]) ** 2)
        return [arc(*o, u, -58, 14, LINE, 1.5, False), ln(*o, *e, INK, 2.5, "", True), ln(*e, *d, H if t else V, 3, "", True), ln(*o, *d, BAD, 2, "5 4", True), tx(128, 172, "沒散射的波", INK, size=15)], R
    a, _ = phasor(0); b, _ = phasor(.95)
    B = svg(f'<g>{"".join(a)}</g>', tx(140, 26, "正焦：長度幾乎不變", INK), f'<g transform="translate(0 185)">{"".join(b)}{tx(140, 40, "欠焦：長度改變，看得到了", H)}</g>', h=372, w=260)
    return [(A, "蛋白質幾乎不吸收電子，只讓波的相位偏一點。偵測器量不到相位，要靠離焦把它換成明暗。"), (B, "散射波很小，剛出樣品時和沒散射的波垂直，加起來長度幾乎一樣。離焦再轉它一個角度，強度就跟著訊號變。")]


@fig(2)
def polar():
    f = lambda a, r: (150 + r * cos(a), 100 + r * sin(a))
    grid = "".join(circ(150, 100, r, "none", LINE, 1.2) for r in (26, 52, 78)) + "".join(ln(150, 100, *f(a, 82), LINE, 1) for a in np.linspace(0, 2 * pi, 17)[:-1])
    pts = [(-.5, 48, 15), (-.1, 60, 13), (.35, 52, 11), (.0, 30, 12)]
    th = 1.15
    S = lambda d, c, o: f'<g opacity="{o}">' + "".join(circ(*f(a + d, r), q, c) for a, r, q in pts) + "</g>"
    A = svg(grid, S(0, V, .3), S(th, V, .9), arc(150, 100, 90, -8, 58, POSE, 2.5), tx(262, 136, "θ", POSE, m=True, size=21))
    X = lambda a: 28 + 250 * ((a + 1.2) % (2 * pi)) / (2 * pi)
    P = lambda d, c, o: f'<g opacity="{o}">' + "".join(f'<ellipse cx="{X(a + d):.0f}" cy="{30 + 1.6 * r:.0f}" rx="{q * 40 / r:.0f}" ry="{q * 1.5:.0f}" fill="{c}"/>' for a, r, q in pts) + "</g>"
    B = svg(rect(28, 24, 250, 142, "#fbfcfe", INK, 1.8), "".join(ln(28, y, 278, y, LINE, 1) for y in (60, 95, 130)), "".join(ln(x, 24, x, 166, LINE, 1) for x in np.linspace(28, 278, 17)[1:-1]), P(0, V, .3), P(th, V, .9),
            ln(X(-.1), 156, X(th - .1), 156, POSE, 2.5, "", True), tx((X(-.1) + X(th - .1)) / 2, 148, "θ", POSE, m=True, size=21), tx(153, 188, "角度（頭尾相接）", NOISE, size=15), f'<text transform="translate(16 95) rotate(-90)" text-anchor="middle" fill="{NOISE}" font-size="15">半徑</text>')
    return [(A, "**直角座標。** 影像繞中心轉 $\\theta$，每個像素都換了位置。"), (B, "**極座標。** 同一個旋轉只是整張圖沿角度方向平移 $\\theta$。平移的比對可以用一次 FFT 做完。")]


@fig(2)
def pca():
    g = np.random.default_rng(8); t = -.5
    p = g.normal(size=(70, 2)) * [72, 20]
    R = np.array([[cos(t), -sin(t)], [sin(t), cos(t)]]); P = p @ R.T + [190, 125]
    u = R[:, 0]; q0 = np.array([88, 52]) @ R.T; q = q0 + [190, 125]; f = np.array([190, 125]) + u * 88
    s = svg("".join(circ(*c, 3.5, NOISE, op=.5) for c in P), ln(*(np.array([190, 125]) - 165 * u), *(np.array([190, 125]) + 165 * u), INK, 2), tx(*(np.array([190, 125]) + 172 * u + [4, 4]), "u", INK, "start", True, 20),
            ln(190, 125, *q, POSE, 3), ln(190, 125, *f, V, 5), ln(*f, *q, H, 4), circ(*q, 6, INK), circ(190, 125, 5, INK), poly([f - 11 * u, f - 11 * u + 11 * R[:, 1], f + 11 * R[:, 1]], "none", INK, 1.3, close=False), h=250, w=380)
    return [(s, "殘差垂直於 $u$ 本身，不是垂直於座標軸。"),
            ('<ul class="cp-list"><li class="r-pose"><b>斜邊</b>$\\|y_i-\\bar y\\|$，和 $u$ 無關，固定不變。</li><li class="r-V"><b>沿著 $u$ 的邊</b>投影的長度。平方加總就是投影後的變異。</li><li class="r-H"><b>垂直的邊</b>留不下來的部分。平方加總就是重建誤差。</li>'
             '<li class="r-data"><b>畢氏定理</b>斜邊固定，所以讓變異最大，就等於讓誤差最小。</li></ul>', "")]


@fig(1)
def kron():
    B = lambda x, y, w, h, c, t="", o=.16: rect(x, y, w, h, c, c, 2, o) + (tx(x + w / 2, y + h / 2 + 6, t, c, m=True, size=19) if t else "")
    dim = lambda x, y, t: tx(x, y, t, NOISE, m=True, size=15)
    a = [tx(16, 34, "向量化 PCA", INK, "start", b=True), B(20, 60, 70, 70, INK, "X"), dim(55, 148, "p × q"), ln(100, 95, 140, 95, INK, 2, "", True), B(158, 48, 12, 170, INK), dim(164, 236, "pq"), tx(200, 138, "≈", INK, size=24),
         B(228, 48, 44, 170, V, "Γ"), dim(250, 236, "pq × r"), B(288, 112, 12, 44, Z), dim(296, 176, "ν")]
    b = [tx(370, 34, "MPCA", INK, "start", b=True), B(374, 60, 70, 70, INK, "X"), dim(409, 148, "p × q"), tx(470, 104, "≈", INK, size=24), B(498, 60, 26, 70, V, "A"), dim(511, 148, "p × p₀"), B(538, 60, 26, 26, Z, "U"), B(578, 60, 70, 26, V, "Bᵀ"), dim(613, 106, "q₀ × q"),
         tx(374, 200, "只存兩組短的基底，", INK, "start"), tx(374, 224, "所有主成分影像共用", INK, "start")]
    return f'<div class="scrollx" tabindex="0">{svg(*a, ln(340, 20, 340, 236, LINE, 1.5), *b, h=250, w=670)}</div>'


@fig(3)
def movie():
    pts = [(0, 0), (9, 5), (15, 14), (18, 25), (20, 34)]
    base = [(46, 40), (92, 62), (60, 96)]
    A = svg("".join(f'<g>{rect(28 + 26 * i, 8 + 9 * i, 128, 118, "#fff", INK, 1.6)}{"".join(circ(28 + 26 * i + x + dx * .8, 4 + 9 * i + y + dy * .5, 10, V, op=.55) for x, y in base)}</g>' for i, (dx, dy) in enumerate(pts)),
            poly([(28 + 26 * i + 60 + dx * .8, 4 + 9 * i + 96 + dy * .5) for i, (dx, dy) in enumerate(pts)], "none", BAD, 2.5, close=False), ln(40, 184, 150, 184, NOISE, 1.8, "", True), tx(160, 189, "時間", NOISE, "start"))
    ne = lambda k: .245 * k ** -1.665 + 2.81
    ks = np.linspace(.02, .5, 60); W = {n: np.exp(-n / (2 * ne(ks))) for n in (2, 15, 40)}
    B = svg(ln(38, 160, 284, 160, INK, 1.6), ln(38, 160, 38, 16, INK, 1.6), "".join(poly([(38 + 240 * (k - .02) / .48, 160 - 135 * w) for k, w in zip(ks, W[n])], "none", c, 3, close=False) for n, c in ((2, V), (15, POSE), (40, H))),
            tx(236, 44, "早", V), tx(152, 76, "中", POSE), tx(92, 128, "晚", H), tx(160, 186, "空間頻率", NOISE), f'<text transform="translate(22 90) rotate(-90)" text-anchor="middle" fill="{NOISE}" font-size="15">剩下的訊號</text>')
    C = svg(rect(80, 20, 140, 140, "#fff", INK), "".join(circ(80 + 1.1 * x, 20 + 1.1 * y, 12, V, op=.95) for x, y in base))
    return [(A, "**對齊。** 冰在照射下移動，每個影格的粒子都偏了一點。估出每個影格的位移，再搬回去。"), (B, "**加權。** 越晚的影格損傷越重，高頻先消失。權重取剩下的訊號振幅。"), (C, "**相加。** 每個頻率都用最合適的組合，得到一張顯微照片。")]


@fig(3)
def euler():
    global CA
    keep, CA = CA, np.radians(-118)
    try:
        return _euler()
    finally:
        CA = keep


def _euler():
    R = frame(50, 65); v = R[2]; c = cam(v); o = cam([0, 0, 0])
    sq = cam(v + .34 * np.array([R[0] + R[1], R[0] - R[1], -R[0] - R[1], -R[0] + R[1]]))
    psi = .7; Q = np.array([[cos(psi), sin(psi)], [-sin(psi), cos(psi)]]) @ R[:2]
    sq2 = cam(v + .34 * np.array([Q[0] + Q[1], Q[0] - Q[1], -Q[0] - Q[1], -Q[0] + Q[1]]))
    fl = lambda pts, **k: poly(pts, "none", LINE, 1.2, close=False, dash="4 4")
    mer = [cam([sin(t) * cos(np.radians(65)), sin(t) * sin(np.radians(65)), cos(t)]) for t in np.linspace(0, np.radians(50), 20)]
    eq = [cam([.55 * cos(t), .55 * sin(t), 0]) for t in np.linspace(0, np.radians(65), 20)]
    ax = ln(*o, *cam([0, 0, 1.0]), NOISE, 1.5) + ln(*o, *cam([1.0, 0, 0]), NOISE, 1.5) + tx(cam([0, 0, 1.0])[0] - 12, cam([0, 0, 1.0])[1] + 4, "z", NOISE, m=True) + tx(cam([1.12, 0, 0])[0], cam([1.12, 0, 0])[1] + 6, "x", NOISE, m=True)
    foot = cam([v[0], v[1], 0])
    A = svg(ball(), ax, ln(*o, *foot, POSE, 1.3, "4 4"), poly(eq, "none", H, 3, close=False), ln(*o, *c, POSE, 3, "", True), tx(eq[10][0], eq[10][1] + 18, "rot", H, size=15))
    B = svg(ball(), ax, poly(mer, "none", V, 3.5, close=False), ln(*o, *c, POSE, 3, "", True), tx(mer[9][0] + 8, mer[9][1] - 8, "tilt", V, "start", size=15))
    C = svg(ball(), ln(*o, *c, POSE, 3), poly(sq, "#fff", NOISE, 1.5, .8, dash="4 4"), poly(sq2, V, INK, 2, .2), ln(*c, *((sq2[0] + sq2[1]) / 2), Z, 2.5, "", True), tx(c[0] + 34, c[1] + 40, "psi", Z, size=15))
    return [(A, "**rot。** 投影方向的方位角，繞 $z$ 軸量。"), (B, "**tilt。** 投影方向離開 $z$ 軸多少。這兩個角決定球面上的一點。"), (C, "**psi。** 影像繞著投影方向再轉多少，也就是平面內旋轉。")]


@fig(2)
def arrays():
    def row(L, y, order, mark, x0=20):
        w = 32
        return "".join(rect(x0 + w * i, y, w, 30, H if k == mark else "#fff", INK, 1.5, .28 if k == mark else 1) + tx(x0 + w * i + w / 2, y + 21, k, INK, size=15) for i, k in enumerate(order))

    def one(L):
        a, m = list(range(L)), L // 2
        b = a[m:] + a[:m]
        xa, xb = 20 + 32 * m + 16, 36
        return svg(tx(20, 20, f"L = {L}：原點在第 {m} 格", INK, "start"), row(L, 32, a, m), ln(xa, 66, xb + 6, 104, H, 2.2, "", True), row(L, 108, b, m), tx(20, 162, "FFT 要的排列：原點搬到最前面", NOISE, "start", size=15), h=176)
    return [(one(8), "偶數邊長：左邊比右邊多一格。"), (one(7), "奇數邊長：`ifftshift` 與 `fftshift` 搬動的格數不同，不能互換。")]


@fig(3)
def moi():
    c = (150, 100); t = -.55; bb = BALLS * [1, .62, 1, .95]
    ax = lambda L, col: ln(150 - L * cos(t), 100 - L * sin(t), 150 + L * cos(t), 100 + L * sin(t), col, 3)
    A = svg(blob(*c, 82, V, t, .8, bb), ax(98, BAD), arc(150, 100, 60, 0, degrees(t), INK, 2), ln(150, 100, 250, 100, NOISE, 1.2, "4 4"), tx(226, 86, "θ", INK, m=True, size=20))
    g = [(70 + 160 * i / 8, 20 + 160 * j / 8) for i in range(9) for j in range(9)]
    B = svg("".join(circ(x, y, 1.2 + 7 * ((x - 150) ** 2 + (y - 100) ** 2) / 12800, H, op=.65) for x, y in g), blob(*c, 50, V, t, .45, bb), circ(150, 100, 108 * .88, "none", INK, 1.5, 1, "5 4"))
    C = svg(rect(34, 30, 100, 120, "#fff", INK), noise(34, 30, 100, 120, 330, 7), blob(84, 90, 40, V, t, .25, bb), ln(142, 90, 164, 90, INK, 2, "", True), rect(170, 30, 100, 120, "#fff", INK), blob(220, 90, 40, V, t, .85, bb),
            ln(220 - 52 * cos(t), 90 - 52 * sin(t), 220 + 52 * cos(t), 90 + 52 * sin(t), BAD, 3))
    return [(A, "**一次算出角度。** 二階動差的主軸就是影像的長軸，不必逐角搜尋，也不必參考圖。"), (B, "**越外圍權重越大。** 二階動差用距離平方加權，圓點大小表示權重。遮罩收緊，外圍的雜訊就進不來。"), (C, "**先去雜訊再算。** 主軸回到正確的方向，可以直接當成局部搜尋的起點。")]


@fig(3)
def blindspot():
    g = np.random.default_rng(3); n, w = 7, 22; im = .25 + .5 * np.exp(-((np.arange(n)[:, None] - 3.4) ** 2 + (np.arange(n) - 2.8) ** 2) / 5) + .13 * g.normal(size=(n, n))
    cell = lambda i, j, f, s=LINE, sw=1: rect(73 + w * j, 18 + w * i, w, w, f, s, sw)
    gray = lambda v: f"rgb({int(235 - 190 * min(max(v, 0), 1))},{int(238 - 170 * min(max(v, 0), 1))},{int(244 - 110 * min(max(v, 0), 1))})"
    full = "".join(cell(i, j, gray(im[i, j])) for i in range(n) for j in range(n))
    A = svg(full, cell(3, 3, "#fff", BAD, 3), tx(73 + w * 3.5, 18 + w * 3.5 + 7, "?", BAD, size=19))
    B = svg(full.replace("<rect", '<rect opacity=".8"'), "".join(ln(150 + 62 * cos(a), 95 + 62 * sin(a), 150 + 19 * cos(a), 95 + 19 * sin(a), V, 2.2, "", True) for a in np.linspace(0, 2 * pi, 9)[:-1]), cell(3, 3, gray(.62), V, 3))
    C = svg(full, cell(3, 3, gray(im[3, 3]), H, 4))
    return [(A, "**輸入。** 把第 $j$ 個像素藏起來，$f_j$ 只看得到其他像素。"), (B, "**預測。** 相鄰像素的訊號接近，所以猜得到訊號；雜訊彼此獨立，所以猜不到雜訊。"), (C, "**目標。** 拿藏起來的原值當答案。它的雜訊和輸入無關，平均後不影響學到的函數。")]


@fig(2)
def warp():
    z = np.linspace(0, 1, 13); u = z ** 2.2
    X = lambda t: 36 + 330 * t
    S = lambda y, q, c, lab: ln(28, y, 374, y, INK, 2) + "".join(circ(X(t), y, 6, c, op=.85) for t in q) + tx(384, y + 6, lab, INK, "start", True, 20)
    s = svg("".join(ln(X(a), 62, X(b), 138, LINE, 1.4) for a, b in zip(z, u)), S(55, z, Z, "z"), S(145, u, Z, "u"), tx(200, 24, "均勻", Z), tx(74, 182, "看起來很擠", BAD), tx(300, 182, "看起來很疏", BAD), h=196, w=410)
    return [(s, "上下兩排是同一批粒子，只換了座標 $u=h(z)$。解碼器也跟著換，影像的概似完全相同。"),
            ('<ul class="cp-list"><li><b>會變的</b>兩點的距離、疏密、由疏密算出的能量高低。</li><li><b>不變的</b>粒子的先後次序、誰在誰旁邊、每個點解碼出來的密度圖。</li></ul>', "")]


# ── 研究地圖：可以點的 HTML ──────────────────────────────────────────────
@fig(2)
def whiten():
    """正文的兩像素例子：變異數 1 與 9，殘差 A=(2,0)、B=(0,3)。"""
    def one(sx, sy, a, b, cap):
        u, cx, cy = 21, 150, 100
        g = np.random.default_rng(4).normal(size=(90, 2)) * [sx, sy]
        cloud = "".join(circ(cx + u * x, cy - u * y, 1.8, NOISE, op=.45) for x, y in g if abs(u * y) < 92)
        ell = f'<ellipse cx="{cx}" cy="{cy}" rx="{u * sx}" ry="{u * sy}" fill="none" stroke="{NOISE}" stroke-width="2"/>'
        A, B = (cx + u * a, cy), (cx, cy - u * b)
        return svg(cloud, ln(30, cy, 270, cy, LINE, 1.4), ln(cx, 6, cx, 194, LINE, 1.4), ell, ln(cx, cy, *A, V, 3), ln(cx, cy, *B, H, 3),
                   circ(*A, 6, V), circ(*B, 6, H), tx(A[0] + 13, cy - 10, "A", V, "start", b=True, size=18), tx(cx + 13, B[1] + 2, "B", H, "start", b=True, size=18))
    return [(one(1, 3, 2, 3, ""), "**白化前。** 垂直方向的標準差是水平方向的三倍。平方距離是 A 的 $4$ 對 B 的 $9$，看起來 A 較好。"),
            (one(1, 1, 2, 1, ""), "**每個方向除以標準差之後。** 雜訊變成圓的，平方距離是 A 的 $4$ 對 B 的 $1$，其實 B 較好。灰圈是一個標準差。")]


@fig()
def se2():
    """正文的例子：psi=90 度、t=(5,0)。y 軸往上，正角逆時針。"""
    u, X, Y = 14, 125, 110
    F = [(0, 0), (0, 3), (2, 3), (2, 2.2), (.8, 2.2), (.8, 0)]
    P = lambda q: (X + u * q[0], Y - u * q[1])
    rot = lambda q, s: (-s * q[1], s * q[0])
    ax = ln(20, Y, 280, Y, LINE, 1.4) + ln(X, 10, X, 190, LINE, 1.4)
    shp = lambda pts, c, op=.85, dash="": poly([P(q) for q in pts], c if op else "none", c, 2, op, dash=dash)
    orig = shp(F, NOISE, 0, "4 3")
    fwd = [(x + 5, y) for x, y in (rot(q, 1) for q in F)]
    good = [rot((x - 5, y), -1) for x, y in fwd]
    bad = [(x - 5, y) for x, y in (rot(q, -1) for q in fwd)]
    return [(svg(ax, orig, shp(fwd, POSE), ln(*P((0, -1.2)), *P((5, -1.2)), INK, 2, "", True), tx(P((2.5, -2.9))[0], P((2.5, -2.9))[1], "t = (5, 0)", INK)),
             "**觀測。** 虛線的物體先轉 $90^\\circ$，再移 $(5,0)$。"),
            (svg(ax, shp(good, Z), orig), "**先移 $(-5,0)$，再轉 $-90^\\circ$。** 和原來的虛線重合。"),
            (svg(ax, orig, shp(bad, BAD)), "**先轉 $-90^\\circ$，再移 $(-5,0)$。** 位移被旋轉帶走了，擺不回去；轉完之後該移的是 $(0,5)$。")]


@fig()
def rct():
    tau = np.radians(50)
    t = np.linspace(0, 2 * pi, 72, endpoint=False)
    cone = lambda a, s: np.stack([np.sin(a) * np.cos(t), np.sin(a) * np.sin(t), np.full_like(t, s * np.cos(a))], 1)
    side = lambda deg, xs: poly([(150 + 62 * cos(np.radians(deg)), 78 + 62 * sin(np.radians(deg))), (150 - 62 * cos(np.radians(deg)), 78 - 62 * sin(np.radians(deg)))], "none", INK, 4, close=False)
    a = np.radians(50)
    grid = "".join(blob(150 + d * cos(a), 78 + d * sin(a), 15, V) for d in (-42, 0, 42))
    A = svg(poly([(150 + 74 * cos(a), 78 + 74 * sin(a)), (150 - 74 * cos(a), 78 - 74 * sin(a))], "none", INK, 3, close=False), grid, ln(76, 78, 224, 78, NOISE, 1.5, "5 4"),
            arc(150, 78, 40, 0, 50, POSE, 2), tx(203, 106, "τ", POSE, m=True, size=20), "".join(ln(x, 2, x, 22, INK, 2, "", True) for x in (120, 150, 180)), ln(80, 176, 220, 176, INK, 3), tx(150, 196, "偵測器", INK, size=15), tx(192, 18, "電子束", INK, "start", size=15))
    C = cone(tau, 1)
    B = svg(ball(), poly(cam(C), POSE, POSE, 2, .12), "".join(ln(150, 100, *cam(C[k]), POSE, 2, "", True) for k in range(0, 72, 9)), ln(150, 100, *cam([0, 0, 1.0]), INK, 1.5, "4 4"), tx(162, 22, "z", INK, m=True, size=18))
    m = pi / 2 - tau
    up, dn = cam(cone(m, 1)), cam(cone(m, -1))
    tri = lambda q: poly([(150, 100), q[np.argmin(q[:, 0])], q[np.argmax(q[:, 0])]], BAD, "none", op=.22) + poly(q, BAD, BAD, 1.8, .22)
    D = svg(ball(), tri(dn), tri(up), ln(150, 100, *cam([0, 0, 1.0]), INK, 1.5, "4 4"), tx(162, 14, "z", INK, m=True, size=18))
    return [(A, "**先傾斜 $\\tau$ 拍一張，再以 $0^\\circ$ 拍一張。** 粒子都以同一面貼在膜上，$0^\\circ$ 的影像只差平面內的 $\\psi_i$。"),
            (B, "**投影方向落在圓錐上。** $\\psi_i$ 在一圈內均勻，方向就均勻分布在半頂角 $\\tau$ 的圓錐。"),
            (D, "**Fourier 空間缺兩個圓錐。** 沿 $z$ 軸、半頂角 $90^\\circ-\\tau$ 的區域沒有任何切片通過。")]


@fig(4)
def posterior():
    x = np.linspace(0, 1, 160)
    n = lambda m, s: np.exp(-(x - m) ** 2 / 2 / s ** 2)
    def one(p, c):
        p = p / p.sum(); k = 122 / .085
        y = 160 - np.minimum(k * p, 140)
        return svg(poly([(24, 160), *zip(24 + 252 * x, y), (276, 160)], c, c, 2, .2), ln(24, 160, 276, 160, LINE, 1.5), tx(276, 190, "姿態", INK, "end", size=25))
    return [(one(n(.45, .035), Z), "**單一而窄。** 角度可以估得很準。"), (one(n(.5, .16), H), "**拉長。** 接近軸對稱，繞軸的角度分不清。"),
            (one(n(.25, .035) + .8 * n(.75, .035), POSE), "**兩個峰。** 偽對稱，或正反面相似。"), (one(1 + .06 * np.sin(17 * x) + .05 * np.cos(41 * x), NOISE), "**幾乎平坦。** 影像幾乎看不出角度。")]


@fig()
def subtract():
    """大塊、會擺動的臂與一顆小配體；顏色依內外。"""
    body = np.array([[-.5, .15, 0, .34], [-.05, .3, 0, .33], [-.3, -.25, 0, .3]])
    armA, armB = np.array([[.38, .1, 0, .21], [.68, -.1, 0, .18]]), np.array([[.38, .16, 0, .21], [.72, .2, 0, .18]])
    lig = circ(103, 42, 9, Z)
    fr = rect(60, 12, 180, 176, "#fff", LINE, 1.5)
    ring = circ(103, 42, 20, "none", H, 2.5, dash="5 4")
    A = svg(fr, blob(155, 105, 74, NOISE, 0, .55, np.vstack([body, armA])), lig, ring)
    B = svg(fr, blob(155, 105, 74, NOISE, 0, .55, np.vstack([body, .5 * (armA + armB)])), ring)
    C = svg(fr, blob(155, 105, 74, NOISE, 0, .16, np.vstack([armA])), lig, ring)
    return [(A, "**影像 $y_i$。** 想看的只有圈內的小配體，外部的投影卻大得多。"), (B, "**由共識圖預測外部** $A_i\\widehat V_{\\rm out}$。會動的部分只有平均的樣子。"),
            (C, "**相減之後再比對。** 干擾從整個外部縮小成外部的誤差，配體成為主要的差別。")]


@fig(1)
def shapley():
    """八個頂點的成績直接讀 budget 的輸出。右：姿態；上：類別；斜後：挑選。"""
    from pathlib import Path
    S = {}
    for line in (Path(__file__).resolve().parent.parent / "out/synthetic_data/budget.txt").read_text(encoding="utf-8").splitlines():
        w = line.split()
        if w and w[0] in ("估計", "真值") and w[1] in ("估計", "真值"):
            S[tuple(int(q == "真值") for q in w[:3])] = float(w[3])
    P = lambda v: (150 + 330 * v[2] + 120 * v[0], 275 - 150 * v[1] - 70 * v[0])
    out = []
    for v in S:
        for k in range(3):
            if not v[k]:
                u = tuple(1 if i == k else q for i, q in enumerate(v))
                out.append(ln(*P(v), *P(u), LINE, 1.6))
    for path, c in (((0, 1, 2), POSE), ((2, 1, 0), Z)):
        v = (0, 0, 0)
        for k in path:
            u = tuple(1 if i == k else q for i, q in enumerate(v)); (a, b), (x, y) = P(v), P(u); d = ((x - a) ** 2 + (y - b) ** 2) ** .5
            out.append(ln(a + 28 * (x - a) / d, b + 28 * (y - b) / d, x - 28 * (x - a) / d, y - 28 * (y - b) / d, c, 3, "", True))
            dx, dy = {0: (14, 20), 1: (12 if c == Z else -12, 6), 2: (0, -10 if c == POSE else 24)}[k]
            out.append(tx((a + x) / 2 + dx, (b + y) / 2 + dy, f"{['挑選', '類別', '姿態'][k]} {S[u] - S[v]:+.2f}".replace('-', '−'), c, {0: "start", 1: "start" if c == Z else "end", 2: "middle"}[k], size=15, b=True)); v = u
    for v, s in S.items():
        x, y = P(v); e = v in ((0, 0, 0), (1, 1, 1))
        out += [rect(x - 26, y - 14, 52, 28, "#fff", INK if e else "#8fa0b8", 3 if e else 1.5, rx=7), tx(x, y + 5, f"{s:.2f}", INK, size=15, b=e)]
    out += [tx(150, 316, "三項都用估計", INK, size=15), tx(600, 28, "三項都換成真值", INK, size=15)]
    return f'<div class="scrollx" tabindex="0">{SWIPE}{svg(*out, h=330, w=740)}</div>'


@fig(1)
def profile():
    """輪廓 HMM 的三種狀態與允許的轉移。"""
    out, xs = [], (110, 300, 490, 680)
    for j, x in enumerate(xs):
        k = str(j + 1)
        if j < 3:
            X = xs[j + 1]
            out += [ln(x + 27, 170, X - 27, 170, INK, 2.4, "", True), ln(x + 22, 152, X - 24, 62, H, 1.6, "", True),
                    "" if j == 0 else ln(x + 24, 48, X - 24, 48, H, 1.6, "", True) + ln(x + 24, 60, X - 25, 154, H, 1.6, "", True),
                    ln(x + 20, 189, x + 74, 252, Z, 1.6, "", True), ln(x + 118, 252, X - 20, 191, Z, 1.6, "", True), arc(x + 95, 295, 13, -30, 210, Z, 1.6),
                    poly([(x + 95, 244), (x + 119, 268), (x + 95, 292), (x + 71, 268)], "#fff", Z, 2.2), tx(x + 95, 274, sub("I", k), Z, m=True, size=19)]
        out += [rect(x - 27, 146, 54, 48, "#fff", V, 2.4, rx=6), tx(x, 176, sub("M", k), V, m=True, size=20)]
        out += [circ(x, 48, 24, "#fff", H, 2.2), tx(x, 54, sub("D", k), H, m=True, size=19)] if j else []
    out += [tx(20, 54, "略過", H, "start", size=15), tx(20, 176, "配對", V, "start", size=15), tx(20, 274, "多出", Z, "start", size=15)]
    return f'<div class="scrollx" tabindex="0">{SWIPE}{svg(*out, h=318, w=740)}</div>'


@fig()
def researchmap():
    card = lambda page, name, year, what, cls="", c=INK: (f'<a class="rm-c {cls}" style="--c:{c}" href="{page}.html"><b>{name}</b>'
                                                          f'<span class="rm-y">{year}</span><span class="rm-w">{what}</span></a>')
    ar = lambda cls, c: f'<i class="rm-a {cls}" style="--c:{c}" aria-hidden="true"></i>'
    lines = "".join((
        card("lab_mpca", "MPCA", "2012", "把影像當矩陣降維", "r13 c1", V), ar("r13 c2", V),
        card("lab_2sdr", "2SDR", "2020", "係數再降維，自動選維度", "r13 c3", V), '<i class="rm-v" aria-hidden="true"></i>', ar("r1 c4", V), ar("r2 c4", V), ar("r3 c4", V),
        card("lab_em2sdr", "EM-2SDR", "2025", "直接由投影估計三維變化", "r1 c5", V),
        card("lab_2sdr", "Pre-Pro", "2020", "分類前去雜訊與初始對齊", "r2 c5", V),
        card("lab_gamma_sup", "γ-SUP", "2014", "不給類別數的穩健分群", "r4 c1", H), ar("r4 c24", H),
        card("lab_alignment", "RE2DC", "2022 起", "降維、分群、對齊合成一個迴圈", "r34 c5", H)))
    steps = (("影像與粒子", NOISE, (("lab_picking", "CRISP", "2024 起", "分割挑粒子"), ("lab_picking", "主動學習", "2025 起", "決定先標哪些"),
                              ("lab_picking", "偽標籤", "2026", "用沒標的影像"), ("lab_denoise", "去雜訊", "2023 起", "不需乾淨影像"))),
             ("對齊與分類", H, (("lab_alignment", "Cryo-RALib", "2021", "GPU 對齊"), ("lab_alignment", "rAMI", "2021", "慣性矩讀角度"),
                          ("lab_gamma_sup", "γ-EM", "2023", "加速穩健 EM"))),
             ("角度與重建", POSE, (("lab_cryoforum", "Cryo-forum", "2024", "角度與不確定性"), ("lab_em2sdr", "動態重建 UQ", "2023", "可信區間"))),
             ("異質性", Z, (("lab_network", "網路分析", "2020 起", "不估角度也能分構形"), ("lab_heterogeneity", "GMM 與流形", "2023 起", "連續構形"),
                         ("lab_cleapa", "CLEAPA", "2023 起", "找構形路徑"), ("lab_intrinsic_dim", "本徵維度", "2026", "估計自由度"))),
             ("建模", INK, (("lab_modeling", "銳化評估", "2025", "選對指標"), ("lab_modeling", "原子定位", "2026", "候選點變原子"))))
    grid = "".join(f'<div class="rm-g"><p style="--c:{c}">{t}</p>{"".join(card(*a, c=c) for a in cs)}</div>' for t, c, cs in steps)
    return (f'<div class="rm"><p class="rm-h">兩條方法主線</p><div class="rm-l">{lines}</div>'
            f'<p class="rm-h">各分析步驟的工作</p><div class="rm-s">{grid}</div></div>')
