"""正規化互相關的虛無分布，用 scikit-image 的 match_template 驗證。"""
import numpy as np
from scipy.stats import t as student
from skimage.feature import match_template
from _lab import plt, save, show, value, BLUE, ORANGE, GRAY
from _tools import dft, idft, view

rng = np.random.default_rng(4)
tpl = view(48)[0][13:36, 13:36]; d = tpl.size             # 23×23 的模板
M = 256
r = np.concatenate([match_template(rng.normal(size=(M, M)), tpl).ravel() for _ in range(12)])
T = r * np.sqrt((d - 2) / (1 - r ** 2))                   # 虛無假設下服從自由度 d-2 的 t 分布
for a in (1e-2, 1e-3, 1e-4):
    print(f"名目 {a:.0e}：r 的門檻 {(lambda q: q / np.sqrt(d - 2 + q * q))(student.isf(a, d - 2)):.3f}，實際超過的比例 {(T > student.isf(a, d - 2)).mean():.2e}")
# hide
# 冰厚不均勻時：未正規化的互相關跟著雜訊大小跑
X = np.arange(M)[None] / M; sd = 1 + 2 / (1 + np.exp(-(X - 0.6) * 14)); bg = 4 * X                     # 右半邊的冰較厚：較亮、雜訊較大
pos = [(50, 50), (60, 200), (128, 90), (190, 210), (210, 120), (120, 190)]
mic = bg + sd * rng.normal(size=(M, M)); full = view(48)[0] * 0.16
for a, b in pos: mic[a - 24:a + 24, b - 24:b + 24] += full * sd[0, b]
K = np.zeros((M, M)); K[:23, :23] = tpl - tpl.mean(); K = np.roll(K, (-11, -11), (0, 1))
raw = np.real(np.fft.ifft2(np.fft.fft2(mic) * np.conj(np.fft.fft2(K)))); ncc = match_template(mic, tpl, pad_input=True)
def top(C, k=6, rad=12):
    C = C.copy(); C[:16] = C[-16:] = -9e9; C[:, :16] = C[:, -16:] = -9e9; out = []
    for _ in range(k):
        i, j = np.unravel_index(C.argmax(), C.shape); out.append((i, j)); C[max(i - rad, 0):i + rad, max(j - rad, 0):j + rad] = -9e9
    return out
hit = lambda P: sum(any(np.hypot(i - a, j - b) < 5 for a, b in pos) for i, j in P)
fig, ax = plt.subplots(1, 4, figsize=(11.5, 3), width_ratios=[1.4, 1, 1, 1])
g = np.linspace(-5, 5, 200); ax[0].hist(T, 80, density=True, color=GRAY, alpha=.6); ax[0].plot(g, student.pdf(g, d - 2), color=BLUE); ax[0].set_title("雜訊中的 $r$ 換算成 $t$"); ax[0].set_xlim(-5, 5)
show(ax[1], mic, "六顆粒子，右側雜訊較大")
for a, C, nm, key in ((ax[2], raw, "互相關", "raw"), (ax[3], ncc, "正規化互相關", "ncc")):
    P = top(C); show(a, C, f"{nm}：前六名中 {hit(P)} 個"); a.scatter([p[1] for p in P], [p[0] for p in P], s=70, facecolors="none", edgecolors=ORANGE, lw=1.6); value(**{key: hit(P)})
save(fig, "ncc_null"); value(d=d, p3=(T > student.isf(1e-3, d - 2)).mean() * 1e3)
# show
