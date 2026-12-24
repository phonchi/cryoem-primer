"""有色雜訊會冒充主成分；σ² 也不能只看尾端特徵值。"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GRAY, RED
from _spa import project, random_rotations

rng = np.random.default_rng(9)
L, n = 32, 2500; d = L * L; g = d / n; edge = (1 + np.sqrt(g)) ** 2
f = np.hypot(np.fft.fftfreq(L)[None], np.fft.fftfreq(L)[:, None])
psd = 1 / (0.08 + f) ** 1.2; psd /= psd.mean()                       # 低頻強、高頻弱的雜訊功率譜，平均為 1
color = lambda e, a: np.real(np.fft.ifft2(np.fft.fft2(e) * a))
X = project(random_rotations(n, rng), L); X *= np.sqrt(0.5 / X.var())
noise = color(rng.normal(size=(n, L, L)), np.sqrt(psd))
Y = X + noise

def spectrum(A):
    A = A.reshape(n, -1); A = A - A.mean(0)
    _, s, Vt = np.linalg.svd(A, full_matrices=False); return s ** 2 / n, Vt

bg = color(rng.normal(size=(1000, L, L)), np.sqrt(psd))              # 沒有粒子的背景小圖
est = np.mean(np.abs(np.fft.fft2(bg)) ** 2, 0) / d                   # 平均週期圖估功率譜
white = color(Y, 1 / np.sqrt(est))
res = {"只有有色雜訊": spectrum(noise), "訊號 + 有色雜訊": spectrum(Y), "白化之後": spectrum(white)}
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3), sharey=True)
for a, (t, (w, _)) in zip(ax, res.items()):
    a.semilogy(np.arange(1, 121), w[:120], ".", ms=4, color=BLUE); a.axhline(edge, color=RED, ls="--", lw=1.2)
    a.set_title(f"{t}：{int((w > edge).sum())} 個超過上緣"); a.set_xlabel("排名")
ax[0].set_ylabel("特徵值")
save(fig, "noise")
k = [int((w > edge).sum()) for w, _ in res.values()]
print("超過白雜訊上緣的個數：", dict(zip(res, k)))

# σ² 的三種估法（白化後的資料，真值為 1）
w = res["白化之後"][0]
x = np.linspace((1 - np.sqrt(g)) ** 2, edge, 20001)[1:-1]
pdf = np.sqrt((edge - x) * (x - (1 - np.sqrt(g)) ** 2)) / (2 * np.pi * g * x)
med = x[np.searchsorted(np.cumsum(pdf) / pdf.sum(), .5)]             # MP 分布的中位數
tail, half, mp = w[int(d * 7 / 8):].mean(), w[d // 2:].mean(), np.median(w) / med
print(f"σ² 估計：最小 1/8 平均 {tail:.2f}，後半平均 {half:.2f}，中位數除以 MP 中位數 {mp:.2f}")
value(k0=k[0], k1=k[1], k2=k[2], tail=tail, half=half, mp=mp, med=med)
