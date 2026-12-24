"""尖峰模型：主成分何時看得見？"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GRAY, RED

rng = np.random.default_rng(1)
n, p = 1000, 500
g = p / n                                   # γ = p/n
edge = (1 + np.sqrt(g)) ** 2

def top(ell):
    """母體共變異數 I + ell·u uᵀ，u 取第一個座標軸。回傳最大特徵值與 (ûᵀu)²。"""
    X = rng.normal(size=(n, p)); X[:, 0] *= np.sqrt(1 + ell)
    _, s, Vt = np.linalg.svd(X / np.sqrt(n), full_matrices=False)
    return s ** 2, Vt[0, 0] ** 2

ells = np.linspace(0, 3, 16)
sim = np.array([[(lambda r: (r[0][0], r[1]))(top(l)) for _ in range(6)] for l in ells])
lam, cos2 = sim[..., 0].mean(1), sim[..., 1].mean(1)
L = np.linspace(0, 3, 300)
th_lam = np.where(L > np.sqrt(g), (1 + L) * (1 + g / np.maximum(L, 1e-9)), edge)
th_cos = np.where(L > np.sqrt(g), (1 - g / np.maximum(L, 1e-9) ** 2) / (1 + g / np.maximum(L, 1e-9)), 0)

fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
ev, _ = top(1.5)
ax[0].hist(ev, 60, density=True, color="#a9c5ee")
x = np.linspace((1 - np.sqrt(g)) ** 2, edge, 400)
ax[0].plot(x, np.sqrt((edge - x) * (x - (1 - np.sqrt(g)) ** 2)) / (2 * np.pi * g * x), color=BLUE, label="Marchenko–Pastur")
ax[0].annotate("尖峰", (ev[0], 0.02), (ev[0] - .1, .28), arrowprops=dict(arrowstyle="->", color=RED), color=RED, ha="center")
ax[0].set_title("樣本特徵值（ℓ = 1.5）"); ax[0].legend(fontsize=9)
ax[1].plot(L, th_lam, color=GRAY); ax[1].plot(ells, lam, "o", color=BLUE); ax[1].plot(L, 1 + L, ":", color=ORANGE)
ax[1].text(2.05, 2.75, "母體值 1+ℓ", color=ORANGE); ax[1].set_title("最大樣本特徵值")
ax[2].plot(L, th_cos, color=GRAY, label="理論極限"); ax[2].plot(ells, cos2, "o", color=BLUE, label="模擬"); ax[2].legend()
ax[2].set_title("與真方向的一致程度 cos²")
for a in ax[1:]:
    a.axvline(np.sqrt(g), color=RED, ls="--", lw=1.2); a.set_xlabel("尖峰強度 ℓ")
save(fig, "bbp")
print(f"γ = {g}，雜訊上緣 = {edge:.3f}，可見門檻 √γ = {np.sqrt(g):.3f}")
for l in (0.6, 1.0, 3.0):
    i = np.argmin(abs(ells - l)); print(f"ℓ = {ells[i]:.1f}：最大特徵值 {lam[i]:.2f}，cos² = {cos2[i]:.2f}")
i1, i3 = np.argmin(abs(ells - 1)), 15
value(edge=edge, thr=np.sqrt(g), lam1=lam[i1], cos1=cos2[i1], cos3=cos2[i3], cos0=cos2[np.argmin(abs(ells - .4))],
      tl1=2 * (1 + g), tc1=(1 - g) / (1 + g))
