"""匹配濾波的虛無分布、檢定力與三種模板的比較。"""
import numpy as np
from scipy.stats import norm
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _tools import color, dft, ice_psd, view

rng = np.random.default_rng(2)
L, m = 48, 3000
S = ice_psd(L); s = 0.11 * view(L)[0]; F = dft(s)
rho = np.sqrt((np.abs(F) ** 2 / S).sum())               # ρ = √(sᵀΣ⁻¹s)

def statistic(y, G):
    """用濾波器 G 計算 Re⟨G, y⟩，再除以它在虛無假設下的標準差。"""
    return np.real(np.conj(G) * dft(y)).sum((1, 2)) / np.sqrt((np.abs(G) ** 2 * S).sum())

y0 = color(rng, S, m); y1 = s + color(rng, S, m)         # 沒有粒子、有粒子
filters = {"匹配濾波 Σ⁻¹s": F / S, "直接用模板 s": F, "模板只剩低頻": F / S * (np.abs(F) > 0.15 * np.abs(F).max())}
z = norm.isf(0.01)
print(f"ρ = {rho:.2f}，顯著水準 0.01 的理論檢定力 {norm.cdf(rho - z):.3f}")
# hide
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
for (name, G), c, key in zip(filters.items(), (BLUE, ORANGE, GREEN), ("mf", "raw", "low")):
    t0, t1 = statistic(y0, G), statistic(y1, G)
    print(f"{name}：虛無 平均 {t0.mean():.2f} 標準差 {t0.std():.2f}；有粒子 平均 {t1.mean():.2f}；檢定力 {(t1 > z).mean():.3f}")
    value(**{key: (t1 > z).mean(), key + "_m": t1.mean(), key + "_fp": (t0 > z).mean()})
    th = np.quantile(t0, 1 - np.linspace(0.001, .5, 200)); ax[1].plot(np.linspace(0.001, .5, 200), [(t1 > h).mean() for h in th], color=c, label=name)
    if key == "mf":
        b = np.linspace(-4, 8, 60); g = np.linspace(-4, 8, 300)
        ax[0].hist(t0, b, density=True, alpha=.5, color=GRAY, label="只有雜訊"); ax[0].hist(t1, b, density=True, alpha=.5, color=BLUE, label="有粒子")
        ax[0].plot(g, norm.pdf(g), color="k", lw=1); ax[0].plot(g, norm.pdf(g - rho), color="k", lw=1); ax[0].axvline(z, color=ORANGE, ls="--"); ax[0].set_xlabel("統計量 T"); ax[0].legend(fontsize=9)
value(rho=rho, power=norm.cdf(rho - z))
ax[1].set_xlabel("偽陽性率"); ax[1].set_ylabel("檢定力"); ax[1].legend(fontsize=9)
save(fig, "matched")
# show
