"""從 Poisson 計數到高斯雜訊，再到有色雜訊。"""
import numpy as np
from scipy import stats
from _lab import plt, save, show, value, BLUE, ORANGE, GRAY

rng = np.random.default_rng(6)
print("平均計數   標準化後的偏度   理論 1/√n   與常態的最大 CDF 差")
for m in (1, 10, 100, 450):
    c = rng.poisson(m, 400000); z = (c - m) / np.sqrt(m)
    j = np.arange(0, 4 * m + 20)                                       # 加半格的連續性修正
    ks = np.abs(stats.poisson.cdf(j, m) - stats.norm.cdf((j + .5 - m) / np.sqrt(m))).max()
    print(f"{m:6d} {stats.skew(z):14.3f} {1 / np.sqrt(m):14.3f} {ks:16.4f}")
# hide
    value(**{f"ks{m}": ks})
# show

L = 64; f = np.hypot(np.fft.fftfreq(L)[None], np.fft.fftfreq(L)[:, None])
S = 0.3 + 3.0 / (1 + (f / 0.05) ** 2)                                   # 低頻較強的功率譜
def colored(n):
    """白雜訊的 Fourier 係數乘上 √S，再轉回實空間。"""
    return np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, L, L))) * np.sqrt(S)))
E = colored(3000); F = np.fft.fft2(E, norm="ortho")
i, j, k = (0, 3), (0, 4), (5, 20)
c = lambda a, b: abs(np.mean(F[(slice(None),) + a] * F[(slice(None),) + b].conj())) / np.sqrt(S[a] * S[b])
near = np.mean(E[:, 32, 32] * E[:, 32, 33]) / np.mean(E[:, 32, 32] ** 2)
print(f"相鄰像素的相關 {near:.2f}；不同頻率係數的相關 {c(i, j):.3f}、{c(i, k):.3f}（抽樣誤差約 {1 / np.sqrt(3000):.3f}）")
# hide
value(near=near, off=c(i, j), se=1 / np.sqrt(3000))
fig, ax = plt.subplots(1, 4, figsize=(11, 2.8), gridspec_kw=dict(width_ratios=[1.3, 1, 1, 1.3]))
j2 = np.arange(0, 26); ax[0].bar(j2, stats.poisson.pmf(j2, 10), color="#a9c5ee", label="Poisson(10)"); x = np.linspace(0, 25, 300)
ax[0].plot(x, stats.norm.pdf(x, 10, np.sqrt(10)), color=ORANGE, label="N(10, 10)"); ax[0].legend(fontsize=9); ax[0].set_xlabel("計數")
show(ax[1], rng.normal(size=(L, L)), "白雜訊"); show(ax[2], E[0], "有色雜訊")
r = np.round(f * L).astype(int); a = lambda Q: (np.bincount(r.ravel(), Q.ravel()) / np.bincount(r.ravel()))[: L // 2]
ax[3].plot(np.arange(L // 2) / L, a(np.mean(abs(F) ** 2, 0)), color=BLUE, label="估計"); ax[3].plot(np.arange(L // 2) / L, a(S), "--", color=ORANGE, label="設定")
ax[3].set_xlabel("頻率（週期/像素）"); ax[3].set_title("功率譜"); ax[3].legend(fontsize=9)
save(fig, "noise")
