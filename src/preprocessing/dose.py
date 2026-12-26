"""劑量加權：每個頻率各自挑最好的影格權重。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY

def critical_exposure(k):
    """Grant 與 Grigorieff 的擬合：N_e(k) = 0.245 k^-1.665 + 2.81（300 kV，e/Å²）。"""
    return 0.245 * k ** -1.665 + 2.81

def dose_weights(k, N):
    """回傳 (影格, 頻率) 的權重 q / sqrt(Σq²)，相加後雜訊功率不變。"""
    q = np.exp(-N[:, None] / (2 * critical_exposure(k)))
    return q / np.sqrt(np.sum(q ** 2, 0))

# hide
from scipy.optimize import brentq
u = brentq(lambda u: 2 * u * np.exp(-u) - (1 - np.exp(-u)), 0.5, 3)
print(f"單張曝光的最佳劑量 = {2*u:.3f} N_e")
rng = np.random.default_rng(0)
T, per = 40, 1.5; N = (np.arange(T) + 0.5) * per         # 60 e/Å²
k = np.linspace(1 / 50, 1 / 2.5, 200); ne = critical_exposure(k); q = np.exp(-N[:, None] / (2 * ne)); w = dose_weights(k, N)
plain = lambda n: q[:n].sum(0) ** 2 / n                  # 相對於第一個影格的 SNR 倍數
best = np.sum(q ** 2, 0)
fig, ax = plt.subplots(1, 3, figsize=(10.8, 3.3))
for r, c in zip([15, 7, 4, 3], [GRAY, GREEN, BLUE, ORANGE]):
    n = np.linspace(0.5, 100, 300); e = critical_exposure(1 / r)
    s = (2 * e * (1 - np.exp(-n / (2 * e)))) ** 2 / n
    ax[0].plot(n, s / s.max(), color=c, label=f"{r} Å，$N_e$ = {e:.1f}"); ax[0].plot(2.513 * e, 1, "o", color=c, ms=4)
ax[0].set_xlabel("總劑量（e/Å²）"); ax[0].set_title("不加權相加的 SNR（最大值為 1）", fontsize=11); ax[0].legend(fontsize=8.5, loc="lower center", ncols=2); ax[0].set_ylim(-.34, 1.05); ax[0].set_yticks([0, .25, .5, .75, 1])
for i, c in zip([0, 9, 19, 39], [GRAY, GREEN, BLUE, ORANGE]): ax[1].plot(k, w[i], color=c, label=f"第 {N[i]:.0f} e/Å²")
ax[1].set_title("影格權重"); ax[1].legend(fontsize=8.5)
for n, c, l in [(10, GREEN, "只用前 15 e/Å²"), (40, ORANGE, "全部直接相加")]: ax[2].plot(k, plain(n) / best, color=c, label=l)
ax[2].axhline(1, color=BLUE, label="劑量加權"); ax[2].set_ylim(0, 1.08); ax[2].set_title("SNR／最佳 SNR"); ax[2].legend(fontsize=8.5, loc="lower left", bbox_to_anchor=(0, .08))
for a in ax[1:]: a.set_xticks([1 / 20, 1 / 5, 1 / 3], ["1/20", "1/5", "1/3"]); a.set_xlabel("空間頻率（1/Å）")
save(fig, "dose")
at = lambda y, r: float(np.interp(1 / r, k, y))
# 直接模擬核對：3.5 Å 的一個 Fourier 係數
ks = np.array([1 / 3.5]); qs = np.exp(-N / (2 * critical_exposure(ks[0]))); z = rng.normal(size=(200000, T)) + 0.3 * qs
snr = lambda a: (z @ a).mean() ** 2 / (z @ a).var() / 0.09
mc = [snr(np.ones(T)), snr(qs)]; th = [qs.sum() ** 2 / T, np.sum(qs ** 2)]
print(f"3.5 Å 的 SNR（以第一個電子的影格為 1）：直接相加 模擬 {mc[0]:.2f}、公式 {th[0]:.2f}；加權 模擬 {mc[1]:.2f}、公式 {th[1]:.2f}")
print("解析度（Å）  N_e   最佳單張劑量"); [print(f"{r:8.1f} {critical_exposure(1/r):8.1f} {2.513*critical_exposure(1/r):10.1f}") for r in (20, 10, 7, 4, 3)]
value(opt=2 * u, **{f"ne{r}": critical_exposure(1 / r) for r in (3, 4, 7, 10, 20)}, all3=at(plain(40) / best, 3), first3=at(plain(10) / best, 3), first20=at(plain(10) / best, 20), all20=at(plain(40) / best, 20), mc0=mc[0], mc1=mc[1], th0=th[0], th1=th[1], w3=w[39][np.argmin(abs(k - 1/3))] / w[0][np.argmin(abs(k - 1/3))])
