"""位移未知時估計訊號振幅：逐張取最大會高估，邊際化不會。"""
import numpy as np
from scipy.optimize import brentq
from _lab import plt, save, value, BLUE, ORANGE, GRAY

rng = np.random.default_rng(8)
d, n = 64, 20000
g = np.arange(d) - d // 2
s = np.exp(-g ** 2 / 18) - 0.7 * np.exp(-(g - 9) ** 2 / 8); s -= s.mean(); s /= np.linalg.norm(s)
fs = np.conj(np.fft.rfft(s))

def estimate(a, sigma=1.0):
    y = a * s[(np.arange(d) - rng.integers(d, size=(n, 1))) % d] + sigma * rng.normal(size=(n, d))
    c = np.fft.irfft(np.fft.rfft(y) * fs, d)                          # c[i,t] = ⟨y_i, T_t s⟩
    hard = c.max(1).mean()                                            # 每張選一個最佳位移
    def score(b):                                                     # 邊際概似對振幅 b 的微分
        w = np.exp(b * (c - c.max(1, keepdims=True)) / sigma ** 2); w /= w.sum(1, keepdims=True)
        return (w * c).sum(1).mean() - b
    grid = np.linspace(0.05, 12, 60); v = [score(b) for b in grid]
    j = [i for i in range(59) if v[i] > 0 >= v[i + 1]]
    return hard, brentq(score, grid[j[-1]], grid[j[-1] + 1]) if j else 0.0

amps = np.array([0, 1, 1.5, 2, 3, 4, 6, 8.0])
res = np.array([estimate(a) for a in amps])
for a, (h, m) in zip(amps, res): print(f"真振幅 {a:.1f}：逐張取最大 {h:.2f}，邊際概似 {m:.2f}")
# hide
fig, ax = plt.subplots(figsize=(5.6, 3.3))
ax.plot(amps, amps, color=GRAY, lw=1, label="真值"); ax.plot(amps, res[:, 0], "o-", color=ORANGE, label="逐張取最大"); ax.plot(amps, res[:, 1], "o-", color=BLUE, label="邊際概似")
ax.set_xlabel("真正的振幅 a（雜訊 σ = 1）"); ax.set_ylabel("估計值"); ax.legend(fontsize=9)
save(fig, "marginal"); value(h0=res[0, 0], m0=res[0, 1], h2=res[3, 0], m2=res[3, 1], h8=res[-1, 0], m8=res[-1, 1])
# show
