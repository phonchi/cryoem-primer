"""姿態已知時，要多少張影像才能看到更細的尺度？"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GRAY, RED

rng = np.random.default_rng(8)
L, pixel, B, sigma = 64, 1.5, 120.0, 10.0
f = np.fft.fftfreq(L, pixel); s = np.hypot(f[None], f[:, None])
ring = np.round(s * L * pixel).astype(int); nr = L // 2
X = np.fft.fft2(rng.normal(size=(L, L)), norm="ortho")
X = X / abs(X)                                              # 真訊號：各頻率功率都是 1，相位隨機
X = X * np.exp(-B * s ** 2 / 4)                             # 每張影像共同的包絡

def frc(a, b):
    """逐環的 Fourier 相關。"""
    num = np.bincount(ring.ravel(), (a * b.conj()).real.ravel())
    den = np.sqrt(np.bincount(ring.ravel(), abs(a).ravel() ** 2) * np.bincount(ring.ravel(), abs(b).ravel() ** 2))
    return (num / den)[:nr]

def half(n):                                                # n 張已對齊影像的平均：雜訊變異 σ²/n
    return X + np.fft.fft2(rng.normal(scale=sigma / np.sqrt(n), size=(L, L)), norm="ortho")

ns = np.unique(np.logspace(2.5, 3.95, 12).astype(int)); k = np.arange(nr) / (L * pixel)
res2 = []
for n in ns:
    curve = np.mean([frc(half(n // 2), half(n // 2)) for _ in range(40)], 0)
    j = 3 + np.argmax(curve[3:] < 0.143)                            # 第一次低於 0.143 的環
    kc = k[j - 1] + (curve[j - 1] - .143) / (curve[j - 1] - curve[j]) * (k[1] - k[0])
    res2.append(kc ** 2)
slope, icpt = np.polyfit(res2, np.log(ns), 1)
print(f"ln n 對 1/d² 的斜率 {slope:.1f}，理論值 B/2 = {B / 2:.0f}")
for d in (6, 5, 4, 3.5): print(f"解析度 {d} Å：需要約 {np.exp(icpt + slope / d ** 2):,.0f} 張")
# hide
need = lambda d: np.exp(icpt + slope / d ** 2)
value(slope=slope, r64=need(4) / need(6), r43=np.exp(60 * (1 / 9 - 1 / 16)), r32=np.exp(60 * (1/4 - 1/9)), th64=np.exp(60*(1/16-1/36)))
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
for n, c in ((ns[0], GRAY), (ns[6], ORANGE), (ns[-1], BLUE)):
    ax[0].plot(k, np.mean([frc(half(n // 2), half(n // 2)) for _ in range(40)], 0), color=c, label=f"n = {n:,}")
ax[0].axhline(.143, color=RED, ls="--", lw=1); ax[0].set_xlabel("空間頻率（1/Å）"); ax[0].set_ylabel("兩個半組的相關"); ax[0].legend(fontsize=9)
ax[1].semilogy(res2, ns, "o", color=BLUE, label="模擬"); xx = np.linspace(min(res2), max(res2), 50)
ax[1].semilogy(xx, np.exp(icpt + B / 2 * xx + (slope - B / 2) * np.mean(res2)), color=ORANGE, label="斜率 B/2 的直線")
ax[1].set_xlabel("$1/d^2$（1/Å²）"); ax[1].set_ylabel("影像張數"); ax[1].legend(fontsize=9)
save(fig, "bfactor")
