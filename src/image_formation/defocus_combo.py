"""單一離焦會留下洞，混合離焦可以互補。"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GRAY
from _spa import ctf

rng = np.random.default_rng(3); L, px, n = 64, 2.0, 600
f = np.fft.fftfreq(L, px); s = np.hypot(f[None], f[:, None]); ring = np.round(s * L * px).astype(int)
X = np.fft.fft2(rng.normal(size=(L, L)), norm="ortho")   # 各頻率功率相同的測試影像
sigma2 = 20.0                                                          # 每張影像的雜訊變異（訊號為 1）

def combine(defocus):
    """已對齊的 n 張影像：Σ H y / (Σ H² + σ²/τ²)，τ² 是訊號功率。"""
    num, den = np.zeros((L, L), complex), np.zeros((L, L))
    for u in defocus:
        H = ctf(L, u, px, B=40)
        Y = H * X + np.fft.fft2(rng.normal(scale=np.sqrt(sigma2), size=(L, L)), norm="ortho")
        num += H * Y; den += H ** 2
    return num / (den + sigma2), den / len(defocus)

avg = lambda a: (np.bincount(ring.ravel(), a.ravel()) / np.bincount(ring.ravel()))[: L // 2]
res = {}
for name, d in [("全部 1.5 µm", np.full(n, 1.5)), ("1.0–2.5 µm 均勻混合", np.linspace(1.0, 2.5, n))]:
    Xh, cover = combine(d); err = avg(abs(Xh - X) ** 2) / avg(abs(X) ** 2); band = slice(5, 28)
    res[name] = (avg(cover), err)
    print(f"{name}：各環平均 H² 最小 {avg(cover)[band].min():.3f}，相對誤差 最大 {err[band].max():.2f}、平均 {err[band].mean():.2f}")
# hide
(a, b) = res.values(); band = slice(5, 28)
value(m1=a[0][band].min(), m2=b[0][band].min(), x1=a[1][band].max(), x2=b[1][band].max(), a1=a[1][band].mean(), a2=b[1][band].mean())
k = np.arange(L // 2) / (L * px); fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
for (nm, (c, e)), col in zip(res.items(), (ORANGE, BLUE)): ax[0].plot(k[2:], c[2:], color=col, label=nm); ax[1].plot(k[2:], e[2:], color=col, label=nm)
ax[0].set_title("平均 $H^2$：每個頻率看到多少"); ax[1].set_title("合併後的相對誤差"); ax[0].set_ylim(0, 1.05); ax[1].set_ylim(0, 1.05)
for a_ in ax: a_.set_xlabel("空間頻率（1/Å）"); a_.legend(fontsize=9)
save(fig, "defocus_combo")
