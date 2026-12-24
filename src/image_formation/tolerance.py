"""離焦要估多準，以及相位翻轉損失多少訊號。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GRAY
from _spa import ctf

lam = 0.01969
print("離焦誤差 δ 讓相位差到達 π/4 的大小 d²/(4λ)：", {d: f"{d * d / (4 * lam):.0f} Å" for d in (6, 4, 3, 2)})
L, px = 256, 1.0; f = np.fft.fftfreq(L, px); s = np.hypot(f[None], f[:, None]); ring = np.round(s * L).astype(int)
avg = lambda a: (np.bincount(ring.ravel(), a.ravel()) / np.bincount(ring.ravel()))[: L // 2]
rng = np.random.default_rng(0); dz = rng.uniform(1.0, 2.5, 400)

def signal(err):
    """用錯離焦（標準差 err，單位 Å）校正後，各頻率留下的訊號比例 Σ H·Ĥ / Σ H²。"""
    a = b = 0
    for u in dz:
        H, G = ctf(L, u, px, B=0), ctf(L, u + rng.normal(0, err) / 1e4, px, B=0); a += avg(H * G); b += avg(H * H)
    return a / b

k = np.arange(L // 2) / (L * px); band = lambda d: np.argmin(abs(k - 1 / d)); curves = {}
for err in (50, 114, 300):
    curves[err] = signal(err)
    print(f"離焦誤差標準差 {err:3d} Å：4 Å 處留下 {curves[err][band(4)]:.2f}，3 Å 處留下 {curves[err][band(3)]:.2f}")
H = np.stack([ctf(L, u, px, B=0)[0, 20:120] for u in dz])                     # 不同離焦在許多頻率上的 CTF 值
flip = np.mean(np.abs(H)) ** 2 / np.mean(H ** 2); print(f"相位翻轉與加權合併的 SNR 比 {flip:.3f}，理論 8/π² = {8 / np.pi ** 2:.3f}")
# hide
value(d3=9 / (4 * lam), d4=16 / (4 * lam), flip=flip, s3=curves[114][band(3)], s300=curves[300][band(3)], s50=curves[50][band(3)])
fig, ax = plt.subplots(figsize=(7.2, 3.1))
for (e, c), col in zip(curves.items(), (BLUE, ORANGE, GRAY)):
    ax.plot(k[3:], c[3:], color=col, label=f"{e} Å"); ax.plot(k[3:], np.exp(-(np.pi * lam * e * k[3:] ** 2) ** 2 / 2), "--", color=col, lw=1)
ax.set_xlabel("空間頻率（1/Å）"); ax.set_ylabel("留下的訊號比例"); ax.legend(title="離焦誤差", fontsize=9); ax.set_ylim(-.05, 1.05)
save(fig, "tolerance")
