"""慣性矩對齊：雜訊的影響、公式預測、去雜訊與交互相關的比較"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY, RED
from _align import data, polar, corr, TH, L

g = np.arange(L) - L // 2; X, Z = np.meshgrid(g, g)

def moments(Y, radius):
    """圓形遮罩內、以影像中心為原點的 2×2 二階矩。"""
    m = X ** 2 + Z ** 2 <= radius ** 2; return np.array([[(Y * a * m).sum((1, 2)) for a in (X * X, X * Z)], [(Y * a * m).sum((1, 2)) for a in (X * Z, Z * Z)]]).transpose(2, 0, 1)

def axis(M):
    """第一特徵向量的角度，等於 atan2(2 Mxy, Mxx - Myy) / 2。"""
    return 0.5 * np.arctan2(2 * M[:, 0, 1], M[:, 0, 0] - M[:, 1, 1])

def err(a, b):
    """主軸沒有方向，角度差取 180 度的餘數；回傳中位數（度）。"""
    d = np.rad2deg(a - b); d = d - np.median((d + 90) % 180 - 90); return float(np.median(np.abs((d + 90) % 180 - 90)))

def denoise(Y, r=9):
    """示範用的去雜訊：PCA 留 r 個成分。"""
    m = Y.mean(0); U, s, Vt = np.linalg.svd((Y - m).reshape(len(Y), -1), full_matrices=False); return m + ((U[:, :r] * s[:r]) @ Vt[:r]).reshape(Y.shape)

rows = []; snrs = [30, 10, 3, 1, 0.3, 0.1]
print("  SNR  原圖 R=14  公式預測  原圖 R=10  去雜訊後  對參考圖做交互相關")
for s in snrs:
    Y, clean, z, sig = data([600], s, seed=5); M0 = moments(clean, 14); true = axis(M0)
    lam = np.linalg.eigvalsh(M0); gap = np.mean(lam[:, 1] - lam[:, 0]); pred = np.rad2deg(sig * np.sqrt(np.pi * 14 ** 6 / 24) / gap) * 0.674
    phi = TH[corr(np.fft.rfft(polar(Y), axis=2), np.fft.rfft(polar(clean[:1]), axis=2))[:, 0].argmax(1)]
    ref = TH[corr(np.fft.rfft(polar(clean), axis=2), np.fft.rfft(polar(clean[:1]), axis=2))[:, 0].argmax(1)]
    rows.append([err(axis(moments(Y, 14)), true), pred, err(axis(moments(Y, 10)), axis(moments(clean, 10))), err(axis(moments(denoise(Y), 14)), true), err(phi, ref)])
    print(f"{s:5}" + "".join(f"{v:10.1f}" for v in rows[-1]))
# hide
rows = np.array(rows); value(**{f"{k}{str(s).replace('.', '')}": r[i] for s, r in zip(snrs, rows) for i, k in enumerate(("raw", "pred", "small", "den", "cc"))})
fig, ax = plt.subplots(1, 4, figsize=(12, 3), gridspec_kw=dict(width_ratios=[1, 1, 1, 2.4])); Y, clean, z, sig = data([600], .3, seed=5); D = denoise(Y)
for a, im, t in zip(ax, (clean, Y, D), ("無雜訊", "SNR 0.3", "去雜訊後")):
    show(a, im[3], t); th = axis(moments(im, 14))[3]; r = np.array([-13, 13]); a.plot(16 + r * np.cos(th), 16 + r * np.sin(th), color=RED, lw=1.8)
for i, c, n in ((0, BLUE, "慣性矩，原圖"), (3, GREEN, "慣性矩，去雜訊後"), (4, ORANGE, "交互相關（已知參考圖）")): ax[3].loglog(snrs, np.maximum(rows[:, i], .2), "o-", color=c, label=n)
ax[3].loglog(snrs, rows[:, 1], "--", color=GRAY, label="公式預測（原圖）"); ax[3].axhline(45, color=GRAY, ls=":", lw=1); ax[3].set_xlabel("SNR"); ax[3].set_ylabel("角度誤差中位數（度）"); ax[3].legend(fontsize=8); ax[3].set_ylim(.15, 150)
save(fig, "moi")
