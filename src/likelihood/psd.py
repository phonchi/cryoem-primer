"""週期圖：單張不可靠，多張平均才行；視窗會造成洩漏。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _tools import color, freq, ice_psd

rng = np.random.default_rng(1)
Lbig, L, n = 192, 48, 400
S_big = ice_psd(Lbig, white=0.02, low=60.0, k0=0.02, p=2)                 # 低頻很強、下降很快
S_true = S_big[::Lbig // L, ::Lbig // L]                 # 同一個功率譜在 48×48 頻率網格上的值
patch = np.concatenate([color(rng, S_big, 1)[:, :L, :L] for _ in range(n)])   # 從大畫面裁下來，邊界不週期

def periodogram(x, window=None):
    w = np.ones((L, L)) if window is None else window
    return np.abs(np.fft.fft2(x * w)) ** 2 / (w ** 2).sum()

hann = np.outer(np.hanning(L + 1)[:L], np.hanning(L + 1)[:L])
P_box, P_hann = periodogram(patch), periodogram(patch, hann)
# hide
kx, ky = freq(L); k = np.hypot(kx, ky); b = np.arange(2, 24) / L
mask = [np.abs(k - c) < .5 / L for c in b]; ring = lambda Z: np.array([Z[..., m].mean() for m in mask])
z = P_box[:, 5, 9]
print(f"單一頻率、單張的 標準差/平均 = {z.std() / z.mean():.2f}；平均 400 張後 = {P_box.reshape(20, 20, L, L).mean(1)[:, 5, 9].std() / z.mean() * np.sqrt(20 / 400):.3f}")
hi = 5
r = dict(cv=z.std() / z.mean(), box=ring(P_box)[hi] / ring(S_true)[hi], hann=ring(P_hann)[hi] / ring(S_true)[hi], khi=b[hi])
# 直接用自共變異數預測方框視窗的偏差：期望週期圖 = Σ (1-|m|/L)(1-|m'|/L) c(m) e^{-2πikm}
c = np.real(np.fft.ifft2(S_big)); m1 = np.arange(-L + 1, L); tri = 1 - np.abs(m1) / L
C = c[np.ix_(m1, m1)] * np.outer(tri, tri); E = np.exp(-2j * np.pi * np.outer(np.fft.fftfreq(L), m1)); pred = np.real(E @ C @ E.T)
r["pred"] = ring(pred)[hi] / ring(S_true)[hi]
print(f"中頻（{r['khi']:.2f} 週期／像素）估計/真值：方框 {r['box']:.2f}（公式 {r['pred']:.2f}），Hann {r['hann']:.2f}")
value(**r)
fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
ax[0].semilogy(kx[0, 1:24], P_box[0, 5, 1:24], ".-", color=GRAY, lw=1, label="一張"); ax[0].semilogy(kx[0, 1:24], P_box[:, 5, 1:24].mean(0), color=BLUE, label="400 張平均")
ax[0].set_title("沿一條頻率線的週期圖"); ax[0].legend(fontsize=9); ax[0].set_xlabel("頻率（週期／像素）")
t = np.linspace(0, 6, 100); ax[1].hist(z / z.mean(), 30, density=True, color=BLUE, alpha=.6); ax[1].plot(t, np.exp(-t), color=ORANGE, label="指數分布"); ax[1].legend(fontsize=9)
ax[1].set_title("單一頻率的週期圖／平均"); ax[1].set_xlabel("比值")
ax[2].semilogy(b, ring(S_true), color="k", lw=1.2, label="真值"); ax[2].semilogy(b, ring(P_box), color=ORANGE, label="直接裁切"); ax[2].semilogy(b, ring(pred), ":", color=GREEN, label="直接裁切的理論期望"); ax[2].semilogy(b, ring(P_hann), color=BLUE, label="Hann 視窗")
ax[2].set_title("視窗造成的偏差"); ax[2].set_xlabel("頻率（週期／像素）"); ax[2].legend(fontsize=8.5)
save(fig, "psd")
# show
