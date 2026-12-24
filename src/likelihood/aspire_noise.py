"""ASPIRE 的雜訊估計與白化，和自己寫的週期圖對照。"""
import logging
import numpy as np
logging.disable(logging.WARNING)
from aspire.noise import AnisotropicNoiseEstimator, WhiteNoiseEstimator
from aspire.source import ArrayImageSource
from aspire.utils import grid_2d
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _tools import color, freq, ice_psd, view

rng = np.random.default_rng(3)
L, n = 48, 1000
S = ice_psd(L)
x = 0.35 * view(L, rng.uniform(0, 2 * np.pi, n)); eps = color(rng, S, n)
src = ArrayImageSource((x + eps).astype(np.float32), pixel_size=3.0)

est = AnisotropicNoiseEstimator(src)                       # 只看內切圓以外的四個角落
P_asp = np.fft.ifftshift(est.filter.evaluate_grid(L)).T        # 這個版本回傳的陣列和影像的列、行相反
mask = grid_2d(L, indexing="yx")["r"] >= 1                 # 自己寫一次：角落遮罩 → 週期圖 → 平均
y = src.images[:].asnumpy()
P_own = (np.abs(np.fft.fft2(y * mask)) ** 2).mean(0) / mask.sum(); P_own[0, 0] -= (y * mask).sum((1, 2)).mean() ** 2 / mask.sum() ** 2
print(f"自寫與 ASPIRE 的最大相對差 {np.max(np.abs(P_own / P_asp - 1)[1:, 1:]):.1e}")
white = src.whiten(est)                                    # 影像與 CTF 會一起乘上 1/σ(k)
z = white.images[:].asnumpy()
print(f"白化前 WhiteNoiseEstimator：{WhiteNoiseEstimator(src).estimate():.3f}，真值 {S.mean():.3f}；白化後：{WhiteNoiseEstimator(white).estimate():.3f}")
# hide
from aspire.operators import ArrayFilter
Sa = 1 + 10 * np.exp(-freq(L)[0] ** 2 / .005) * np.ones((L, L)); sa = ArrayImageSource(color(np.random.default_rng(0), Sa, 500).astype(np.float32), pixel_size=3.0); ea = AnisotropicNoiseEstimator(sa)
flat = lambda f: (lambda P: P[1:, 1:].std() / P[1:, 1:].mean())((np.abs(np.fft.fft2(sa.whiten(f).images[:].asnumpy())) ** 2).mean(0) / L ** 2)
print(f"各向異性雜訊，白化後功率譜的 標準差/平均：直接用 {flat(ea):.2f}，先轉置 {flat(ArrayFilter(ea.filter.xfer_fn_array.T)):.2f}")
P_full = (np.abs(np.fft.fft2(y - y.mean((1, 2), keepdims=True))) ** 2).mean(0) / L ** 2
kx, ky = freq(L); k = np.hypot(kx, ky); b = np.arange(1, 24) / L; ms = [np.abs(k - c) < .5 / L for c in b]; ring = lambda Z: np.array([Z[m].mean() for m in ms])
W = lambda P: ring((np.abs(np.fft.fft2(eps)) ** 2).mean(0) / L ** 2 / P)      # 真正的雜訊白化後剩下的功率譜，應該是 1
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
ax[0].semilogy(b, ring(S), color="k", lw=1.2, label="真值"); ax[0].semilogy(b, ring(P_full), color=ORANGE, label="整張影像（含粒子）")
ax[0].semilogy(b, ring(P_own), color=GREEN, label="四個角落，自寫"); ax[0].semilogy(b, ring(P_asp), "--", color=BLUE, label="四個角落，ASPIRE"); ax[0].legend(fontsize=9); ax[0].set_ylabel("功率譜")
ax[1].axhline(1, color="k", lw=1); ax[1].plot(b, W(P_full), color=ORANGE, label="整張影像"); ax[1].plot(b, W(P_asp), color=BLUE, label="四個角落"); ax[1].set_ylabel("白化後的雜訊功率"); ax[1].legend(fontsize=9); ax[1].set_ylim(0, 1.6)
for a in ax: a.set_xlabel("頻率（週期／像素）")
save(fig, "aspire_noise")
wf, wa = W(P_full), W(P_asp); print("白化後的雜訊功率，低頻到高頻：整張", np.round(wf[[0, 2, 5, 10, 20]], 2), " 角落", np.round(wa[[0, 2, 5, 10, 20]], 2))
value(an_bad=flat(ea), an_ok=flat(ArrayFilter(ea.filter.xfer_fn_array.T)), diff=np.max(np.abs(P_own / P_asp - 1)[1:, 1:]), wn=WhiteNoiseEstimator(src).estimate(), true=S.mean(), wnw=WhiteNoiseEstimator(white).estimate(), full_min=wf.min(), corner0=wa[0], corner_lo=wa[2:].min(), corner_hi=wa[2:].max(), frac=mask.mean())
# show
