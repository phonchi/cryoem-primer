"""由半圖 FSC 估 SSNR 與 τ²，再檢查它是不是接近最好的正則化。"""
import numpy as np
from _spa import ctf, random_rotations, volume
from _ops import disc, fsc, ft2, ft3, images, molecule, shell_filter, shells, solve
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY, RED

rng = np.random.default_rng(6)
L, n = 32, 1000; mol = molecule(); V = volume(L, *mol); R = random_rotations(n, rng)
H = np.stack([np.fft.fftshift(ctf(L, d)) for d in np.linspace(.8, 2.2, 10)])[np.arange(n) % 10]
Y0 = ft2(images(R, L, mol)) * disc(L); sigma = 1.5 * np.sqrt(np.mean(images(R[:100], L, mol) ** 2))
Y = H * Y0 + ft2(rng.normal(scale=sigma, size=Y0.shape))

half = [solve(Y[j::2], R[j::2], H[j::2], 1e-3 * L, iters=60) for j in (0, 1)]   # 兩半各自重建，幾乎不收縮
F = np.clip(fsc(*half), 1e-3, 0.999)
ssnr = 2 * F / (1 - F)                                                     # 全部資料的 SSNR
k = np.maximum(np.arange(L // 2), 0.5)
D = L * np.array([np.sum(np.mean(H[:, shells(L)[L // 2] == s] ** 2, 1)) for s in range(L // 2)]) / (2 * k)
tau2 = ssnr * sigma ** 2 / D                                               # 訊號功率

# hide
s = shells(L).ravel(); cnt = np.bincount(s)[:16]; true = np.bincount(s, abs(ft3(V)).ravel() ** 2)[:16] / cnt
T = shell_filter(V, np.ones(16)); err = lambda U: np.linalg.norm(U - T) / np.linalg.norm(T)
scale = np.array([.03, .1, .3, 1, 3, 10, 30]); e = [err(solve(Y, R, H, a * sigma ** 2 / tau2, 20)) for a in scale]
et = err(solve(Y, R, H, sigma ** 2 / true)); e0 = err(solve(Y, R, H, 1e-3 * L, iters=60))
lam = sigma ** 2 / true; flat = [err(solve(Y, R, H, c, 20)) for c in np.geomspace(10, 1000, 5)]
fig, ax = plt.subplots(1, 3, figsize=(11.2, 3.3)); x = np.arange(1, 16)
ax[0].plot(x, F[1:], color=BLUE, label="兩張半圖的 FSC"); ax[0].plot(x, (true * D / 2 / sigma ** 2 / (1 + true * D / 2 / sigma ** 2))[1:], "--", color=ORANGE, label="公式 SSNR/(1+SSNR)")
ax[0].plot(x, fsc(solve(Y, R, H, 1e-3 * L, iters=60), V)[1:] ** 2, ":", color=GREEN, label="全部資料與真值的 FSC²"); ax[0].plot(x, (2 * F / (1 + F))[1:], color=GREEN, lw=1, label="2F/(1+F)")
ax[0].set_xlabel("頻率殼層"); ax[0].legend(fontsize=8); ax[0].set_ylim(-.05, 1.05)
ax[1].semilogy(x, true[1:], color=ORANGE, label="真的訊號功率"); ax[1].semilogy(x, tau2[1:], "o", ms=4, color=BLUE, label="由 FSC 估的 τ²"); ax[1].semilogy(x, (sigma ** 2 / D)[1:], ":", color=GRAY, label="雜訊功率 σ²/D"); ax[1].legend(fontsize=8); ax[1].set_xlabel("頻率殼層")
ax[2].semilogx(scale, e, "o-", color=BLUE, label="σ²/τ² 乘上一個倍數"); ax[2].axhline(et, color=ORANGE, ls="--", label="用真的 τ²"); ax[2].axhline(min(flat), color=GREEN, ls=":", label="每個頻率同一個常數（最好的）")
ax[2].set_xlabel("倍數"); ax[2].set_ylabel("相對誤差"); ax[2].legend(fontsize=8); ax[2].set_ylim(.95 * min(e), .68)
save(fig, "ssnr")
print("殼　　FSC　　SSNR　 τ²/真值")
for j in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14): print(f"{j:2d}　{F[j]:6.3f}　{ssnr[j]:7.2f}　{tau2[j] / true[j]:5.2f}")
print(f"相對誤差：不收縮 {e0:.2f}　常數 {min(flat):.2f}　FSC 估的 τ² {e[3]:.2f}　真的 τ² {et:.2f}")
value(e0=e0, eflat=min(flat), efsc=e[3], etrue=et, best=scale[int(np.argmin(e))], emin=min(e))
