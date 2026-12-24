"""粒子數與解析度：由 ln n 對 1/d² 的斜率估 B-factor。"""
import numpy as np
from _spa import random_rotations, volume
from _ops import disc, freq, fsc, ft2, images, molecule, solve
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY

rng = np.random.default_rng(7)
L, pixel, N = 32, 3.0, 3200; widths = 0.55
c, w, a = molecule(); mol = (c, 0 * w + widths, a); R = random_rotations(N, rng); KX, KY = freq(L); s2 = (KX ** 2 + KY ** 2) / (L * pixel) ** 2
X = ft2(images(R, L, mol)) * disc(L); sig = np.sqrt(np.mean(abs(X) ** 2) / 0.05); E = ft2(rng.normal(scale=sig, size=X.shape))

def resolution(Y, R):
    """兩張半圖的 FSC 第一次低於 0.143 的頻率（線性內插，單位 1/Å）。"""
    F = fsc(*[solve(Y[j::2], R[j::2], lam=.02 * L * len(Y), iters=10) for j in (0, 1)]); j = np.nonzero(F[1:] < .143)[0]
    if not len(j): return np.nan
    j = j[0] + 1; return (j - 1 + (F[j - 1] - .143) / (F[j - 1] - F[j])) / (L * pixel)

ns = np.array([200, 400, 800, 1600, 3200]); out = {}
for B in (0, 400, 800):                                                  # 每張影像的振幅乘上 exp(-B s²/4)
    Y = X * np.exp(-B * s2 / 4) + E
    out[B] = np.array([resolution(Y[:n], R[:n]) for n in ns])
def bfactor(d_inv, n):
    """兩種斜率：直接用 ln n；先扣掉 ln k（高頻球殼較大，需要的張數與 k 成正比）。"""
    g = np.isfinite(d_inv); d_inv, n = d_inv[g], n[g]                    # 已經到取樣極限的點不用
    return [2 * np.polyfit(d_inv ** 2, v, 1)[0] for v in (np.log(n), np.log(n) - np.log(d_inv))]

# hide
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.3)); fit = {}; own = 8 * np.pi ** 2 * (widths * pixel) ** 2       # 假分子的高斯球本身的 B
for B, col in zip(out, (GREEN, BLUE, ORANGE)):
    fit[B] = bfactor(out[B], ns); g = np.isfinite(out[B]); p = np.polyfit(out[B][g] ** 2, np.log(ns[g]), 1); t = np.array([np.nanmin(out[B]), np.nanmax(out[B])]) ** 2
    ax[0].plot(out[B] ** 2 * 1000, np.log(ns), "o", color=col, label=f"影像的 B = {B} Å²"); ax[0].plot(t * 1000, np.polyval(p, t), color=col); ax[1].semilogx(ns, 1 / out[B], "o-", color=col)
ax[0].set_xlabel("1/d²（10⁻³ Å⁻²）"); ax[0].set_ylabel("ln n"); ax[0].legend(fontsize=9); ax[1].set_xlabel("影像張數"); ax[1].set_ylabel("解析度 d（Å）")
save(fig, "reslog")
print("影像的 B　應有的總 B　ln n 的斜率　扣掉 ln k 之後"); [print(f"{B:6d}　　{B + own:8.0f}　　{v[0]:8.0f}　　{v[1]:8.0f}") for B, v in fit.items()]
value(own=own, **{f"a{B}": v[0] for B, v in fit.items()}, **{f"b{B}": v[1] for B, v in fit.items()}, **{f"t{B}": B + own for B in fit}, d0=1 / np.nanmax(out[0]), d8=1 / out[800][-1])
