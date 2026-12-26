"""Crowther 條件：N 個等間隔角度能撐到哪個頻率。"""
import finufft
import numpy as np
from _ops import cg
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY

rng = np.random.default_rng(3)
L, D = 64, 40                                                   # 影像邊長與物體直徑（像素）
k = np.arange(L) - L // 2; X, Y = np.meshgrid(k, k)
support = X ** 2 + Y ** 2 < (D / 2) ** 2
f = rng.normal(size=(L, L)) * support                           # 直徑 D 的圓內，每個頻率都有訊號

def reconstruct(N, iters=60):
    """N 條通過原點的直線上有 f 的 Fourier 值；在 support 內求最小平方解。"""
    th = np.pi * np.arange(N) / N
    r = np.arange(-L // 2 + 1, L // 2) * 2 * np.pi / L
    kx, ky = (np.outer(np.cos(th), r)).ravel(), (np.outer(np.sin(th), r)).ravel()
    w = np.abs(np.tile(r, N)) + np.pi / L / N                   # 斜坡權重，讓各頻率的收斂速度相近
    fwd = lambda u: finufft.nufft2d2(ky, kx, u.astype(complex), isign=-1, nthreads=2)
    adj = lambda c: finufft.nufft2d1(ky, kx, w * c, (L, L), isign=1, nthreads=2).real * support
    return cg(lambda u: adj(fwd(u * support)), adj(fwd(f)), iters)

angles = [10, 20, 40, 60]
rec = {N: reconstruct(N) for N in angles}
limit = {N: N * L / (np.pi * D) for N in angles}                # k = N / (πD)，換成頻率殼層

# hide
s = np.rint(np.hypot(X, Y)).astype(int).ravel(); F = lambda u: np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(u))).ravel()
def shell_err(u): return np.sqrt(np.bincount(s, abs(F(u - f)) ** 2)[:L // 2] / np.bincount(s, abs(F(f)) ** 2)[:L // 2])
fig, ax = plt.subplots(1, 4, figsize=(11.4, 3), gridspec_kw={"width_ratios": [1, 1, 1, 1.8]})
lp = lambda u: np.fft.ifft2(np.fft.fft2(u) * np.fft.ifftshift(np.hypot(X, Y) < 12)).real
for a, u, t in zip(ax, (f, rec[10], rec[40]), ("真值（低通到第 12 殼）", "10 個角度", "40 個角度")): show(a, lp(u), t, vmin=-1.2, vmax=1.2)
cross = {}
for N, c in zip(angles, (GRAY, GREEN, ORANGE, BLUE)):
    e = shell_err(rec[N]); ax[3].plot(e, color=c, label=f"{N} 個角度"); 
    if limit[N] < L // 2: ax[3].axvline(limit[N], color=c, ls=":")
    j = np.argmax(e > .3); cross[N] = j if e.max() > .3 else L // 2
ax[3].set_xlabel("頻率殼層"); ax[3].set_ylabel("該殼的相對誤差"); ax[3].legend(fontsize=9, loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=1); ax[3].set_ylim(0, 1.45); ax[3].set_xlim(0, 31)
save(fig, "crowther")
print("角度數　公式的上限（殼）　誤差超過 0.3 的第一殼")
for N in angles: print(f"{N:4d}　　{limit[N]:8.1f}　　　　{cross[N] if cross[N] < L // 2 else '沒有超過'}")
value(**{f"lim{N}": limit[N] for N in angles}, **{f"cross{N}": int(cross[N]) for N in angles})
