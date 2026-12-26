"""Fourier 內插：核、過取樣與實空間校正，對照精確的 NUFFT。"""
import numpy as np
from _spa import random_rotations, volume
from _ops import A, disc, freq, molecule
from _lab import plt, save, value, BLUE, ORANGE, GREEN, PURPLE, GRAY

def kernel(name, w, os):
    """回傳核函數 φ(u)，u 以格點為單位，支撐 |u| < w/2。"""
    if name == "nn":
        return lambda u: (abs(u) <= 0.5).astype(float)
    if name == "linear":
        return lambda u: np.maximum(1 - abs(u), 0)
    b = np.pi * np.sqrt((w / os) ** 2 * (os - 0.5) ** 2 - 0.8)                 # Kaiser–Bessel
    return lambda u: np.i0(b * np.sqrt(np.maximum(1 - (2 * u / w) ** 2, 0))) * (abs(u) < w / 2)

def slice_interp(V, R, phi, w, os, correct=True):
    """補零 → FFT → 在切片位置用 φ 內插；correct 時先除掉 φ 的轉換。"""
    L = len(V); P = int(os * L); x = np.arange(L) - L // 2
    u = np.linspace(-w / 2, w / 2, 2001); g = np.array([np.trapezoid(phi(u) * np.cos(2 * np.pi * u * t / P), u) for t in x])
    if correct:
        V = V / (g[:, None, None] * g[None, :, None] * g[None, None, :])
    pad = np.zeros((P,) * 3); a = P // 2 - L // 2; pad[a:a + L, a:a + L, a:a + L] = V
    F = np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(pad)))
    KX, KY = freq(L); q = os * (KX[None, ..., None] * R[:, None, None, 0] + KY[None, ..., None] * R[:, None, None, 1])
    q = q[..., ::-1].reshape(-1, 3)                                            # z, y, x
    base = np.floor(q - w / 2).astype(int) + 1; out = np.zeros(len(q), complex)
    for o in np.ndindex(*(w,) * 3):
        j = base + np.array(o); d = q - j
        out += phi(d[:, 0]) * phi(d[:, 1]) * phi(d[:, 2]) * F[tuple((j + P // 2).T % P)]
    return out.reshape(len(R), L, L) / L

# hide
rng = np.random.default_rng(3)
L = 32; V = volume(L, *molecule()); R = random_rotations(12, rng); m = disc(L) > 0; ref = A(V, R)[:, m]
# 有雜訊的密度圖填滿整個方格，內插最吃力
N = rng.normal(size=V.shape) * (sum(a ** 2 for a in np.meshgrid(*[np.arange(L) - L // 2] * 3, indexing="ij")) < (L / 2) ** 2); refn = A(N, R)[:, m]
cases = [("最近鄰", "nn", 1), ("線性", "linear", 2), ("Kaiser–Bessel 寬 4", "kb", 4), ("Kaiser–Bessel 寬 6", "kb", 6)]
res = {}
for t, nme, w in cases:
    for os in (1, 1.5, 2, 3):
        if nme == "kb" and os == 1: continue
        phi = kernel(nme, w, os); e = lambda a, b: np.linalg.norm(a[:, m] - b) / np.linalg.norm(b)
        res[t, os] = (e(slice_interp(V, R, phi, w, os), ref), e(slice_interp(N, R, phi, w, os), refn), e(slice_interp(N, R, phi, w, os, False), refn))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
for (t, _, w), c in zip(cases, (GRAY, ORANGE, GREEN, BLUE)):
    o = [k[1] for k in res if k[0] == t]
    ax[1].semilogy(o, [res[t, a][1] for a in o], "o-", color=c, label=t)
    if t in ("最近鄰", "線性"): ax[1].semilogy(o, [res[t, a][2] for a in o], "o:", color=c, alpha=.6, label=t + "，沒有校正")
ax[1].set_xlabel("過取樣倍率"); ax[1].set_ylabel("切片的相對誤差"); ax[1].legend(fontsize=8); ax[1].set_xticks([1, 1.5, 2, 3]); ax[1].set_ylim(1e-10, 2)
x = np.linspace(-1.5, 1.5, 601)
for t, c, p in (("最近鄰", GRAY, 1), ("線性", ORANGE, 2)): ax[0].plot(x, np.sinc(x) ** p, color=c, label=t)
u = np.linspace(-3, 3, 3001); f = kernel("kb", 6, 2)(u); G = np.array([np.trapezoid(f * np.cos(2 * np.pi * u * a), u) for a in x]); ax[0].plot(x, G / G.max(), color=BLUE, label="Kaiser–Bessel 寬 6")
ax[0].axvspan(-.25, .25, color=GREEN, alpha=.12); ax[0].text(0, -.32, "兩倍過取樣時\n物體所在範圍", ha="center", fontsize=9, color=GREEN)
ax[0].set_ylim(-.42, 1.08); ax[0].set_xlabel("x / P"); ax[0].set_ylabel("核的轉換 φ̂"); ax[0].legend(fontsize=8, loc="upper right")
save(fig, "gridding")
print("核　　　　　　　　　倍率　平滑分子　填滿方格的雜訊")
for (t, o), v in res.items(): print(f"{t:<14s} {o:>4}　{v[0]:.1e}　{v[1]:.1e}")
value(nn1=res["最近鄰", 1][1], lin1=res["線性", 1][1], lin2=res["線性", 2][1], lin2n=res["線性", 2][2], kb2=res["Kaiser–Bessel 寬 6", 2][1], kb42=res["Kaiser–Bessel 寬 4", 2][1], ratio=(np.sinc(.75) / np.sinc(.25)) ** 2)
