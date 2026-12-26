"""先去雜訊再平均，和直接平均比較：分半 FRC、對真值的 FRC、修正振幅之後的誤差。"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, PURPLE, RED, GRAY
from _den import views, atoms, frc, rings

def wiener(S, s2):
    """逐頻率的 Wiener 濾波；S 是訊號功率譜（這裡直接給真值，對它最有利）。"""
    return lambda y: np.fft.ifft2(np.fft.fft2(y) * S / (S + s2)).real

def posterior_mean(train, s2):
    """把一批模擬的乾淨影像當成常態先驗，去雜訊＝後驗平均 μ + C(C+σ²I)⁻¹(y−μ)。"""
    t = train.reshape(len(train), -1); mu = t.mean(0)
    l, U = np.linalg.eigh(np.cov(t.T)); U, l = U[:, -400:], l[-400:]
    return lambda y: (mu + ((y.reshape(len(y), -1) - mu) @ U * (l / (l + s2))) @ U.T).reshape(y.shape)

def rescale(m, x):
    """逐環乘上最好的倍率（由真值決定）。這是任何振幅校正能做到的上限。"""
    s = rings(x.shape[-1]).ravel(); M, X = np.fft.fft2(m), np.fft.fft2(x)
    b = np.bincount(s, (X * M.conj()).real.ravel()) / np.bincount(s, (abs(M) ** 2).ravel())
    return np.fft.ifft2(M * b[s].reshape(M.shape)).real

# hide
import warnings
from skimage.restoration import denoise_wavelet
rng = np.random.default_rng(7); L, n, snr, V = 48, 2000, .1, 8; s2 = 1 / snr
X = views(V, rng); S = np.mean(abs(np.fft.fft2(views(600, rng))) ** 2, 0) / L ** 2
sh = rings(L).ravel(); S = (np.bincount(sh, S.ravel()) / np.bincount(sh))[sh].reshape(L, L)      # 只跟頻率大小有關
other = np.concatenate([views(700, rng, mol=atoms(70, 11, seed=q)) for q in (11, 12, 13)])     # 三個別的分子
def wav(y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.array([denoise_wavelet(i, sigma=s2 ** .5, wavelet="sym4", method="BayesShrink", mode="soft", wavelet_levels=3, rescale_sigma=False) for i in y])
arms = {"直接平均": lambda y: y, "逐張 Wiener": wiener(S, s2), "逐張小波軟門檻": wav, "逐張後驗平均（別的分子當先驗）": posterior_mean(other, s2)}
cols = [GRAY, BLUE, ORANGE, RED]; names = list(arms)
half, true, gain, err0, err1 = (np.zeros((4, V, L // 2)) if i < 3 else np.zeros((4, V)) for i in range(5)); pics = []
ring = lambda v: np.bincount(sh, v.ravel())[: L // 2]
for v, x in enumerate(X):
    y = x + s2 ** .5 * rng.normal(size=(n, L, L))
    for a, f in enumerate(arms.values()):
        d = f(y); h1, h2 = d[::2].mean(0), d[1::2].mean(0); m = (h1 + h2) / 2
        half[a, v], true[a, v] = frc(h1, h2), frc(m, x); r = rescale(m, x)
        gain[a, v] = ring((np.fft.fft2(m) * np.fft.fft2(x).conj()).real) / ring(abs(np.fft.fft2(x)) ** 2)
        err0[a, v], err1[a, v] = np.mean((m - x) ** 2), np.mean((r - x) ** 2)
        if v == 1: pics.append(r)
q = np.arange(L // 2) / L
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
for a in range(4):
    for i, M in enumerate((half, true, gain)):
        ax[i].plot(q[1:], M[a].mean(0)[1:], color=cols[a], lw=4.5 if a == 0 and i < 2 else 2, alpha=.6 if a == 0 else 1, label=names[a])
for a, t in zip(ax, ("兩半平均影像的 FRC", "平均影像對真值的 FRC", "平均影像的振幅 ÷ 真值")):
    a.set_title(t); a.set_xlabel("頻率（1／像素）"); a.axhline(0, color="#c9d1dc", lw=1); a.set_ylim(-.1, 1.15)
ax[0].axhline(.143, color="#c9d1dc", lw=1, ls="--"); ax[1].axhline(.5, color="#c9d1dc", lw=1, ls="--"); ax[2].legend(*ax[0].get_legend_handles_labels(), fontsize=8.5, loc="center right", bbox_to_anchor=(1.02, .6))
save(fig, "average")
fig, ax = plt.subplots(1, 5, figsize=(11, 2.8)); vm = dict(vmin=X[1].min(), vmax=X[1].max())
show(ax[0], X[1], "真值", **vm)
for a in range(4): show(ax[a + 1], pics[a], ["直接平均", "逐張 Wiener", "逐張小波", "別的分子當先驗"][a], **vm)
save(fig, "average-img")
print(f"SNR = {snr}，每個方向 {n} 張，{V} 個方向的平均\n{'':22s}  未修正誤差  修正振幅後  ")
for a in range(4): print(f"{names[a]:16s} {err0[a].mean():10.4f} {err1[a].mean():10.4f}")
c = lambda M, t: q[1 + np.argmax(M.mean(0)[1:] < t)] if np.any(M.mean(0)[1:] < t) else q[-1]
for a, k in enumerate(("raw", "wie", "wav", "pri")):
    print(f"{names[a]:16s} 分半 FRC=0.143 在 {c(half[a], .143):.3f}，對真值 FRC=0.5 在 {c(true[a], .5):.3f}")
    value(**{f"{k}_e0": err0[a].mean(), f"{k}_e1": err1[a].mean(), f"{k}_h": c(half[a], .143), f"{k}_t": c(true[a], .5),
             f"{k}_h30": half[a].mean(0)[14], f"{k}_t30": true[a].mean(0)[14]})
value(f30=q[14], dmax=np.abs(half[0] - half[1])[:, 1:].max())
