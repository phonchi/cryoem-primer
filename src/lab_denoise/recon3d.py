"""用 RELION 重建三維密度圖：原始粒子與去雜訊粒子，姿態相同。"""
import warnings
import numpy as np
from skimage.restoration import denoise_wavelet
from _spa import project, random_rotations, volume
from _den import atoms, views
from _star import half_maps
from _lab import plt, save, show, value, GRAY, ORANGE, RED, BLUE

rng = np.random.default_rng(8); L, n, s2 = 48, 1600, 10.0
R = random_rotations(n, rng); x = project(R, L, **atoms()); c = x.std(); x = (x - x.mean()) / c
y = x + s2 ** .5 * rng.normal(size=x.shape)                                   # SNR = 0.1

def wavelet(y):
    return np.array([denoise_wavelet(i, sigma=s2 ** .5, wavelet="sym4", method="BayesShrink", mode="soft", wavelet_levels=3, rescale_sigma=False) for i in y])

def other_prior(y):
    """後驗平均；先驗的平均與共變異數來自三個別的分子的投影。"""
    t = np.concatenate([views(700, rng, mol=atoms(70, 11, seed=q)) for q in (11, 12, 13)]).reshape(2100, -1); mu = t.mean(0)
    l, U = np.linalg.eigh(np.cov(t.T)); l, U = l[-400:], U[:, -400:]
    return (mu + ((y.reshape(n, -1) - mu) @ U * (l / (l + s2))) @ U.T).reshape(y.shape)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    stacks = {"原始粒子": y, "小波去雜訊": wavelet(y), "別的分子當先驗": other_prior(y)}
maps = {k: half_maps(v, R) for k, v in stacks.items()}

# hide
V = volume(L, **atoms()); f = np.fft.fftfreq(L) * L
s = np.rint(np.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + f[None, None] ** 2)).astype(int).ravel()
add = lambda v: np.bincount(s, v.ravel())
def fsc(a, b):
    A, B = np.fft.fftn(a), np.fft.fftn(b); return (add((A * B.conj()).real) / np.sqrt(add(abs(A) ** 2) * add(abs(B) ** 2)))[: L // 2]
def rescale(m):
    M, X = np.fft.fftn(m), np.fft.fftn(V); b = add((X * M.conj()).real) / add(abs(M) ** 2)
    b[L // 2:] = 0; return np.fft.ifftn(M * b[s].reshape(M.shape)).real
fig, ax = plt.subplots(1, 6, figsize=(12.5, 2.9), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.75, 1.75]})
v = dict(vmin=0, vmax=V[L // 2].max()); show(ax[0], V[L // 2], "真值", **v); q = np.arange(L // 2) / L
for i, ((k, ((a, b), ver)), col) in enumerate(zip(maps.items(), (GRAY, ORANGE, RED))):
    m = (a + b) / 2; h, t = fsc(a, b), fsc(m, V); r = rescale(m); show(ax[i + 1], r[L // 2], k, **v)
    ax[4].plot(q[1:], h[1:], color=col, label=k); ax[5].plot(q[1:], t[1:], color=col)
    cut = lambda c, th: float(q[1 + np.argmax(c[1:] < th)]) if np.any(c[1:] < th) else float(q[-1])
    e = np.sum((r - V) ** 2) / np.sum(V ** 2)
    print(f"{k:8s} 分半 FSC=0.143 在 {cut(h, .143):.3f}，對真值 FSC=0.5 在 {cut(t, .5):.3f}（1／像素）；修正振幅後相對誤差 {e:.3f}")
    p = ("raw", "wav", "pri")[i]; value(**{f"{p}_h": cut(h, .143), f"{p}_t": cut(t, .5), f"{p}_e": e, f"{p}_h12": h[12], f"{p}_t12": t[12]})
for a, t in zip(ax[4:], ("兩半密度圖的 FSC", "對真值的 FSC")): a.set_title(t); a.set_ylim(-.1, 1.05); a.axhline(0, color="#c9d1dc", lw=1); a.set_xlabel("頻率（1／像素）")
ax[5].legend(*ax[4].get_legend_handles_labels(), fontsize=8.5, loc="upper right"); save(fig, "recon3d"); print("RELION", ver); value(ver=ver, q12=q[12])
