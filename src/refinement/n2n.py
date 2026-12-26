"""從成對的半圖學去雜訊：一個線性的 noise2noise 去雜訊器。"""
import numpy as np
from _spa import random_rotations, volume
from _ops import disc, fsc, ft2, images, molecule, shell_filter, solve
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY

rng = np.random.default_rng(8); L, n = 32, 240

def pair(seed, snr=0.3):
    """一個分子的兩張獨立半圖與真值。"""
    mol = molecule(seed=seed); R = random_rotations(n, rng); y = images(R, L, mol); s = np.sqrt(y.var() / snr); Y = ft2(y + rng.normal(scale=s, size=y.shape)) * disc(L)
    return [solve(Y[j::2], R[j::2], lam=2.0 * L, iters=20) for j in (0, 1)] + [shell_filter(volume(L, *mol), np.ones(16))]

def features(m, p=2):
    """每個體素周圍 5³ 的值，再加上局部能量開根號（一個簡單的非線性特徵）。"""
    f = [np.roll(m, (a, b, c), (0, 1, 2)) for a in range(-p, p + 1) for b in range(-p, p + 1) for c in range(-p, p + 1)]
    e = sum(g ** 2 for g in f) ** .5; f = np.stack([g.ravel() for g in f], 1); e = e.ravel()[:, None] / f.std() / f.shape[1] ** .5
    return np.concatenate([f, f * np.minimum(e, 3)], 1)

train = [pair(s) for s in range(20, 28)]                                 # 8 個訓練分子
AtA, Atb = 0, 0
for h1, h2, _ in train:                                                  # 目標是另一張半圖，不用真值
    for a, b in ((h1, h2), (h2, h1)): f = features(a); AtA = AtA + f.T @ f; Atb = Atb + f.T @ b.ravel()
coef = np.linalg.solve(AtA + 1e-3 * np.trace(AtA) / len(AtA) * np.eye(len(AtA)), Atb)
denoise = lambda m: (features(m) @ coef).reshape(m.shape)

# hide
res = []; keep = None
for s in (7, 41, 42, 43):                                                # 沒看過的分子
    h1, h2, T = pair(s); F = np.clip(fsc(h1, h2), 0, 1); w = shell_filter(h1, F); d = denoise(h1); e = lambda u: np.linalg.norm(u - T) / np.linalg.norm(T); res.append((e(h1), e(w), e(d)))
    if keep is None: keep = (T, h1, w, d, fsc(h1, T), fsc(d, T), fsc(denoise(h1), denoise(h2)), F)
T, h1, w, d, f1, f2, f3, F = keep; fig, ax = plt.subplots(1, 5, figsize=(12.6, 2.8), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.5]})
for a, u, t in zip(ax, (T, h1, w, d), ("真值", f"半圖，誤差 {res[0][0]:.2f}", f"Wiener，誤差 {res[0][1]:.2f}", f"學到的，誤差 {res[0][2]:.2f}")): show(a, u[16], t, vmin=-.2 * T.max(), vmax=T[16].max())
x = np.arange(1, 16); ax[4].plot(x, F[1:], color=GRAY, label="兩張半圖之間"); ax[4].plot(x, f3[1:], color=ORANGE, label="去雜訊後，兩半之間"); ax[4].plot(x, np.clip(f2[1:], 0, 1) ** 2, "--", color=BLUE, label="去雜訊後，與真值的 FSC²"); ax[4].plot(x, np.clip(f1[1:], 0, 1) ** 2, ":", color=GREEN, label="去雜訊前，與真值的 FSC²"); ax[4].legend(fontsize=8); ax[4].set_xlabel("頻率殼層"); ax[4].set_ylim(-.1, 1.05)
save(fig, "n2n")
r = np.mean(res, 0); print("四個沒看過的分子，平均相對誤差　半圖 %.2f　Wiener %.2f　學到的 %.2f" % tuple(r)); print("第 10 殼：去雜訊後兩半之間的 FSC %.2f，與真值的 FSC² %.2f，去雜訊前的半圖 FSC %.2f" % (f3[10], max(f2[10], 0) ** 2, F[10]))
value(raw=r[0], wiener=r[1], learned=r[2], half10=f3[10], true10=max(f2[10], 0) ** 2, before10=F[10])
