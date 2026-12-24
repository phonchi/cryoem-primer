"""條件隨機場的平均場更新：小格子和窮舉比，大影像看效果。"""
import itertools
import numpy as np
from scipy.ndimage import gaussian_filter
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY

def mean_field(U, W, iters=200):
    """U: (n, 2) 單點能量；W: (n, n) 兩點標籤不同時的懲罰。逐點更新 q。"""
    n = len(U); q = np.exp(-U); q /= q.sum(1, keepdims=True); F = []
    for _ in range(iters):
        for i in range(n):
            e = U[i] + W[i] @ (1 - q)                    # 標籤 l 的期望能量：Σ_j w_ij (1 - q_j(l))
            z = np.exp(-(e - e.min())); q[i] = z / z.sum()
        F.append(np.sum(q * U) + .5 * np.sum(W * (1 - q @ q.T)) + np.sum(q * np.log(q)))       # 自由能，= KL − log Z
    return q, np.array(F)

# hide
rng = np.random.default_rng(6); g = np.array([(i, j) for i in range(3) for j in range(3)]); d = np.linalg.norm(g[:, None] - g[None], axis=2)
lab = np.array(list(itertools.product([0, 1], repeat=9))); rows = []
for w in (.05, .1, .2, .4, .8):
    W = w * np.exp(-d ** 2 / 2) * (d > 0); err = []; gap = []
    for _ in range(40):
        U = np.c_[np.zeros(9), rng.normal(scale=1.5, size=9)]; E = (lab * U[:, 1]).sum(1) + .5 * np.einsum("ni,ij,nj->n", lab, W, 1 - lab) + .5 * np.einsum("ni,ij,nj->n", 1 - lab, W, lab)
        p = np.exp(-(E - E.min())); Z = p.sum(); p /= Z; q, F = mean_field(U, W); err.append(np.abs(q[:, 1] - p @ lab).max()); gap.append(F[-1] + np.log(Z) - E.min()); assert np.all(np.diff(F) < 1e-9)
    rows.append((w, np.mean(err), np.max(err), np.mean(gap)))
print("3×3 格子，和 512 種標記的窮舉結果比較\n 耦合 w   邊際機率誤差（平均）  （最大）   KL(q‖p)"); [print(f"{a:6.2f}{b:16.3f}{c:14.3f}{e:12.4f}") for a, b, c, e in rows]
L = 192; X, Y = np.meshgrid(np.arange(L), np.arange(L)); truth = np.zeros((L, L), bool); cs = [(x + rng.integers(-5, 6), y + rng.integers(-5, 6)) for x in range(24, L, 36) for y in range(24, L, 36)]
for i, (x, y) in enumerate(cs): truth |= (X - x) ** 2 + (Y - y) ** 2 < (10 if i % 5 else 5) ** 2
logit = 1.6 * (truth * 2 - 1) - .6 + gaussian_filter(rng.normal(size=(L, L)), .8) * 6.5; U = -logit; dice = lambda h: 2 * (h & truth).sum() / (h.sum() + truth.sum()); s = 2.0
def crf_image(w, iters=15):                              # 高斯耦合的加總是一次濾波；平行更新
    q = 1 / (1 + np.exp(-logit))
    for _ in range(iters): nb = lambda a: (gaussian_filter(a, s, mode="constant") - a / (2 * np.pi * s * s)) * 2 * np.pi * s * s; q = 1 / (1 + np.exp(np.clip(U + w * (nb(1 - q) - nb(q)), -40, 40)))
    return q > .5
ws = np.array([0, .02, .05, .1, .15, .2, .3, .5, .8]); H = [crf_image(w) for w in ws]; Dw = np.array([dice(h) for h in H]); small = np.zeros_like(truth)
for i, (x, y) in enumerate(cs): small |= (i % 5 == 0) & ((X - x) ** 2 + (Y - y) ** 2 < 25)
rs = np.array([(h & small).sum() / small.sum() for h in H]); b = Dw.argmax()
print(f"合成分割：逐點判斷 Dice {Dw[0]:.2f}；w = {ws[b]:.2f} 時最高 {Dw[b]:.2f}；w = {ws[-1]:.1f} 時 {Dw[-1]:.2f}，小物件的像素只留下 {rs[-1]:.0%}")
fig, ax = plt.subplots(1, 5, figsize=(12.4, 2.8), width_ratios=[1, 1, 1, 1, 1.35])
for a, m, t in zip(ax, [truth, H[0], H[b], H[-1]], ["真實標記", f"逐點判斷，Dice {Dw[0]:.2f}", f"CRF，w = {ws[b]:.2f}，Dice {Dw[b]:.2f}", f"w = {ws[-1]:.1f}，Dice {Dw[-1]:.2f}"]): show(a, m, ""); a.set_title(t, fontsize=10.5)
ax[4].plot(ws, Dw, "o-", color=BLUE, label="Dice"); ax[4].plot(ws, rs, "s-", color=ORANGE, label="小物件留下的比例"); ax[4].set_xlabel("耦合強度 w"); ax[4].legend(fontsize=8.5); ax[4].set_ylim(0, 1)
save(fig, "crf"); value(D0=Dw[0], Db=Dw[b], wb=ws[b], De=Dw[-1], se=rs[-1], sb=rs[b], s0=rs[0], e1=rows[1][1], e8=rows[-1][1], m8=rows[-1][2])
