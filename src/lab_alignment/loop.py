"""小型 RE2DC 迴圈，和 k-means 式、ML2D 式的作法比較"""
import numpy as np
from sklearn.metrics import homogeneity_completeness_v_measure as hcv
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY
from _align import data, em2d, small_re2dc
from _knn import knn_sup, merge

sizes = [200] * 4 + [25] * 8; K = len(sizes)                         # 4 個大類、8 個小類，張數差 8 倍
dynamic = lambda F, tau: merge(knn_sup(F, tau))

def small_found(z, lab):
    """有幾個小類找到自己的群：某群過半數是它，而且收了它一半以上的影像。"""
    ok = 0
    for k in range(4, K):
        c = lab[(z == k) & (lab >= 0)]
        if len(c): g = np.bincount(c).argmax(); ok += (c == g).sum() * 2 >= sizes[k] and (z[lab == g] == k).mean() > .5
    return ok

print(" SNR  方法           同質性  完整性  V-measure  採用比例  找到的小類（共 8）"); keepsake = None
for snr in (1.0, 0.5, 0.2):
    res = {"k-means 式": [], "ML2D 式": [], "RE2DC 式": []}
    for seed in (0, 1):
        Y, clean, z, sig = data(sizes, snr, seed=seed); log = []
        a, b = (em2d(Y, K, sig, soft=s, iters=25, starts=3, seed=seed)[0] for s in (False, True)); c = small_re2dc(Y, sig, dynamic, log=log)[0]
        for n, lab in zip(res, (a, b, c)): res[n].append([*hcv(z, lab), (lab >= 0).mean(), small_found(z, lab)])
        if keepsake is None: keepsake = (z, log)
    for n, key in zip(res, "kmr"):
        v = np.mean(res[n], 0); print(f"{snr:4}  {n:<12}{v[0]:8.2f}{v[1]:8.2f}{v[2]:10.2f}{v[3]:10.2f}{v[4]:10.1f}")
        value(**{f"{key}{q}{str(snr).replace('.', '')}": x for q, x in zip(("h", "c", "v", "y", "s"), v)})
z, log = keepsake; print("\nRE2DC 式逐輪（SNR 1，第一份資料）")
for t, tau, lab, X, avg in log: print(f"第 {t + 1} 輪：τ = {tau}，{lab.max() + 1} 群，採用 {(lab >= 0).mean():.2f}，V-measure {hcv(z, lab)[2]:.2f}")
# hide
fig, ax = plt.subplots(2, 10, figsize=(11, 2.7))
for r, j in ((0, 0), (1, len(log) - 1)):
    t, tau, lab, X, avg = log[j]
    for q in range(10):
        if q < len(avg): show(ax[r, q], avg[q], f"{(lab == q).sum()} 張")
        else: ax[r, q].axis("off")
    ax[r, 0].set_ylabel(f"第 {t + 1} 輪")
save(fig, "loop")
