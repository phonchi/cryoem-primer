"""一疊影像的 SVD：保留幾個方向，誤差剩多少。"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE
from _spa import project, random_rotations

rng = np.random.default_rng(1); L, n = 32, 600
X = project(random_rotations(n, rng), L).reshape(n, -1); X = X - X.mean(0)          # 每列是一張乾淨影像，減去平均
U, s, Vt = np.linalg.svd(X, full_matrices=False)
def truncate(r): return (U[:, :r] * s[:r]) @ Vt[:r]
for r in (5, 20, 60):
    err = np.sum((X - truncate(r)) ** 2); print(f"r = {r:2d}：誤差平方和 {err:.3f}，捨去的奇異值平方和 {np.sum(s[r:] ** 2):.3f}，剩餘比例 {err / np.sum(X ** 2):.2%}")
A = rng.normal(size=(3, 3)); B = rng.normal(size=(4, 4)); M = rng.normal(size=(3, 4)); vec = lambda q: q.reshape(-1, order="F")
print(f"vec(A M Bᵀ) 與 (B ⊗ A) vec(M) 的最大差 {np.abs(vec(A @ M @ B.T) - np.kron(B, A) @ vec(M)).max():.1e}")
# hide
value(e5=np.sum(s[5:] ** 2) / np.sum(s ** 2), e20=np.sum(s[20:] ** 2) / np.sum(s ** 2), e60=np.sum(s[60:] ** 2) / np.sum(s ** 2))
fig, ax = plt.subplots(1, 5, figsize=(12, 2.6), width_ratios=[1.7, 1, 1, 1, 1]); ax[0].semilogy(np.arange(1, 101), s[:100] ** 2 / n, color=BLUE); ax[0].set_xlabel("編號"); ax[0].set_ylabel("樣本特徵值")
v = np.abs(X[0]).max(); show(ax[1], X[0].reshape(L, L), "原影像（減平均）", vmin=-v, vmax=v)
for a, r in zip(ax[2:], (5, 20, 60)): show(a, truncate(r)[0].reshape(L, L), f"r = {r}", vmin=-v, vmax=v)
save(fig, "svd")
# show
