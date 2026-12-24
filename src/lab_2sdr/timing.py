"""影像邊長變大時，各種降維要多久（白雜訊加低秩訊號）。"""
from time import perf_counter
import numpy as np
from sklearn.utils.extmath import randomized_svd
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _sdr import mpca, second_stage

rng = np.random.default_rng(1); n, r, p0 = 1000, 10, 8
def clock(f):
    t = perf_counter(); f(); return perf_counter() - t
Ls = [32, 48, 64, 96]; T = []
for L in Ls:
    A, B = (np.linalg.qr(rng.normal(size=(L, p0)))[0] for _ in "ab")
    X = A @ (3 * rng.normal(size=(n, p0, p0))) @ B.T + rng.normal(size=(n, L, L)); X = (X - X.mean(0)).astype(np.float32); F = X.reshape(n, -1)
    def dense(): np.linalg.eigh(F.T @ F)                               # d×d 共變異數
    def gram(): w, u = np.linalg.eigh(F @ F.T); return u[:, -r:].T @ F  # n×n 內積矩陣
    def rand(): randomized_svd(F, r, random_state=0)
    def two(): a, b, _, _ = mpca(X, p0, p0, iters=10); second_stage(X, a, b, r)
    T.append([clock(dense) if L <= 48 else np.nan, min(clock(gram) for _ in range(2)), min(clock(rand) for _ in range(2)), min(clock(two) for _ in range(2))])
T = np.array(T); d = np.array(Ls) ** 2
# hide
fig, ax = plt.subplots(figsize=(6.4, 3.5))
for k, (c, l) in enumerate(((GRAY, "PCA，d×d 共變異數"), (ORANGE, "PCA，n×n 內積矩陣"), (GREEN, "PCA，隨機化 SVD"), (BLUE, "2SDR"))): ax.loglog(d, T[:, k], "o-", color=c, label=l)
ax.set_xticks(d, [f"{L}²" for L in Ls]); ax.minorticks_off(); ax.set_xlabel("像素數（1,000 張影像）"); ax.set_ylabel("秒"); ax.legend(fontsize=9); save(fig, "timing")
print("邊長   d×d     n×n   隨機化    2SDR（秒）")
for L, t in zip(Ls, T): print(f"{L:4d}" + "".join(f"{x:8.2f}" if x == x else "       –" for x in t))
