"""已對齊的影像做 k-means、球面 k-means 與等大小 k-means（ISAC 的核心）。"""
import numpy as np

def assign_equal(D):
    """EQK-means 的分派：反覆取距離表裡最小的一格，類別滿了就整行刪除。"""
    n, K = D.shape; cap = np.full(K, n // K); cap[: n % K] += 1; out = np.full(n, -1)
    for q in np.argsort(D, axis=None):
        i, k = divmod(q, K)
        if out[i] < 0 and cap[k] > 0: out[i] = k; cap[k] -= 1
    return out

def kmeans(X, K, rng, equal=False, iters=30):
    A = X[rng.choice(len(X), K, replace=False)]; z = None
    for _ in range(iters):
        D = (X ** 2).sum(1, keepdims=True) + (A ** 2).sum(1) - 2 * X @ A.T   # 等大小分群會跨影像比較，‖x‖² 不能省
        new = assign_equal(D) if equal else D.argmin(1)
        if z is not None and np.all(new == z): break
        z = new; A = np.stack([X[z == k].mean(0) if np.any(z == k) else X[rng.integers(len(X))] for k in range(K)])
    return z, A

# hide
from sklearn.metrics import adjusted_rand_score as ari
from _lab import plt, save, value, BLUE, ORANGE
from _spa import project, random_rotations
from _cl import PART
rng = np.random.default_rng(4); L, K, n = 40, 10, 2000; T = project(random_rotations(K, np.random.default_rng(11)), L, **PART).reshape(K, -1)
res = {}; print("10 個方向、2,000 張已對齊的影像，5 次起點的平均")
for name, w in (("各方向一樣多", np.full(K, .1)), ("大小懸殊", np.geomspace(1, 20, K) / np.geomspace(1, 20, K).sum())):
    z = rng.choice(K, n, p=w); X = (T[z] + rng.normal(scale=np.sqrt(T.var() / .1), size=(n, L * L))).astype(np.float32); print(f"{name}：真實張數 {np.sort(np.bincount(z))[::-1]}")
    for eq, nm in ((False, "k-means"), (True, "等大小")):
        q = [kmeans(X, K, np.random.default_rng(s), eq)[0] for s in range(5)]; a = np.mean([ari(z, c) for c in q]); s = np.mean([np.sort(np.bincount(c, minlength=K))[::-1] for c in q], 0); res[name, nm] = (a, s)
        print(f"  {nm:<8} ARI {a:.2f}，由大到小的平均張數 " + " ".join(f"{v:.0f}" for v in s))
v = list(res.values()); value(a0=v[0][0], a1=v[1][0], a2=v[2][0], a3=v[3][0])
fig, ax = plt.subplots(1, 2, figsize=(8, 2.8), sharey=True)
for a, name in zip(ax, ("各方向一樣多", "大小懸殊")):
    for j, (nm, c) in enumerate((("k-means", BLUE), ("等大小", ORANGE))): a.bar(np.arange(K) + .4 * j - .2, res[name, nm][1], .38, color=c, label=f"{nm}，ARI {res[name, nm][0]:.2f}")
    a.set_title(name); a.set_xlabel("類別（由大到小）"); a.set_xticks([]); a.legend(fontsize=9)
ax[0].set_ylabel("張數"); save(fig, "kmeans_eqk")
