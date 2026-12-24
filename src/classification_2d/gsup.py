"""γ-SUP 的更新式：不必指定類別數，離群的影像自己留在外面。"""
import numpy as np

def gamma_sup(X, tau, s=.025, iters=60):
    """每個點都是自己的群中心；反覆往「夠近的點」的加權平均移動。"""
    M = X.astype(float).copy()
    for _ in range(iters):
        q = (M ** 2).sum(1); D = np.maximum(q[:, None] + q - 2 * M @ M.T, 0) / tau ** 2
        W = np.maximum(1 - s * D, 0) ** (1 / s)                          # 距離超過 τ/√s，權重剛好是 0
        new = W @ M / W.sum(1, keepdims=True)
        if np.abs(new - M).max() < 1e-6: break
        M = new
    lab = np.full(len(M), -1); k = 0                                     # 合併到同一點的就是同一類
    for i in range(len(M)):
        if lab[i] < 0: lab[((M - M[i]) ** 2).sum(1) < 1e-2 * tau ** 2] = k; k += 1
    return lab, M

# hide
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari
from _lab import plt, save, value, BLUE, ORANGE, GREEN, PURPLE, GRAY
rng = np.random.default_rng(5); C = np.array([[0, 0], [8, 0], [4, 7]]); d = 10
z = np.repeat(np.arange(3), (150, 100, 40)); X = np.zeros((290, d)); X[:, :2] = C[z]; X += rng.normal(size=X.shape); out = rng.uniform(-10, 18, (30, d)); X = np.vstack([X, out]); z = np.r_[z, np.arange(3, 33)]
print("10 維、三群（150、100、40 點）加 30 個離群點\n  τ     類別數（≥10 點）  單獨的點  三群的 ARI"); g = z < 3
for tau in (0.8, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.6, 3.5):
    lab, M = gamma_sup(X, tau); s = np.bincount(lab); print(f"{tau:4.1f}      {np.sum(s >= 10):3d}            {np.sum(s == 1):3d}      {ari(z[g], lab[g]):.2f}")
tau = 1.6; lab, M = gamma_sup(X, tau); s = np.bincount(lab); km = KMeans(3, n_init=10, random_state=0).fit_predict(X); print(f"k-means（K=3）三群的 ARI {ari(z[g], km[g]):.2f}，張數 {np.sort(np.bincount(km))[::-1]}")
value(ag=ari(z[g], lab[g]), ak=ari(z[g], km[g]), single=int(np.sum(s == 1)))
fig, ax = plt.subplots(1, 2, figsize=(8, 3.3)); big = np.argsort(-s)[:3]
for a, l, nm in ((ax[0], km, "k-means，K = 3"), (ax[1], np.where(np.isin(lab, big), np.argsort(np.argsort(-s))[lab], -1), "γ-SUP，不指定 K")):
    for k, c in zip((-1, 0, 1, 2), (GRAY, BLUE, ORANGE, GREEN)): a.scatter(*X[l == k, :2].T, s=12, color=c, marker="x" if k < 0 else "o")
    a.set_title(nm); a.set_xticks([]); a.set_yticks([])
save(fig, "gsup")
