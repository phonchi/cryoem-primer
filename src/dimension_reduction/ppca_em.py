"""PPCA 的 EM：不建共變異數，也能處理缺資料。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GRAY

def ppca_em(Y, M, r, iters=400, rng=None):
    """Y: (n,d)；M: 同形狀的 0/1 觀測遮罩。回傳 W、μ、σ² 與每輪的觀測資料對數概似。"""
    n, d = Y.shape
    mu = (M * Y).sum(0) / M.sum(0); W = rng.normal(size=(d, r)); s2 = np.var(Y[M > 0]); hist = []
    for _ in range(iters):
        R = M * (Y - mu)
        G = np.einsum("nd,da,db->nab", M, W, W) + s2 * np.eye(r)      # 每張影像自己的 r×r 矩陣
        Gi = np.linalg.inv(G)
        a = np.einsum("nab,nb->na", Gi, R @ W)                        # E 步：事後平均
        C = s2 * Gi + np.einsum("na,nb->nab", a, a)                   # E 步：二階動差
        m = M.sum(1); q = (R ** 2).sum(1) - np.einsum("na,na->n", R @ W, a)
        hist.append(-0.5 * np.sum(m * np.log(2 * np.pi) + (m - r) * np.log(s2) + np.linalg.slogdet(G)[1] + q / s2))
        A = np.einsum("nd,nab->dab", M, C)
        W = np.linalg.solve(A, np.einsum("nd,na->da", R, a)[..., None])[..., 0]   # M 步：逐像素迴歸
        mu = (M * (Y - a @ W.T)).sum(0) / M.sum(0)
        R = M * (Y - mu)
        s2 = (np.sum(R ** 2) - 2 * np.sum(R * (a @ W.T)) + np.einsum("nd,da,db,nab->", M, W, W, C)) / M.sum()
    return W, mu, s2, np.array(hist)

# hide
rng = np.random.default_rng(13); n, d, r = 600, 100, 3
W0 = np.linalg.qr(rng.normal(size=(d, r)))[0] * np.sqrt([30, 15, 8]); Y = rng.normal(size=(n, r)) @ W0.T + rng.normal(size=(n, d))
sub = lambda W: np.linalg.norm(np.linalg.qr(W)[0].T @ np.linalg.qr(W0)[0]) ** 2 / r
fig, ax = plt.subplots(figsize=(6, 3.2))
w = np.linalg.eigvalsh(np.cov(Y.T, bias=True))[::-1]
for miss, c in ((0, BLUE), (.5, ORANGE)):
    M = (rng.random(Y.shape) >= miss).astype(float)
    W, mu, s2, h = ppca_em(Y, M, r, rng=np.random.default_rng(1))
    ax.semilogy(np.maximum(h[-1] - h[:-1], 1e-8), color=c, label=f"缺 {miss:.0%}")
    ev = np.linalg.eigvalsh(W.T @ W)[::-1] + s2
    print(f"缺 {miss:.0%}：子空間一致 {sub(W):.3f}，σ² = {s2:.3f}，概似單調上升 {bool(np.all(np.diff(h) > -1e-6))}，特徵值 {np.round(ev, 2)}")
    value(**{f"s{int(miss*100)}": sub(W)})
print("直接特徵分解：", np.round(w[:3], 2), f"σ² = {w[3:].mean():.3f}")
ax.set_xlabel("迭代"); ax.set_ylabel("離最終概似的差距"); ax.legend()
save(fig, "ppca_em")
