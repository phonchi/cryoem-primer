"""重現論文 4.1 節：四個分量、樣本數 100、重複 100 次"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _gsup import gamma_sup, groups

rng = np.random.default_rng(5)
R, n, pi0 = 100, 100, 0.8

def sample(c):
    M = np.array([[0, 0], [c, c], [c, -2 * c], [-c, 0]], float)
    z = rng.choice(4, (R, n), p=[pi0] + [(1 - pi0) / 3] * 3)
    return M[z] + rng.normal(size=(R, n, 2))

def largest(mu):
    """最大群的中心、占比，以及群數。"""
    lab = groups(mu, 0.05); c = np.bincount(lab); k = c.argmax()
    return mu[lab == k].mean(0), c[k] / len(mu), len(c)
# hide
def kmeans(X, K, starts=6, it=15):
    """一次算很多筆資料。X: (B,n,2)。回傳 SSE 最小的那次的中心與標籤。"""
    B = len(X); best = np.full(B, np.inf); C0 = np.zeros((B, K, 2)); L0 = np.zeros((B, X.shape[1]), int)
    for _ in range(starts):
        C = np.stack([X[np.arange(B), rng.integers(0, X.shape[1], B)] for _ in range(K)], 1)
        for _ in range(it):
            d = ((X[:, :, None] - C[:, None]) ** 2).sum(-1); H = (d.argmin(-1)[..., None] == np.arange(K)).astype(float)
            m = H.sum(1); C = np.where(m[..., None] > 0, np.einsum("bnk,bnd->bkd", H, X) / np.maximum(m, 1)[..., None], C)
        d = ((X[:, :, None] - C[:, None]) ** 2).sum(-1); e = d.min(-1).sum(1); w = e < best
        best[w] = e[w]; C0[w] = C[w]; L0[w] = d.argmin(-1)[w]
    return C0, L0, best

taus, Ks = np.array([.5, .6, .8, 1., 1.5, 2.1]), np.arange(1, 7)
fig, ax = plt.subplots(2, 3, figsize=(10.4, 5.8))
for row, c in enumerate((2, 4)):
    X = sample(c); print(f"c = {c}\n   τ     γ-SUP: MSE   占比   群數 | 固定資料: MSE   占比   群數")
    res = {}
    for blur in (True, False):
        out = []
        for t in taus:
            m = gamma_sup(X.astype(np.float32), t, blur=blur, iters=25 if blur else 50); r = [largest(a) for a in m]
            out.append([np.mean([(a[0] ** 2).sum() for a in r]), np.mean([a[1] for a in r]), np.mean([a[2] for a in r]), np.std([a[1] for a in r])])
        res[blur] = np.array(out)
    for i, t in enumerate(taus): print(f"{t:5.2f}      {res[True][i,0]:7.3f} {res[True][i,1]:6.2f} {res[True][i,2]:6.1f} |       {res[False][i,0]:7.3f} {res[False][i,1]:6.2f} {res[False][i,2]:6.1f}")
    # k-means 與 gap statistic（均勻參考分布，8 組）
    km, gap, sd = [], [], []; lo, hi = X.min(1, keepdims=True), X.max(1, keepdims=True); Bn = 8
    ref = (lo[None] + (hi - lo)[None] * rng.random((Bn, R, n, 2))).reshape(-1, n, 2)
    for K in Ks:
        C, L, e = kmeans(X, K); H = (L[..., None] == np.arange(K)).sum(1); k = H.argmax(1)
        km.append([(C[np.arange(R), k] ** 2).sum(1).mean(), H.max(1).mean() / n])
        r = np.log(kmeans(ref, K, 3)[2]).reshape(Bn, R); gap.append(r.mean(0) - np.log(e)); sd.append(r.std(0) * np.sqrt(1 + 1 / Bn))
    km, gap, sd = map(np.array, (km, gap, sd))
    ok = np.vstack([gap[:-1] >= gap[1:] - sd[1:], np.ones(R, bool)]); pick = Ks[ok.argmax(0)]
    pK = np.array([(pick == K).mean() for K in Ks])
    print("   K     k-means: MSE   占比   gap 選中的比例"); [print(f"{K:4d}      {a[0]:9.3f} {a[1]:6.2f} {p:9.2f}") for K, a, p in zip(Ks, km, pK)]
    for b, col, l in ((True, BLUE, "γ-SUP"), (False, ORANGE, "固定資料的 γ 估計")):
        ax[row, 0].plot(taus, res[b][:, 0], "o-", color=col, label=l); ax[row, 1].plot(taus, res[b][:, 1], "o-", color=col, label=l)
    ax[row, 2].plot(Ks, km[:, 0], "s-", color=GREEN, label="中心的 MSE"); ax[row, 2].plot(Ks, km[:, 1], "^:", color=GRAY, label="最大群占比")
    ax[row, 0].set_title(f"c = {c}：主群中心的 MSE"); ax[row, 1].set_title("主群占比"); ax[row, 1].axhline(pi0, color=GRAY, ls="--", lw=1); ax[row, 1].set_ylim(.4, 1.02)
    ax[row, 2].set_title("k-means"); ax[row, 0].set_ylim(0); ax[row, 2].set_ylim(0)
    b, u = res[True], res[False]
    value(**{f"sb{c}": b[:, 0].min(), f"nb{c}": u[:, 0].min(), f"st{c}": taus[b[:, 0].argmin()], f"nt{c}": taus[u[:, 0].argmin()], f"s1_{c}": b[3, 0], f"n1_{c}": u[3, 0],
             f"sp1_{c}": b[3, 1], f"np1_{c}": u[3, 1], f"k4_{c}": km[3, 0], f"kb{c}": km[:, 0].min(), f"kbk{c}": int(Ks[km[:, 0].argmin()]), f"p1_{c}": pK[0], f"p4_{c}": pK[3], f"kp4_{c}": km[3, 1],
             f"s06_{c}": b[1, 0], f"n06_{c}": u[1, 0], f"sp06_{c}": b[1, 1], f"sK1_{c}": b[3, 2], f"sK05_{c}": b[0, 2], f"s21_{c}": b[5, 0], f"n21_{c}": u[5, 0], f"sp21_{c}": b[5, 1]})
for a in ax[1]: a.set_xlabel("τ"); 
ax[1, 2].set_xlabel("K"); ax[0, 0].legend(fontsize=9); ax[0, 2].legend(fontsize=9)
save(fig, "four")
