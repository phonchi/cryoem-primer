"""初始值與退火：四個類別、位移未知，30 個隨機起點。"""
import numpy as np
from numpy.fft import irfft, rfft
from _lab import plt, save, value, BLUE, ORANGE, GRAY
from _mra import signal, simulate

rng = np.random.default_rng(5); d, K, n, sigma = 48, 4, 400, 1.0
g = np.arange(d); bump = lambda c, w: np.exp(-((g - c) / w) ** 2 / 2)
base = bump(14, 3) + bump(26, 2)
X = np.array([base + bump(36, 2), base - bump(36, 2), bump(12, 5) - bump(30, 2), bump(12, 2) - bump(22, 5) + bump(38, 2)]); X = (X - X.mean(1, keepdims=True)) * 2
z = np.repeat(np.arange(K), n // K); Y = np.concatenate([simulate(x, n // K, sigma, rng)[0] for x in X]); FY = rfft(Y)

def em(x, temps):
    """x: (K,d)。權重 w[i,k,t] 同時包含類別與位移；temps 是每輪 σ 的放大倍數。"""
    for T in np.r_[temps, 1.0]:
        c = irfft(FY[:, None] * np.conj(rfft(x)), d); a = (c - (x ** 2).sum(1)[:, None] / 2) / (sigma * T) ** 2
        m = a.max((1, 2), keepdims=True); w = np.exp(a - m); s = w.sum((1, 2), keepdims=True); w /= s
        ll = (m + np.log(s)).sum() - n * np.log(K * d); old = x
        x = irfft((FY[:, None] * np.conj(rfft(w))).sum(0), d) / np.maximum(w.sum((0, 2)), 1e-9)[:, None]
    return old, ll, w.sum(2)

plain, anneal = np.ones(100), np.r_[np.geomspace(4, 1, 70), np.ones(30)]
starts = [0.5 * rng.normal(size=(K, d)) for _ in range(30)]
res = {k: [em(x0, T) for x0 in starts] for k, T in (("plain", plain), ("anneal", anneal))}
# hide
from sklearn.metrics import adjusted_rand_score as ari
ref = em(X, plain); best = max([l for v in res.values() for _, l, _ in v] + [ref[1]]); fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
for k, c, nm in (("plain", ORANGE, "普通 EM"), ("anneal", BLUE, "退火")):
    L = np.array([l for _, l, _ in res[k]]); A = np.array([ari(z, r.argmax(1)) for _, _, r in res[k]]); ok = best - L < 50
    ax[0].scatter(L - best, A, s=22, color=c, alpha=.7, label=nm)
    print(f"{nm}：30 個起點中 {ok.sum()} 個和最佳解的概似相差不到 50；分類一致度（ARI）中位數 {np.median(A):.2f}，最差 {A.min():.2f}；相差不到 1 的有 {(best - L < 1).sum()} 個")
    value(**{k + "_ok": int(ok.sum()), k + "_med": np.median(A), k + "_min": A.min()})
    if k == "plain": bad = res[k][int(np.argmin(L))][0]
print(f"從真值開始：概似與最佳解相差 {best - ref[1]:.2f}，ARI {ari(z, ref[2].argmax(1)):.2f}"); value(ref=ari(z, ref[2].argmax(1)))
ax[0].set_xlabel("對數概似，與最佳解的差"); ax[0].set_ylabel("分類一致度（ARI）"); ax[0].legend(fontsize=9)
al = lambda x: np.roll(x, -int(irfft(rfft(x) * np.conj(rfft(X[0])), d).argmax()))
for j in range(K): ax[1].plot(al(X[j]) + 5 * j, color="k", lw=1.1, label="真值" if j == 0 else None); ax[1].plot(al(bad[j]) + 5 * j, color=ORANGE, label="普通 EM 最差的解" if j == 0 else None)
ax[1].set_yticks([]); ax[1].set_ylim(-3, 24); ax[1].legend(fontsize=9, ncol=2, loc="upper left"); ax[1].set_xlabel("像素（四類上下錯開）"); save(fig, "init")
# show
