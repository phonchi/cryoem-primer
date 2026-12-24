"""蒙地卡羅核對：夾角的漸近常態與投影誤差的漸近大小。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _mpca import mpca, two_d_pca, top

rng = np.random.default_rng(12)
p, q, p0, q0, s2 = 14, 12, 3, 2, 2.0
A0 = np.linalg.qr(rng.normal(size=(p, p0)))[0]; B0 = np.linalg.qr(rng.normal(size=(q, q0)))[0]
Q = np.linalg.qr(rng.normal(size=(p0 * q0, p0 * q0)))[0]
T = Q @ np.diag([14, 10, 7, 5, 3.5, 2.5]) @ Q.T                        # cov{vec(U)}，vec 為逐行堆疊
half = np.linalg.cholesky(T)

def sample(n):
    U = (rng.normal(size=(n, p0 * q0)) @ half.T).reshape(n, q0, p0).transpose(0, 2, 1)
    X = A0 @ U @ B0.T + rng.normal(scale=np.sqrt(s2), size=(n, p, q))
    return X - X.mean(0)

Ts = T.reshape(q0, p0, q0, p0)
d, ea = np.linalg.eigh(np.einsum("jajb->ab", Ts)); d, ea = d[::-1], ea[:, ::-1]      # E(UU')
e, eb = np.linalg.eigh(np.einsum("jaka->jk", Ts)); e, eb = e[::-1], eb[:, ::-1]      # E(U'U)
Astar = A0 @ ea                                                        # 母體的 a_i

def theory(qa, pb):
    """n·E||P̂−P||²；MPCA 用 (q0,p0)，(2D)²PCA 用 (q,p)。"""
    return 2 * q0 * (p - p0) * np.sum(s2 * (d + qa * s2) / d ** 2) + 2 * p0 * (q - q0) * np.sum(s2 * (e + pb * s2) / e ** 2)
kap = np.linalg.eigvalsh(T); m0 = p0 * q0
th = {"MPCA": theory(q0, p0), "2D": theory(q, p), "PCA": 2 * (p * q - m0) * np.sum(s2 * (kap + s2) / kap ** 2)}
P0 = np.kron(B0 @ B0.T, A0 @ A0.T)
def err(A, B): return 2 * m0 - 2 * np.sum((A.T @ A0) ** 2) * np.sum((B.T @ B0) ** 2)
def err_pca(X):
    V = np.linalg.svd(X.transpose(0, 2, 1).reshape(len(X), -1), full_matrices=False)[2][:m0].T
    return 2 * m0 - 2 * np.sum((P0 @ V) * V)

# hide
ns = [50, 100, 200, 400, 800, 1600]; R = np.zeros((len(ns), 3))
for i, n in enumerate(ns):
    k = 120
    for _ in range(k):
        X = sample(n); R[i] += [n * err(*mpca(X, p0, q0)), n * err(*two_d_pca(X, p0, q0)), n * err_pca(X)]
    R[i] /= k
aperp = np.linalg.svd(A0.T)[2][p0]                                     # 正交補中的一個方向
n = 400; Z = []
for _ in range(2500):
    A, _ = mpca(sample(n), p0, q0, tol=1e-6)
    Z.append([np.sqrt(n) * (aperp @ A[:, j]) * np.sign(Astar[:, j] @ A[:, j]) for j in (0, 2)])
Z = np.array(Z); sd = np.sqrt(s2 * (d + q0 * s2)) / d
fig, ax = plt.subplots(1, 3, figsize=(10, 3.1), gridspec_kw={"width_ratios": [1, 1, 1.35]})
for a, k, j in ((ax[0], 0, 0), (ax[1], 1, 2)):
    t = np.linspace(-4 * sd[j], 4 * sd[j], 200)
    a.hist(Z[:, k], 40, density=True, color="#c9d8f0"); a.plot(t, np.exp(-t ** 2 / 2 / sd[j] ** 2) / sd[j] / np.sqrt(2 * np.pi), color=ORANGE)
    a.set_title(f"第 {j+1} 個列方向"); a.set_xlabel(r"$\sqrt{n}\,a_\ell^{\top}\hat{a}_{%d}$" % (j + 1)); a.set_yticks([])
for k, (key, c, l) in enumerate((("MPCA", BLUE, "MPCA"), ("2D", GREEN, "(2D)²PCA"), ("PCA", ORANGE, "PCA"))):
    ax[2].loglog(ns, R[:, k], "o", color=c, label=l); ax[2].axhline(th[key], color=c, lw=1.2, ls="--")
ax[2].set_xlabel("影像張數 n"); ax[2].set_ylabel(r"$n\,\|\hat P-P\|_F^2$"); ax[2].legend(fontsize=9)
ax[2].set_ylim(th["MPCA"] * .6, max(R.max(), th["PCA"]) * 2)
save(fig, "asymp")
print(f"n={n} 的標準差：理論 {sd[0]:.3f}, {sd[2]:.3f}；模擬 {Z[:,0].std():.3f}, {Z[:,1].std():.3f}")
print("     n     MPCA  (2D)²PCA     PCA"); [print(f"{a:6d}{b[0]:9.1f}{b[1]:9.1f}{b[2]:9.1f}") for a, b in zip(ns, R)]
print(f"  理論{th['MPCA']:9.1f}{th['2D']:9.1f}{th['PCA']:9.1f}")
value(sd1=sd[0], sd3=sd[2], mc1=Z[:, 0].std(), mc3=Z[:, 1].std(), thM=th["MPCA"], th2=th["2D"], thP=th["PCA"], mcM=R[-1, 0], mc2=R[-1, 1], mcP=R[-1, 2],
      r2=th["2D"] / th["MPCA"], rP=th["PCA"] / th["MPCA"], smallM=R[0, 0], small2=R[0, 1], smallP=R[0, 2], p50=R[0, 2] / 50)
