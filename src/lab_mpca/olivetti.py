"""Olivetti 人臉：維度檢定與重建誤差（資料由 scikit-learn 下載）。"""
import numpy as np
from sklearn.datasets import fetch_olivetti_faces
from _lab import plt, save, value, BLUE, ORANGE, GRAY
from _mpca import mpca

F = fetch_olivetti_faces().images.astype(float) * 255                  # 400 張 64×64，8 位元灰階

def test(X, k, rho0=0.95, z=1.645):
    X = X - X.mean(0); A, B = mpca(X, k, k, 30, 1e-8)
    u, t = np.sum((A.T @ X @ B) ** 2, (1, 2)), np.sum(X ** 2, (1, 2)); rho = u.sum() / t.sum()
    return rho, rho0 + z * np.std(u - rho * t) / t.mean() / np.sqrt(len(X))

tab = {k: test(F, k) for k in range(20, 25)}

def test_error(k, train, new):
    """訓練影像定基底，回傳新影像的平均 Frobenius 誤差：MPCA k×k、PCA 用 min(k²,99) 個主成分。"""
    m = train.mean(0); T, S = train - m, new - m
    A, B = mpca(T, k, k, 30, 1e-8); s = S.reshape(len(S), -1)
    V = np.linalg.svd(T.reshape(len(T), -1), full_matrices=False)[2][:min(k * k, len(T) - 1)]
    return (np.linalg.norm(S - A @ (A.T @ S @ B) @ B.T, axis=(1, 2)).mean(),
            np.linalg.norm(s - s @ V.T @ V, axis=1).mean(), np.linalg.norm(s, axis=1).mean())

# hide
rng = np.random.default_rng(0); ks = [2, 4, 6, 8, 10, 13, 16, 20, 24]; E = []
for _ in range(6):
    o = rng.permutation(400); E.append([test_error(k, F[o[:100]], F[o[100:]]) for k in ks])
E = np.array(E); M = E.mean(0)
fig, ax = plt.subplots(figsize=(6.6, 3.5)); x = [k * k for k in ks]
ax.semilogx(x, M[:, 0], "o-", color=BLUE, label="MPCA，k×k 個基底"); ax.semilogx(x, M[:, 1], "s-", color=ORANGE, label="PCA，至多 99 個主成分")
ax.axhline(M[0, 2], color=GRAY, ls=":", label="只用平均臉"); ax.set_ylim(0, M[0, 2] * 1.12)
ax.set_xlabel("基底影像個數"); ax.set_ylabel("新影像的平均重建誤差"); ax.legend(fontsize=9); save(fig, "olivetti")
print("(k,k)     ρ̂      臨界值"); [print(f"({k},{k}) {a:.4f}   {b:.4f}  {'拒絕 H0' if a > b else ''}") for k, (a, b) in tab.items()]
print(f"\n新影像的誤差：MPCA 24×24 為 {M[-1,0]:.0f} ± {E[:,-1,0].std():.0f}，PCA 99 維為 {M[-1,1]:.0f} ± {E[:,-1,1].std():.0f}，平均臉為 {M[0,2]:.0f}")
i10 = ks.index(10); i8 = ks.index(8)
value(m24=M[-1, 0], pca=M[-1, 1], mean=M[0, 2], m10=M[i10, 0], p10=M[i10, 1], m8=M[i8, 0], p8=M[i8, 1], ratio=M[-1, 1] / M[-1, 0], r24=tab[24][0], c24=tab[24][1], r23=tab[23][0], c23=tab[23][1])
