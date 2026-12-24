"""MPCA 與 PCA：樣本少的時候誰估得準？"""
import numpy as np
from _lab import plt, save, steps, value, BLUE, ORANGE, GREEN, GRAY

def mpca(X, p0, q0, iters=20, B=None, trace=None):
    """X: (n,p,q)，已中心化。交替更新列與行的共用基底。"""
    n, p, q = X.shape
    B = np.linalg.eigh(np.einsum("nij,nik->jk", X, X))[1][:, ::-1][:, :q0] if B is None else B
    for t in range(iters):
        XB = X @ B
        A = np.linalg.eigh(np.einsum("nij,nkj->ik", XB, XB))[1][:, ::-1][:, :p0]
        AX = np.einsum("ij,nik->njk", A, X)
        Bn = np.linalg.eigh(np.einsum("nij,nik->jk", AX, AX))[1][:, ::-1][:, :q0]
        if trace is not None:
            trace.append((A, Bn, np.sum((A.T @ X @ Bn) ** 2)))
        done = np.linalg.norm(Bn @ Bn.T - B @ B.T) < 1e-9
        B = Bn
        if done:
            break
    return A, B

# hide
rng = np.random.default_rng(4)
p = q = 24; p0 = q0 = 4; r = 6; sig = 1.0
A0, _ = np.linalg.qr(rng.normal(size=(p, p0))); B0, _ = np.linalg.qr(rng.normal(size=(q, q0)))
G, _ = np.linalg.qr(rng.normal(size=(p0 * q0, r))); lam = np.array([20, 14, 10, 7, 5, 4.0])
G0 = np.einsum("ia,jb,abr->ijr", A0, B0, G.reshape(p0, q0, r)).reshape(p * q, r)

def data(n):
    z = rng.normal(size=(n, r)) * np.sqrt(lam)
    S = (z @ G0.T).reshape(n, p, q)
    return S, S + rng.normal(scale=sig, size=S.shape)

def two_stage(Xc):
    A, B = mpca(Xc, p0, q0)
    Z = (A.T @ Xc @ B).reshape(len(Xc), -1)
    g = np.linalg.svd(Z, full_matrices=False)[2][:r].T
    return np.einsum("ia,jb,abr->ijr", A, B, g.reshape(p0, q0, r)).reshape(p * q, r), np.kron(A, B)

ns = [30, 60, 120, 250, 500, 1000, 2000]
res = np.zeros((len(ns), 3))
for i, n in enumerate(ns):
    for _ in range(12):
        S, X = data(n); Xc = X - X.mean(0); f = Xc.reshape(n, -1); s0 = (S - 0).reshape(n, -1)
        V = np.linalg.svd(f, full_matrices=False)[2][:r].T
        W, K = two_stage(Xc)
        m = X.mean(0).ravel()
        res[i] += [np.mean((m + f @ P @ P.T - s0) ** 2) for P in (V, K, W)]
res /= 12
fig, ax = plt.subplots(figsize=(6.6, 3.6))
for k, (c, l) in enumerate([(ORANGE, "PCA，秩 6"), (GREEN, "MPCA，4×4"), (BLUE, "MPCA 再 PCA，秩 6")]):
    ax.loglog(ns, res[:, k], "o-", color=c, label=l)
ax.axhline(sig ** 2 * r / (p * q), color=GRAY, ls=":", label="已知真子空間的下限")
ax.set_xlabel("影像張數 n"); ax.set_ylabel("每像素平方誤差"); ax.legend(fontsize=9)
save(fig, "mpca")
print("   n      PCA     MPCA   兩階段")
for n, a in zip(ns, res): print(f"{n:5d} {a[0]:8.4f} {a[1]:8.4f} {a[2]:8.4f}")
value(pca60=res[1, 0], two60=res[1, 2], ratio60=res[1, 0] / res[1, 2], pca2000=res[-1, 0], two2000=res[-1, 2],
      npar_pca=r * (p * q) - r * r, npar_two=p0 * (p - p0) + q0 * (q - q0) + r * (p0 * q0 - r))

# 逐步動畫：從隨機的 B 出發
S, X = data(60); Xc = X - X.mean(0)
B = np.linalg.qr(rng.normal(size=(q, q0)))[0]; tr = []
mpca(Xc, p0, q0, 6, B, tr)
tot = np.sum(Xc ** 2); obj = [np.sum((Xc @ B) ** 2) * p0 / p / tot] + [o / tot for *_, o in tr]
ang = lambda P, Q: 1 - np.linalg.norm(P.T @ Q) ** 2 / P.shape[1]
frames = []
As = [np.linalg.qr(rng.normal(size=(p, p0)))[0]] + [a for a, *_ in tr]; Bs = [B] + [b for _, b, _ in tr]
labels = ["隨機選 $B$，還沒看資料。估計的子空間和真值幾乎無關。"] + \
         [f"第 {t} 輪：先固定 $B$ 更新 $A$，再固定 $A$ 更新 $B$。保留的變異比例為 {obj[t]:.3f}，行子空間的誤差為 {ang(Bs[t], B0):.3f}。" for t in range(1, len(As))]
for t in range(min(6, len(As))):
    fig, ax = plt.subplots(1, 3, figsize=(8, 2.7))
    ax[0].imshow(np.abs(As[t].T @ A0), vmin=0, vmax=1, cmap="Blues"); ax[0].set_title("|Aᵀ A真|")
    ax[1].imshow(np.abs(Bs[t].T @ B0), vmin=0, vmax=1, cmap="Blues"); ax[1].set_title("|Bᵀ B真|")
    e = [ang(a, A0) for a in As[: t + 1]]; f = [ang(b, B0) for b in Bs[: t + 1]]
    ax[2].plot(e, "o-", label="列"); ax[2].plot(f, "s-", label="行"); ax[2].set_xlim(-.3, 5.3); ax[2].set_ylim(-.05, 1.05)
    ax[2].set_title("子空間誤差"); ax[2].set_xlabel("輪數"); ax[2].legend(fontsize=9)
    frames.append((fig, labels[t], [1] if t == 0 else [2, 3, 4]))
steps("mpca-steps", frames, """
    # MPCA(X[1..n], p0, q0)
    B ← 任一組 q0 個正交向量
    repeat
      A ← Σ X_i B B' X_i' 的前 p0 個特徵向量
      B ← Σ X_i' A A' X_i 的前 q0 個特徵向量
    until 子空間不再改變
    return A, B, Z_i = A' X_i B
    """)
value(ang1=ang(Bs[1], B0), ang5=ang(Bs[min(5, len(Bs) - 1)], B0))
