"""低解析度共變異數 PCA、PPCA，以及接上圖拉普拉斯之後的重建：不同 SNR 的比較。"""
import numpy as np
from _spa import random_rotations
from _het import centers, gauss_volume, gauss_project, basis, solve_expansion, coords, cov_pca, ppca, knn_laplacian

def first_stage(y, a, P, s2, q, method, lam, rng):
    """P：(方向, 像素, 基底數)。回傳平均、主成分 W 與每張影像的座標 z。"""
    mu = solve_expansion(y, a, P, np.ones((len(y), 1)), lam)[0]; R = y - (P @ mu)[a]
    W = ppca(R, a, P, q, s2, rng, lam) if method == "PPCA" else cov_pca(R, a, P, q, s2)
    return mu, W, coords(R, a, P, W, s2)[0]

def spectral_volumes(y, a, P, z, r, lam):
    """座標 z → k 近鄰圖 → 拉普拉斯特徵向量 φ → 最小平方。回傳每個構形的基底係數。"""
    phi, _ = knn_laplacian(z / z.std(0), r); return phi @ solve_expansion(y, a, P, phi, lam)

# hide
import sys, time
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY, RED
rng = np.random.default_rng(0); L, na, n, q, r = 16, 120, 2000, 3, 8; Rot = random_rotations(na, rng); a = rng.integers(na, size=n)
th = np.deg2rad(rng.uniform(-100, 100, n)); c = centers(th); clean = gauss_project(c, Rot[a], L).sum(1); X = np.concatenate([gauss_volume(b, L).sum(1) for b in np.array_split(c, 20)]).astype(np.float32)
hi, lo = basis(2.0), basis(3.5); Ph, Pl = (gauss_project(b, Rot, L).transpose(0, 2, 1) for b in (hi, lo)); Gh, Gl = (gauss_volume(b, L).astype(np.float32) for b in (hi, lo))
m = X.mean(0); dyn = np.sum((X - m) ** 2); snrs = [.03, .1, .3, 1, 3]; E = np.zeros((6, 5)); keep = {}; tm = np.zeros(3); err = lambda C, G: np.sum((C.astype(np.float32) @ G - X) ** 2) / dyn
for j, snr in enumerate(snrs):
    s2 = clean.var() / snr; y = clean + s2 ** .5 * rng.normal(size=clean.shape); lam = s2 / .05
    for i, (nm, P, G) in enumerate((("PCA", Pl, Gl), ("PPCA", Ph, Gh), ("PCA", Ph, Gh))):
        t = time.process_time(); mu, W, z = first_stage(y, a, P, s2, q, nm, lam, np.random.default_rng(1)); tm[i] += time.process_time() - t
        S = spectral_volumes(y, a, Ph, z, r, lam); E[i, j], E[3 + i, j] = err(mu + z @ W.T, G), err(S, Gh)
        if snr == .3 and i < 2: keep[i] = ((mu + z @ W.T) @ G, S @ Gh, z)
U = np.linalg.svd((X - m)[::4], full_matrices=False)[2][:8]; lin = [1 - np.sum(((X - m) @ U[:k].T) ** 2) / dyn for k in (3, 8)]
fig = plt.figure(figsize=(11.5, 5.4)); gs = fig.add_gridspec(2, 10); ax = fig.add_subplot(gs[0, :5])
for i, cc, ls, l in ((0, GRAY, "--", "低解析度 PCA，直接重建"), (1, ORANGE, "--", "PPCA，直接重建"), (3, GREEN, "-", "低解析度 PCA＋圖拉普拉斯"), (4, BLUE, "-", "PPCA＋圖拉普拉斯")): ax.semilogx(snrs, E[i], "o" + ls, color=cc, label=l)
ax.axhline(lin[0], color=RED, ls=":", lw=1.2, label=f"任何 {q} 維線性子空間的下限"); ax.set_ylim(0, 1.25); ax.set_xticks(snrs, snrs); ax.minorticks_off(); ax.set_xlabel("SNR"); ax.set_ylabel("相對誤差（1＝都猜平均）"); ax.legend(fontsize=8.5)
for k, nm in enumerate(("低解析度 PCA", "PPCA")):
    b = fig.add_subplot(gs[0, 5 + 3 * k: 7 + 3 * k]); z = keep[k][2]; b.scatter(z[:, -1], z[:, -2], c=np.rad2deg(th), s=3, cmap="viridis"); b.set_title(f"{nm}座標，SNR = 0.3", fontsize=10.5); b.set_xticks([]); b.set_yticks([])
for k, (nm, v) in enumerate((("真值", X), ("PCA", keep[0][0]), ("PPCA", keep[1][0]), ("PCA＋圖", keep[0][1]), ("PPCA＋圖", keep[1][1]))):
    for u, t in enumerate((-70, 40)):
        i = int(np.argmin(abs(np.rad2deg(th) - t))); b = fig.add_subplot(gs[1, 2 * k + u]); show(b, v[i].reshape(L, L, L).sum(0), f"{nm} {t}°", vmin=0, vmax=X[i].reshape(L, L, L).sum(0).max()); b.title.set_fontsize(9.5)
save(fig, "manifold")
print("相對誤差\n       ------- 直接重建 -------   ---- 接上圖拉普拉斯 ----\nSNR    低解析度PCA  PPCA  同解析度PCA   低解析度PCA  PPCA  同解析PCA"); [print(f"{s:4g} " + "".join(f"{E[k, j]:9.3f}" for k in range(6))) for j, s in enumerate(snrs)]
print(f"線性子空間的下限：3 維 {lin[0]:.3f}，8 維 {lin[1]:.3f}；基底數：低解析度 {len(lo)}，高解析度 {len(hi)}")
value(**{f"e{i}_{j}": E[i, j] for i in range(6) for j in range(5)}, lin3=lin[0], lin8=lin[1], nlo=len(lo), nhi=len(hi)); print("CPU 秒", tm.round(1), file=sys.stderr)
