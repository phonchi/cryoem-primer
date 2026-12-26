"""四步流程的逐步動畫。"""
import numpy as np
from _data import particles
from _lab import plt, save, show, steps, value, BLUE, ORANGE, GREEN, GRAY
from _sdr import mpca, noise_var, sure_grid, second_stage, gic_curve

Y, C, lab = particles(n=1000, L=64, views=30, snr=0.09); n = len(Y); m = Y.mean(0); X = Y - m
pu = qu = 16
A, B, lam, xi = mpca(X, pu, qu); s2 = noise_var(X)
S = sure_grid(X, A, B, lam, xi, s2); p0, q0 = (int(v) + 1 for v in np.unravel_index(S.argmin(), S.shape))
r, score, rec, d = second_stage(X, A[:, :p0], B[:, :q0]); g = gic_curve(d, n)
U = A.T @ X @ B; j = 3
back = lambda a, b: m + A[:, :a] @ U[:, :a, :b] @ B[:, :b].T
err = lambda Z: np.mean((Z - C) ** 2) / np.var(C)
# hide
lim = np.percentile(C[j], [1, 99.7]); kw = dict(cmap="gray", vmin=lim[0], vmax=lim[1]); frames = []
def canvas(w=(1, 1, 1.35)): return plt.subplots(1, 3, figsize=(8.4, 2.9), gridspec_kw={"width_ratios": w})
fig, ax = canvas(); show(ax[0], C[j], "乾淨影像（方法看不到）", **kw); show(ax[1], Y[j], "一張輸入影像", cmap="gray", vmin=-3, vmax=3)
ax[2].plot(np.linalg.eigvalsh(np.einsum("nij,nkj->ik", X, X) / n)[::-1], ".-", color=GRAY); ax[2].set_title("列方向的特徵值"); ax[2].set_xlabel("序號")
frames.append((fig, "輸入 1,000 張 64×64 的粒子影像，訊雜比 0.09。右圖是列方向共變異數的特徵值，已經看得出前幾個方向比較大。", [1]))
fig, ax = canvas(); show(ax[0], U[j], "16×16 的係數 $U$", cmap="RdBu_r", vmin=-6, vmax=6); show(ax[1], back(pu, qu)[j], "只做 MPCA (16,16)", **kw)
ax[2].plot(np.arange(1, 65), lam, ".-", color=BLUE, label="列"); ax[2].plot(np.arange(1, 65), xi, ".-", color=GREEN, label="行"); ax[2].axvline(pu + .5, color=GRAY, ls=":"); ax[2].set_title("投影後的特徵值"); ax[2].set_xlabel("序號"); ax[2].legend(fontsize=9)
frames.append((fig, f"步驟 1：用寬鬆的 (16,16) 做一次 MPCA。影像從 4,096 個數壓成 256 個，但裡面還有很多雜訊，相對誤差 {err(back(pu, qu)):.2f}。", [2]))
fig, ax = canvas(); h = ax[0].imshow(S, cmap="viridis_r", origin="lower", extent=(.5, qu + .5, .5, pu + .5), vmax=np.percentile(S, 70)); ax[0].plot(q0, p0, "r*", ms=11); ax[0].set_title("SURE"); ax[0].set_xlabel("$q_0$"); ax[0].set_ylabel("$p_0$"); show(ax[1], back(p0, q0)[j], f"MPCA ({p0},{q0})", **kw)
ax[2].plot(range(1, pu + 1), [S[k, k] for k in range(pu)], "o-", ms=4, color=BLUE); ax[2].set_title("沿著 $p_0=q_0$ 的 SURE"); ax[2].set_xlabel("$p_0=q_0$")
frames.append((fig, f"步驟 2：估計 σ²，算出 256 組維度的 SURE，選最小的 ({p0},{q0})（紅星）。不必重做 MPCA，只取前幾行。相對誤差降到 {err(back(p0, q0)):.2f}。", [3, 4]))
fig, ax = canvas(); ax[0].bar(np.arange(1, len(d) + 1), d, color=[BLUE] * r + [GRAY] * (len(d) - r)); ax[0].set_title(r"$\operatorname{vec}(U)$ 的特徵值"); ax[0].set_xlabel("序號"); ax[0].set_box_aspect(1)
V = np.linalg.eigh(np.cov(U[:, :p0, :q0].reshape(n, -1).T))[1][:, ::-1]; e = (A[:, :p0] @ V[:, 0].reshape(p0, q0) @ B[:, :q0].T); show(ax[1], e, "第一個主成分影像", cmap="RdBu_r", vmin=-abs(e).max(), vmax=abs(e).max())
ax[2].plot(range(1, len(g) + 1), g, "o-", ms=3, color=BLUE); ax[2].plot(r, g[r - 1], "r*", ms=11); ax[2].set_title("GIC"); ax[2].set_xlabel("$r$")
frames.append((fig, f"步驟 3：把 {p0}×{q0} 的係數拉成 {p0 * q0} 維向量做 PCA，用 GIC 選出 r = {r}。", [5, 6]))
fig, ax = canvas(); show(ax[0], C[j], "乾淨影像", **kw); show(ax[1], (rec + m)[j], f"2SDR ({p0},{q0}), r={r}", **kw); v = [err(back(pu, qu)), err(back(p0, q0)), err(rec + m)]
ax[2].bar(["(16,16)", f"({p0},{q0})", f"r={r}"], v, color=[GRAY, GREEN, BLUE]); ax[2].set_title("相對誤差")
for i, x in enumerate(v): ax[2].text(i, x, f"{x:.2f}", ha="center", va="bottom", fontsize=9)
ax[2].set_ylim(0, max(v) * 1.2)
frames.append((fig, f"步驟 4：只留前 {r} 個主成分，還原成影像。每張影像剩 {r} 個數，相對誤差 {v[2]:.2f}。", [7]))
for f, *_ in frames: f.tight_layout()
steps("sdr-steps", frames, """
輸入 X[1..n]，減去平均
A, B ← MPCA(X, pu, qu)
σ² ← 雜訊變異數估計
(p0, q0) ← SURE 最小的一組；A, B 只留前 p0、q0 行
U[k] ← A' X[k] B，拉直後求共變異數的特徵分解
r ← GIC 最小的秩；G ← 前 r 個特徵向量
輸出分數 G' vec(U[k]) 與重建影像
""")
value(p0=p0, q0=q0, r=r, s2=s2, e1=v[0], e2=v[1], e3=v[2])
