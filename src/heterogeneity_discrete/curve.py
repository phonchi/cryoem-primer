"""剛體旋轉在 PCA 座標裡是一條彎曲的線。"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY, RED

L = 48; x = np.arange(L) - L // 2; Xg, Yg = np.meshgrid(x, x)
def frame(t, r=14, w=3.):
    """固定的核心加上一顆繞中心轉的球。"""
    core = np.exp(-(Xg ** 2 + Yg ** 2) / (2 * 25))
    return core + np.exp(-((Xg - r * np.cos(t)) ** 2 + (Yg - r * np.sin(t)) ** 2) / (2 * w * w))

def pca(ts, **k):
    F = np.stack([frame(t, **k).ravel() for t in ts]); mu = F.mean(0)
    U, S, Vt = np.linalg.svd(F - mu, full_matrices=False)
    return F, mu, U * S, S ** 2 / np.sum(S ** 2), Vt

# hide
rows = [("小範圍 ±6°", np.radians(np.linspace(-6, 6, 121))), ("中等 ±45°", np.radians(np.linspace(-45, 45, 181))), ("整圈", 2 * np.pi * np.arange(360) / 360)]
fig, ax = plt.subplots(2, 3, figsize=(10.5, 5.8))
for j, (nm, ts) in enumerate(rows):
    F, mu, Z, ev, Vt = pca(ts); sc = ax[0, j].scatter(Z[:, 0], Z[:, 1], c=np.degrees(ts), s=9, cmap="viridis"); ax[0, j].set_title(nm); ax[0, j].set_xlabel("$z_1$"); ax[0, j].set_ylabel("$z_2$")
    fig.colorbar(sc, ax=ax[0, j], label="轉角（度）")
    r90 = int(np.searchsorted(np.cumsum(ev), .9) + 1); print(f"{nm}：前 6 個主成分占比 {np.round(ev[:6], 3)}，達到 90% 要 {r90} 個")
    value(**{f"e{j}": ev[0], f"r{j}": r90, f"b{j}": ev[1]})
    if j == 0:
        q = np.polyfit(Z[:, 0], Z[:, 1], 2); value(par=1 - np.var(Z[:, 1] - np.polyval(q, Z[:, 0])) / np.var(Z[:, 1])); print("小範圍時 z2 對 z1² 的 R² =", round(1 - np.var(Z[:, 1] - np.polyval(q, Z[:, 0])) / np.var(Z[:, 1]), 4))
    if j == 1: mid = (F, mu, Z, Vt, ts)
F, mu, Z, Vt, ts = mid; i = len(ts) - 1
show(ax[1, 0], (F[i]).reshape(L, L), "真實構形（+45°）", vmin=0, vmax=1.1)
show(ax[1, 1], (mu + Z[i, 0] * Vt[0]).reshape(L, L), "只沿第一主成分走到底", vmin=0, vmax=1.1)
rr = [1, 2, 4, 8]; e = [np.mean(np.sum((F - mu - Z[:, :k] @ Vt[:k]) ** 2, 1)) / np.mean(np.sum((F - mu) ** 2, 1)) for k in range(1, 13)]
ax[1, 2].semilogy(range(1, 13), e, "o-"); ax[1, 2].set_title("±45°：r 個主成分後剩下的變異"); ax[1, 2].set_xlabel("r")
save(fig, "curve")
print("±45°，剩餘變異 r=1,2,4,8：", [round(e[k - 1], 4) for k in rr]); value(left1=e[0], left4=e[3], left8=e[7])
