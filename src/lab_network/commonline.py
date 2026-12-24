"""共通線：兩張投影的中央截線在交線上相等"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, RED, GRAY
from _cl import conformations, particles, lines, line_dist

V = conformations(2)
Y, clean, R = particles([0, 0, 1], None, V, seed=4)           # 前兩張同構形，第三張另一構形
A = 180; P = lines(clean, A=A, kmax=8)

def predicted(Ri, Rj):
    """交線方向 = 兩個投影方向的外積，換到各自影像座標的角度（度）。"""
    c = np.cross(Ri[:, 2], Rj[:, 2]); c /= np.linalg.norm(c)
    ai, aj = Ri.T @ c, Rj.T @ c
    return np.rad2deg(np.arctan2(ai[1], ai[0])), np.rad2deg(np.arctan2(aj[1], aj[0]))

def pair_map(Pi, Pj):
    """A×2A 的差距表；後半是把第二條線反向（取共軛）。"""
    Q = np.concatenate([Pj, Pj.conj()]); return (np.abs(Pi[:, None] - Q[None]) ** 2).sum(2)

for a, b, name in ((0, 1, "same"), (0, 2, "diff")):
    M = pair_map(P[a], P[b]); i, j = np.unravel_index(M.argmin(), M.shape)
    best = [(s * u) % 360 for s in (1,) for u in predicted(R[a], R[b])]
    flip = 180 if best[0] >= 180 else 0; best = [(u + flip) % 360 for u in best]
    print(name, "搜尋到的角度", i, j, "  由旋轉算出", np.round(best, 1), "  最小差距", f"{M.min():.2e}", "  中位數", f"{np.median(M):.2e}")
    value(**{name + "min": M.min(), name + "med": float(np.median(M)), name + "i": int(i), name + "j": int(j), name + "pi": best[0], name + "pj": best[1]})
# hide
fig, ax = plt.subplots(1, 4, figsize=(12, 3.1), gridspec_kw=dict(width_ratios=[1, 1, 1.9, 1.7]))
M = pair_map(P[0], P[1]); i, j = np.unravel_index(M.argmin(), M.shape); c = 16; r = np.array([-14, 14])
for q, a, t in ((0, i, "影像 1"), (1, j, "影像 2")):
    show(ax[q], clean[q], t); th = np.deg2rad(a); ax[q].plot(c + r * np.cos(th), c + r * np.sin(th), color=RED, lw=1.8)
im = ax[2].imshow(np.log10(M), aspect="auto", cmap="viridis", origin="lower", extent=[0, 360, 0, 180]); ax[2].plot(j, i, "o", mfc="none", mec=RED, ms=11, mew=2)
ax[2].set_xlabel("影像 2 的截線角度"); ax[2].set_ylabel("影像 1 的截線角度"); ax[2].set_title("每一對截線的差距（log10）"); fig.colorbar(im, ax=ax[2], fraction=.05)
M2 = pair_map(P[0], P[2]); i2, j2 = np.unravel_index(M2.argmin(), M2.shape); Q = np.concatenate([P[1], P[1].conj()]); Q2 = np.concatenate([P[2], P[2].conj()]); k = np.arange(1, 9)
ax[3].plot(k, np.abs(P[0][i] - Q[j]), "o-", color=BLUE, label="同構形"); ax[3].plot(k, np.abs(P[0][i2] - Q2[j2]), "s-", color=ORANGE, label="不同構形")
ax[3].set_xlabel("頻率"); ax[3].set_title("最相近那一對截線的差"); ax[3].legend(fontsize=9)
save(fig, "commonline")
