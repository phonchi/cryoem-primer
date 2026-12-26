"""投影方向與構形，哪一個在二維影像裡造成比較多變異？"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GRAY
from _spa import CENTERS, project, random_rotations

def conform(s):
    """第 4、6 顆球繞 y 軸轉 s 弧度，其他不動。"""
    c = np.repeat(CENTERS[None], len(s), 0); co, si = np.cos(s), np.sin(s)
    for j in (3, 5):
        x, zz = CENTERS[j, 0], CENTERS[j, 2]
        c[:, j, 0], c[:, j, 2] = co * x + si * zz, -si * x + co * zz
    return c

rng = np.random.default_rng(2); L, nv, nc = 32, 400, 24
R = random_rotations(nv, rng)                                   # 400 個方向
s = rng.uniform(-.6, .6, nc); C = conform(s)                    # 24 個構形
X = np.stack([project(np.repeat(r[None], nc, 0), L, centers=C) for r in R]).reshape(nv, nc, -1)
m_R = X.mean(1)                                                 # 固定方向，對構形平均
total = X.reshape(-1, L * L).var(0).sum()
view = m_R.var(0).sum()                                         # Cov_R( A_R μ ) 的跡
conf = X.var(1).mean(0).sum()                                   # E_R[ A_R Σ_V A_Rᵀ ] 的跡
print(f"總變異 {total:.1f} = 方向 {view:.1f} + 構形 {conf:.1f}（差 {total - view - conf:.1e}）；構形占 {conf/total:.1%}")

# hide
r2 = lambda y, G: 1 - np.sum((y - G @ np.linalg.lstsq(G, y, rcond=None)[0]) ** 2) / np.sum((y - y.mean()) ** 2)
F = X.reshape(-1, L * L); F = F - F.mean(0); U, S, Vt = np.linalg.svd(F[::4], full_matrices=False)
sc = F @ Vt[:10].T; vv = np.repeat(np.arange(nv), nc)
frac = [np.var([sc[vv == v, j].mean() for v in range(nv)]) / sc[:, j].var() for j in range(10)]
one = X[0] - X[0].mean(0); u1, s1, v1 = np.linalg.svd(one, full_matrices=False)
rho = abs(np.corrcoef(u1[:, 0], s)[0, 1])
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3))
ax[0].bar(["投影方向", "構形"], [view / total, conf / total], color=[GRAY, BLUE], width=.55); ax[0].set_title("占總變異的比例"); ax[0].set_ylim(0, 1)
ax[1].bar(np.arange(1, 11), frac, color=GRAY, label="方向"); ax[1].bar(np.arange(1, 11), 1 - np.array(frac), bottom=frac, color=BLUE, label="構形")
ax[1].set_ylim(0, 1.28); ax[1].legend(ncol=2, fontsize=9, loc="upper center"); ax[1].set_title("前 10 個二維主成分的變異來源"); ax[1].set_xlabel("主成分"); ax[1].set_xticks([1, 4, 7, 10])
ax[2].plot(np.degrees(s), u1[:, 0] * s1[0], "o", color=ORANGE); ax[2].set_title("只看同一個方向時的第一主成分"); ax[2].set_xlabel("真實轉角（度）")
save(fig, "viewconf")
print("前 10 個主成分中，來自方向的比例：", np.round(frac, 2)); print(f"固定方向後，第一主成分與轉角的相關 {rho:.3f}")
value(view=view / total, conf=conf / total, fmin=min(frac), rho=rho)
