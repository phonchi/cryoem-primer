"""要估共變異數，每一對頻率都得同時出現在某張影像裡。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
rng = np.random.default_rng(0); unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
def views(kind, n):
    """投影方向（切片的法向量）。"""
    if kind == "均勻": return unit(rng.normal(size=(n, 3)))
    if kind == "單軸傾斜": t = rng.uniform(0, 2 * np.pi, n); return np.stack([np.cos(t), 0 * t, np.sin(t)], 1)
    return unit(np.stack([0 * np.ones(n), 0 * np.ones(n), np.ones(n)], 1) + .25 * rng.normal(size=(n, 3)))
def coverage(nv, tol, m=4000):
    """隨機頻率（或頻率對）落在某張切片 tol 弧度以內的比例。"""
    a, b = unit(rng.normal(size=(m, 3))), unit(rng.normal(size=(m, 3))); A, B = np.abs(a @ nv.T) < tol, np.abs(b @ nv.T) < tol
    return A.any(1).mean(), (A & B).any(1).mean()
# hide
ns = [30, 100, 300, 1000, 3000, 10000]; tol = 1 / 16; kinds = ["均勻", "單軸傾斜", "集中在一個方向"]
C = {k: np.array([coverage(views(k, n), tol) for n in ns]) for k in kinds}
fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
for j, t in enumerate(("單一頻率（重建）", "一對頻率（共變異數）")):
    for k, c in zip(kinds, (BLUE, ORANGE, GREEN)): ax[j].semilogx(ns, C[k][:, j], "o-", color=c, label=k)
    ax[j].set_ylim(-.03, 1.05); ax[j].set_title(t); ax[j].set_xlabel("影像張數")
ax[0].set_ylabel("被看到的比例"); ax[0].legend(fontsize=9)
N = views("均勻", 400000); th = np.linspace(.15, np.pi - .15, 14); e = .03
mc = [np.mean((abs(N[:, 0]) < e) & (abs(N @ np.array([np.cos(t), np.sin(t), 0])) < e)) / (2 * e) ** 2 for t in th]
tt = np.linspace(.12, np.pi - .12, 200); ax[2].plot(np.degrees(tt), 1 / (2 * np.pi * np.sin(tt)), color=GRAY, label=r"$1/(2\pi\,\sin\theta)$"); ax[2].plot(np.degrees(th), mc, "o", color=BLUE, label="模擬")
ax[2].set_title("一對單位頻率同時被看到的密度"); ax[2].set_xlabel("兩個頻率的夾角（度）"); ax[2].legend(); save(fig, "pairs")
for k in kinds: print(f"{k}：10,000 張時，單一頻率 {C[k][-1,0]:.2f}、成對頻率 {C[k][-1,1]:.2f}")
print("密度的模擬／理論：", np.round(np.array(mc) * 2 * np.pi * np.sin(th), 2)); i = ns.index(1000)
value(u1=C["均勻"][-1, 0], u2=C["均勻"][-1, 1], s1=C["單軸傾斜"][-1, 0], s2=C["單軸傾斜"][-1, 1], c1=C["集中在一個方向"][-1, 0], c2=C["集中在一個方向"][-1, 1], u100=C["均勻"][1, 0], p100=C["均勻"][1, 1], tol=float(np.degrees(tol)))
