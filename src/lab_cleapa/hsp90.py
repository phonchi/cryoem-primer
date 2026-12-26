"""CLEAPA 公開的 Hsp90 潛在座標：重算距離指標，並重跑一次路徑搜尋。"""
import io, os, pickle
from pathlib import Path
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY, PURPLE
from _path import knn, cleapa, node_energy

ROOT = Path(os.environ["CLEAPA_REPO"]) / "hsp90"         # github.com/tengyulin/energy_aware_pathfinding

class NumpyOnly(pickle.Unpickler):
    """別人給的 pickle 只准還原 numpy 陣列。"""
    def find_class(self, module, name):
        if (module, name) in {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype")}:
            return getattr(np, name) if module == "numpy" else np.core.multiarray._reconstruct
        raise pickle.UnpicklingError(f"{module}.{name}")

z = NumpyOnly(io.BytesIO((ROOT / "z_8/z.49.pkl").read_bytes())).load()      # 56,000 × 8
occ = np.load(ROOT / "noise_occ_1120.npy").astype(int)                       # 20 × 20 的比例圖
label = np.repeat(np.repeat(np.arange(1, 401), occ.T.ravel()), 50)           # 每張密度圖 50 張投影
state = lambda x, y: 20 * (x - 1) + y
near = lambda p: np.argmin(((z - p) ** 2).sum(1))
center = lambda x, y: near(z[label == state(x, y)].mean(0))
truth = [center(x, 5) for x in range(5, 16)] + [center(15, y) for y in range(5, 17)]
s, t, g = truth[0], truth[-1], center(15, 5)

def report(path):
    D = np.linalg.norm(z[truth][:, None] - z[path][None], axis=2)
    d = np.linalg.norm(z[path] - z[g], axis=1).min()
    return d, D.min(1).sum() / (len(truth) - 2), max(D.min(1).max(), D.min(0).max())

names = {"default": "GT-o", "quantile": "GT-q", "polaris": "2D MEP", "eng": "能量權重"}
paths = {k: np.loadtxt(ROOT / f"paths/{k}.txt").astype(int) for k in names}
geo = knn(z, 50)
runs = cleapa(z, s, t, geo=geo)
best = min(runs, key=lambda r: r[3])
E, _ = node_energy(geo[0], best[0])
cost = lambda p: E[p].sum() - (E[p[0]] + E[p[-1]]) / 2                      # 沿路徑相加的邊權重
# hide
emb = np.load(ROOT / "dens_emb.npy")
fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.2))
ax[0].plot(*emb[::4].T, ".", ms=1, color="#c9d1dc", rasterized=True)
for k, c, m in (("default", PURPLE, "v"), ("quantile", ORANGE, "x"), ("polaris", GRAY, "*"), ("eng", BLUE, "o")):
    ax[0].plot(*emb[paths[k]].T, color=c, marker=m, ms=4, lw=1.4, label=names[k])
ax[0].plot(*emb[truth].T, color=RED, lw=2.2, label="模擬設定的路徑"); ax[0].legend(fontsize=8.5, loc="lower left"); ax[0].set_xlabel("densMAP 1"); ax[0].set_ylabel("densMAP 2")
R = {k: report(p) for k, p in paths.items()}
x = np.arange(3)
for i, (k, c) in enumerate((("default", PURPLE), ("quantile", ORANGE), ("polaris", GRAY), ("eng", BLUE))):
    ax[1].bar(x + (i - 1.5) * .2, R[k], .19, color=c, label=names[k])
ax[1].set_xticks(x, ["到過渡態", "平均", "最大"]); ax[1].set_ylabel("八維潛在空間的距離"); ax[1].set_ylim(0, 4.6); ax[1].legend(fontsize=9, ncol=2)
save(fig, "hsp90")
print("方法        過渡態距離   平均距離   最大距離   點數")
for k in names: print(f"{names[k]:<8s}" + "".join(f"{v:10.3f}" for v in R[k]) + f"{len(paths[k]):8d}")
r = report(best[2]); print("重跑        " + "".join(f"{v:10.3f}" for v in r) + f"{len(best[2]):8d}")
print("\n  q   零能量比例")
for a, b, p, m in runs: print(f"{a:.1f}   {b:.4f}" + ("" if p is None else f"   準則 {m:.4f}"))
print(f"\nq = {best[0]:.1f} 時的總成本：公開路徑 {cost(paths['eng']):.6f}，重跑 {cost(best[2]):.6f}")
print(f"兩條路徑能量恰為 0 的點：{(E[paths['eng']] == 0).sum()} 與 {(E[best[2]] == 0).sum()}")
value(n=len(z), q=best[0], **{f"{k}{j}": R[k][j] for k in names for j in range(3)}, r0=r[0], r1=r[1], r2=r[2], c0=cost(paths["eng"]), c1=cost(best[2]), n0=len(paths["eng"]), n1=len(best[2]), zz0=(E[paths["eng"]] == 0).sum(), zz1=(E[best[2]] == 0).sum())
