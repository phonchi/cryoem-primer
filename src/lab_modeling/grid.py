"""座標取整數的誤差，以及配對半徑多大時亂猜也會配對成功。"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY
from _chain import helix

rng = np.random.default_rng(0)
x = rng.uniform(0, 100, (200000, 3))
fl, ro = np.linalg.norm(np.floor(x) - x, axis=1), np.linalg.norm(np.rint(x) - x, axis=1)
print("轉整數座標的方式     均方根   平均   （體素）")
print(f"無條件捨去  {np.sqrt((fl ** 2).mean()):.3f}  {fl.mean():.3f}")
print(f"四捨五入    {np.sqrt((ro ** 2).mean()):.3f}  {ro.mean():.3f}")

# 取整數之後，相鄰 Cα 的距離與 N–Cα–C 的角度散開多少
dist, ang = [], []
for _ in range(400):
    h = {k: np.rint(v) for k, v in helix(20, rng.uniform(0, 1, 3), rng.uniform(0, 3), rng.uniform(0, 360)).items()}
    dist.append(np.linalg.norm(np.diff(h["CA"], axis=0), axis=1))
    u, v = h["N"] - h["CA"], h["C"] - h["CA"]
    nu = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
    ok = nu > 0                                                   # 兩顆原子落在同一格時角度沒有定義
    ang.append(np.where(ok, np.degrees(np.arccos(np.clip((u * v).sum(1) / np.where(ok, nu, 1), -1, 1))), np.nan))
dist, ang = np.concatenate(dist), np.concatenate(ang)
print(f"取整數後相鄰 Cα 距離 {dist.mean():.2f} ± {dist.std():.2f} Å；鍵角 {np.nanmean(ang):.0f} ± {np.nanstd(ang):.0f} 度，{np.isnan(ang).mean():.1%} 沒有定義")

n, S = 60, 34.0
ca = np.concatenate([helix(20, (S / 2 + dx, S / 2 + dy, S / 2), .1 * dx / 5)["CA"] for dx, dy in ((-5, 0), (5, 0), (0, 8))])


def f1(pred, R):
    """在半徑 R 內做一對一最佳配對。"""
    ok = cdist(pred, ca) <= R
    i, j = linear_sum_assignment(-ok.astype(float))
    return ok[i, j].sum() / (len(pred) + len(ca) - ok[i, j].sum())          # IoU


Rs = np.array([1, 1.5, 2, 2.5, 3, 3.5, 4.2, 5])
lo, hi = ca.min(0) - 2, ca.max(0) + 2
rand = np.array([[f1(rng.uniform(lo, hi, (n, 3)), R) for R in Rs] for _ in range(60)]).mean(0)
near = {s: np.array([[f1(ca + rng.normal(scale=s, size=ca.shape), R) for R in Rs] for _ in range(20)]).mean(0) for s in (.5, 1.5)}
print("\n配對半徑（Å）      ", Rs)
print("隨機點的 IoU       ", np.round(rand, 2))
print("每軸誤差 0.5 Å 的 IoU", np.round(near[.5], 2))
print("每軸誤差 1.5 Å 的 IoU", np.round(near[1.5], 2))
value(dsd=dist.std(), asd=np.nanstd(ang), fl=np.sqrt((fl ** 2).mean()), ro=np.sqrt((ro ** 2).mean()), flm=fl.mean(), rom=ro.mean(), r42=rand[6], r2=rand[2], r15=rand[1], n42=near[1.5][6], n2=near[1.5][2], g2=near[.5][2])

# hide
fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.6))
b = np.linspace(0, 1.75, 60)
ax[0].hist(fl, b, density=True, color=ORANGE, alpha=.6, label="無條件捨去"); ax[0].hist(ro, b, density=True, color=BLUE, alpha=.6, label="四捨五入")
ax[0].set(xlabel="位移（體素）", ylabel="機率密度", title="取整數造成的位移"); ax[0].legend()
ax[1].plot(Rs, near[.5], "o-", color=BLUE, label="每軸誤差 0.5 Å"); ax[1].plot(Rs, near[1.5], "o-", color=GREEN, label="每軸誤差 1.5 Å")
ax[1].plot(Rs, rand, "s-", color=RED, label="同一範圍內的隨機點"); ax[1].axvline(4.2, color=GRAY, ls="--", lw=1.2)
ax[1].set(xlabel="配對半徑（Å）", ylabel="IoU", title="配對半徑與分數", ylim=(0, 1.02)); ax[1].legend(fontsize=9)
save(fig, "grid")
