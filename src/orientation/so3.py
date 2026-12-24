"""SO(3) 的均勻取樣：Euler 角等間隔會擠在極點。"""
import numpy as np
from _spa import random_rotations
from _ops import angle, frame, healpix, so3_grid
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY

rng = np.random.default_rng(0)
R = random_rotations(200000, rng)
theta = angle(R, np.eye(3))                                       # 隨機旋轉離單位元的角度
ball = lambda t: (np.radians(t) - np.sin(np.radians(t))) / np.pi  # 角度不超過 t 的比例

test = random_rotations(1500, rng)
def nearest(G):
    G = G.reshape(-1, 3, 3)
    return np.degrees(np.arccos(np.clip(((test.reshape(-1, 9) @ G.reshape(-1, 9).T).max(1) - 1) / 2, -1, 1)))

hp = {ns: so3_grid(ns, 12 * ns) for ns in (1, 2, 4)}              # 方向用 HEALPix，平面內等間隔
a = np.radians(np.arange(0, 360, 15)); b = np.radians(np.arange(7.5, 180, 15))
nu = np.array([[np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)] for t in b for p in a])   # Euler 角每 15° 一格

# hide
fig = plt.figure(figsize=(11.6, 3.3)); g = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1.3, 1.3])
for j, (pts, t) in enumerate(((nu, f"Euler 角等間隔（{len(nu)} 點）"), (healpix(5), f"HEALPix（{len(healpix(5))} 點）"))):
    ax = fig.add_subplot(g[j], projection="3d"); f = pts @ np.array([.6, -.5, .62]) > 0; ax.scatter(*pts[f].T, s=9, color=(ORANGE, BLUE)[j]); ax.set_axis_off(); ax.set_box_aspect((1, 1, 1)); ax.view_init(38, -40); ax.set_title(t, fontsize=11)
ax = fig.add_subplot(g[2]); ax.hist(theta, 90, density=True, color=GRAY, alpha=.6, label="隨機旋轉"); t = np.linspace(0, 180, 200); ax.plot(t, (1 - np.cos(np.radians(t))) / 180, color=BLUE, label="(1−cos θ)/π"); ax.set_xlabel("離單位元的角度（度）"); ax.legend(fontsize=9)
ax = fig.add_subplot(g[3]); d = {k: nearest(v) for k, v in hp.items()}
for (k, v), c in zip(d.items(), (GREEN, ORANGE, BLUE)): ax.hist(v, 40, histtype="step", lw=2, color=c, label=f"{hp[k].reshape(-1, 9).shape[0]:,} 個取向")
ax.set_xlabel("離最近格點的角度（度）"); ax.legend(fontsize=9)
save(fig, "so3")
print("離單位元 ≤ 5°、10°、30° 的比例：模擬", [f"{np.mean(theta < t):.5f}" for t in (5, 10, 30)], "公式", [f"{ball(t):.5f}" for t in (5, 10, 30)])
print("HEALPix 格點　", {hp[k].reshape(-1, 9).shape[0]: f"平均 {v.mean():.1f}°，最大 {v.max():.1f}°" for k, v in d.items()})
value(b5=ball(5), b10=ball(10), inv10=1 / ball(10), m1=d[1].mean(), m2=d[2].mean(), m4=d[4].mean(), x4=d[4].max(), polar=np.mean(abs(nu[:, 2]) > np.cos(np.radians(30))), true=1 - np.cos(np.radians(30)))
