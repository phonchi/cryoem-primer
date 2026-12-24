"""均勻旋轉與「三個 Euler 角各自均勻」的差別，使用 scipy 的 Rotation。"""
import numpy as np
from scipy.spatial.transform import Rotation
from _lab import plt, save, value, BLUE, ORANGE, GRAY

rng = np.random.default_rng(9); n = 20000
Q = rng.normal(size=(n, 4)); mine = Rotation.from_quat(Q / np.linalg.norm(Q, axis=1, keepdims=True))      # 四維常態除以長度
lib = Rotation.random(n, random_state=1)
wrong = Rotation.from_euler("ZYZ", np.c_[rng.uniform(0, 2 * np.pi, n), rng.uniform(0, np.pi, n), rng.uniform(0, 2 * np.pi, n)])
cap = lambda R: np.mean(np.abs(R.as_matrix()[:, 2, 2]) > np.cos(np.radians(20)))                          # 觀看方向離兩極 20° 以內
print(f"兩極 20° 內的比例：理論 {1 - np.cos(np.radians(20)):.3f}，四元數 {cap(mine):.3f}，scipy {cap(lib):.3f}，Euler 角各自均勻 {cap(wrong):.3f}")
th = np.radians(10); print(f"離單位旋轉 10° 內的比例：理論 1/{np.pi / (th - np.sin(th)):.0f}；平均旋轉角：理論 {np.degrees(np.pi / 2 + 2 / np.pi):.1f}°，模擬 {np.degrees(mine.magnitude().mean()):.1f}°")
# hide
value(cap=1 - np.cos(np.radians(20)), c1=cap(mine), c2=cap(lib), c3=cap(wrong), inv=np.pi / (th - np.sin(th)), ang=np.degrees(mine.magnitude().mean())); fig = plt.figure(figsize=(11, 3.3)); 
for j, (R, t) in enumerate(((mine, "均勻旋轉"), (wrong, "Euler 角各自均勻"))):
    a = fig.add_subplot(1, 3, j + 1); v = R.as_matrix()[:2500, 2]; f = v[:, 0] > 0; a.scatter(v[f, 1], v[f, 2], s=3, color=(BLUE, ORANGE)[j], alpha=.6); a.set_aspect("equal"); a.set_title(t + "：觀看方向"); a.set_xticks([]); a.set_yticks([])
a = fig.add_subplot(1, 3, 3); g = np.linspace(0, np.pi, 200); a.hist(np.degrees(mine.magnitude()), 60, density=True, color=BLUE, alpha=.4, label="模擬"); a.plot(np.degrees(g), (1 - np.cos(g)) / np.pi * np.pi / 180, "k", label="(1 − cos θ)/π"); a.set_xlabel("旋轉角（度）"); a.legend(fontsize=9, loc="upper left"); save(fig, "haar")
# show
