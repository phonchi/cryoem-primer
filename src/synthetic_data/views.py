"""投影方向要均勻抽樣：cos(tilt) 均勻，不是 tilt 均勻。"""
import numpy as np
from aspire.utils import Rotation
from _lab import plt, save, value, BLUE, ORANGE, GRAY

rng = np.random.default_rng(0); n = 20000
naive = rng.uniform(0, np.pi, n)                                            # 錯：直接對 tilt 均勻
right = np.arccos(rng.uniform(-1, 1, n))                                    # 對：對 cos(tilt) 均勻
asp = Rotation.generate_random_rotations(n, seed=0).angles[:, 1]                            # ASPIRE 的抽樣函數
cap = lambda t: np.mean((t < np.pi / 6) | (t > 5 * np.pi / 6)) * 100        # 落在兩極 30° 以內的比例
# hide
e = 100 * (1 - np.cos(np.pi / 6)); fig, ax = plt.subplots(1, 3, figsize=(10.5, 3)); p = rng.uniform(0, 2 * np.pi, 1500)
for a, t, s in zip(ax, (naive, right), ("tilt 均勻", "cos(tilt) 均勻")): t = t[:1500]; u = np.sin(t) * np.cos(p); a.plot(u, np.cos(t), ".", ms=2.5, color=BLUE); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); a.set_title(s)
b = np.linspace(0, 180, 31); c = (b[1:] + b[:-1]) / 2; w = -np.diff(np.cos(np.radians(b))); [ax[2].plot(c, np.histogram(np.degrees(t), b)[0] / n / w * 2, color=k, label=s) for t, s, k in ((naive, "tilt 均勻", ORANGE), (right, "cos(tilt) 均勻", BLUE))]; ax[2].set_xlabel("tilt（度）"); ax[2].set_title("單位球面積的密度（均勻 = 1）"); ax[2].set_ylim(0, 6); ax[2].legend(fontsize=9)
save(fig, "views"); print(f"落在兩極 30° 以內的比例：理論 {e:.1f}%；tilt 均勻 {cap(naive):.1f}%；cos(tilt) 均勻 {cap(right):.1f}%；ASPIRE {cap(asp):.1f}%")
value(th=e, naive=cap(naive), right=cap(right), asp=cap(asp))
