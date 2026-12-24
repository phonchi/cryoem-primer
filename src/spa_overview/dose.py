"""電子計數有多少？Poisson 雜訊下的單張影像。"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE
from _spa import project, random_rotations

rng = np.random.default_rng(5)
L, pixel = 64, 3.0
p = project(random_rotations(1, rng), L)[0]
c = 0.05 * p / p.max()                          # 相對對比：粒子最濃的地方少 5% 的電子
print("電子/Å²   每像素電子   峰值處 c²n   整張影像的 SNR")
rows = []
for dose in (1, 20, 50, 1000):
    mean = dose * pixel ** 2 * (1 - c)          # 每個像素的期望電子數
    count = rng.poisson(mean)
    s = mean - mean.mean()
    snr = s.var() / mean.mean()                 # Poisson 變異數等於平均
    rows.append((dose, count, snr))
    print(f"{dose:6d} {dose * pixel ** 2:12.0f} {0.05 ** 2 * dose * pixel ** 2:12.3f} {snr:14.4f}")
# hide
value(peak20=.05**2*180, snr20=rows[1][2], snr50=rows[2][2], snr1000=rows[3][2])
fig, ax = plt.subplots(1, 5, figsize=(11, 2.6))
show(ax[0], -c, "期望影像")
for a, (d, im, s) in zip(ax[1:], rows): show(a, im, f"{d} e⁻/Å²，SNR {s:.2g}")
save(fig, "dose")
