"""隨機兩個旋轉的夾角分布：為什麼配對要分層抽。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, RED, GRAY
from _rep import random_quat

rng = np.random.default_rng(0)
p, q = random_quat(200000, rng), random_quat(200000, rng)
a = 2 * np.arccos(np.clip(np.abs((p * q).sum(1)), 0, 1))
theory = lambda t: (1 - np.cos(t)) / np.pi
# hide
fig, ax = plt.subplots(figsize=(5.8, 3.3)); t = np.linspace(0, np.pi, 200)
ax.hist(np.rad2deg(a), 90, density=True, color="#cfdaf2", label="隨機配對"); ax.plot(np.rad2deg(t), theory(t) * np.pi / 180, color=BLUE, label=r"$(1-\cos\alpha)/\pi$")
ax.set_xticks([0, 60, 120, 180]); ax.set_xlabel("兩個旋轉的夾角（度）"); ax.set_ylabel("密度"); ax.legend(fontsize=9); save(fig, "pairs")
m, near = np.rad2deg(a.mean()), np.mean(a < np.pi / 6)
print(f"平均夾角 {m:.1f} 度，理論 {np.rad2deg(np.pi/2 + 2/np.pi):.1f} 度\n夾角小於 30 度的配對 {near:.2%}，理論 {(np.pi/6 - .5)/np.pi:.2%}")
value(m=m, near=near)
