"""夾角中心怎麼從 90 度移到 60 度，振幅不齊時又會更低。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY
from _est import angles, ball

N, k = 1000, 10
rng = np.random.default_rng(0)
dims = [2, 5, 10, 20, 50, 100, 200, 400]
mean, spread = zip(*[(lambda a: (a.mean(), a.std(1).mean()))(angles(ball(N, d, rng), k)) for d in dims])
sig = np.array([0, .1, .2, .3, .4, .5])                       # x = e^{σg} z，z 是 20 維常態
amp = [angles(np.exp(s * rng.normal(size=(N, 1))) * rng.normal(size=(N, 20)), k).mean() for s in sig]
# hide
fig, ax = plt.subplots(1, 3, figsize=(11.4, 3.5)); g = np.rad2deg
ax[0].semilogx(dims, g(mean), "o-", color=BLUE); ax[0].axhline(90, color=GRAY, ls="--"); ax[0].axhline(60, color=RED, ls="--"); ax[0].set_ylim(50, 95); ax[0].text(60, 91, "局部極限 90°", color=GRAY); ax[0].text(2, 56.5, "高維極限 60°", color=RED)
ax[0].set_xlabel("維度（球內均勻，1,000 點）"); ax[0].set_ylabel("平均夾角（度）")
ax[1].loglog(dims, g(spread), "o-", color=BLUE); ax[1].loglog(dims, g(1 / np.sqrt(np.array(dims))), color=GRAY, ls="--", label=r"$1/\sqrt{m}$"); ax[1].set_xlabel("維度"); ax[1].set_ylabel("夾角的標準差（度）"); ax[1].legend()
ax[1].set_yticks([3, 10, 30], ["3", "10", "30"]); ax[1].minorticks_off()
ax[2].plot(sig, g(amp), "o-", color=ORANGE); ax[2].set_xlabel("振幅的對數標準差"); ax[2].set_ylabel("平均夾角（度）"); ax[2].set_title("維度固定為 20")
save(fig, "angle")
print("維度   平均夾角   標準差（度）")
for d, a, b in zip(dims, mean, spread): print(f"{d:4d} {g(a):9.1f} {g(b):9.1f}")
print("\n振幅不齊 σ   平均夾角（維度 20）")
for s, a in zip(sig, amp): print(f"{s:8.1f} {g(a):12.1f}")
value(m2=g(mean[0]), m20=g(mean[3]), m400=g(mean[-1]), a0=g(amp[0]), a5=g(amp[-1]))
