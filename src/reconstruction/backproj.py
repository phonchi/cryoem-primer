"""反投影、加權反投影與最小平方，用同一批影像比較。"""
import numpy as np
from _spa import random_rotations, volume
from _ops import At, disc, fsc, ft2, ft3, images, molecule, shell_filter, shells, solve
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY

rng = np.random.default_rng(1)
L, n = 32, 600; mol = molecule(); V = volume(L, *mol); R = random_rotations(n, rng)
y = images(R, L, mol); sigma = np.sqrt(y.var() / 2.0)
Y = ft2(y + rng.normal(scale=sigma, size=y.shape)) * disc(L)

k = np.maximum(np.arange(L // 2), 0.5)
bp = At(Y, R)                                        # 只做反投影
wbp = shell_filter(bp, 2 * k / (n * L))              # 除以取樣密度 nL/(2|k|)
ls = solve(Y, R)                                     # 解正規方程式

# hide
s = shells(L).ravel(); tr = shell_filter(V, np.ones(L // 2)); rad = lambda U: np.bincount(s, abs(ft3(U)).ravel() ** 2)[:16] ** .5
fig, ax = plt.subplots(1, 5, figsize=(12.5, 2.9), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.45]})
for a, U, t in zip(ax, (tr, bp, wbp, ls), ("真值", "反投影", "加權反投影", "最小平方")): show(a, U[16], t)
for U, c, t in ((bp / (n * L), ORANGE, "反投影 / nL"), (wbp, GREEN, "加權反投影"), (ls, BLUE, "最小平方")):
    ax[4].semilogy(np.arange(1, 16), (rad(U) / rad(tr))[1:], color=c, label=t)
ax[4].semilogy(np.arange(1, 16), 1 / (2 * np.arange(1, 16)), ":", color=GRAY, label="1/(2|k|)")
ax[4].set_xlabel("頻率殼層"); ax[4].set_ylabel("振幅／真值"); ax[4].legend(fontsize=8); ax[4].set_ylim(.004, 6)
save(fig, "backproj")
err = lambda U: np.linalg.norm(U - tr) / np.linalg.norm(tr)
best = np.vdot(bp, tr) / np.vdot(bp, bp)
F = {t: fsc(U, V) for t, U in (("bp", bp), ("wbp", wbp), ("ls", ls))}
print("相對誤差　反投影（縮放到最佳） %.2f　加權反投影 %.2f　最小平方 %.2f" % (err(best * bp), err(wbp), err(ls)))
print("第 12 殼的 FSC　", {t: round(float(f[12]), 2) for t, f in F.items()})
value(ebp=err(best * bp), ewbp=err(wbp), els=err(ls), f12bp=F["bp"][12], f12wbp=F["wbp"][12], f12ls=F["ls"][12])
