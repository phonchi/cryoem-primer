"""角度誤差相當於乘上一個隨頻率衰減的包絡：模擬與公式。"""
import numpy as np
from _spa import random_rotations, volume
from _ops import disc, ft2, ft3, images, molecule, shells, solve
from _ref import rotvec
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY

rng = np.random.default_rng(1)
L, n = 32, 1000; mol = molecule(); V = volume(L, *mol); R = random_rotations(n, rng)
Y = ft2(images(R, L, mol)) * disc(L)                                     # 沒有雜訊，只看角度誤差
r2 = np.sum(V * sum(a ** 2 for a in np.meshgrid(*[np.arange(L) - 16.0] * 3, indexing="ij"))) / V.sum()   # 密度加權的平均半徑平方

def blurred(sd):
    """每個旋轉軸加上標準差 sd（度）的誤差後重建。"""
    return solve(Y, rotvec(rng.normal(scale=np.radians(sd), size=(n, 3))) @ R, lam=1.0, iters=30)

sds = (2, 4, 8); maps = {sd: blurred(sd) for sd in (0,) + sds}
k = np.arange(16) / L
predict = lambda sd: np.exp(-2 * np.pi ** 2 * k ** 2 * np.radians(sd) ** 2 * 2 * r2 / 3)       # exp(-2π²k²σ²·⅔<r²>)
# hide
s = shells(L).ravel(); F0 = ft3(maps[0]).ravel(); f = lambda w: np.bincount(s, w)[:16]
ratio = {sd: f((ft3(maps[sd]).ravel() * F0.conj()).real) / f(abs(F0) ** 2) for sd in sds}
fig, ax = plt.subplots(1, 5, figsize=(12.6, 2.8), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.6]})
for a, sd in zip(ax, (0,) + sds): show(a, maps[sd][16], f"每軸誤差 {sd}°", vmin=-.1 * V.max(), vmax=V[16].max())
for sd, c in zip(sds, (GREEN, BLUE, ORANGE)): ax[4].plot(ratio[sd][:15], "o", color=c, ms=4, label=f"{sd}°"); ax[4].plot(predict(sd)[:15], color=c)
ax[4].set_xlabel("頻率殼層"); ax[4].set_ylabel("保留的振幅"); ax[4].legend(fontsize=9); ax[4].set_ylim(0, 1.05)
save(fig, "angstep")
print(f"均方根半徑 {np.sqrt(r2):.1f} 像素"); print("殼　", *[f"{sd}° 模擬／公式　　" for sd in sds])
for j in (4, 8, 12): print(f"{j:2d}　", "　　".join(f"{ratio[sd][j]:.2f} / {predict(sd)[j]:.2f}" for sd in sds))
value(r=np.sqrt(r2), **{f"s{sd}": ratio[sd][8] for sd in sds}, **{f"p{sd}": predict(sd)[8] for sd in sds})
