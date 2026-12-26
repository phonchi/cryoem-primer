"""重建的變異數：公式與 40 次重複模擬對照。"""
import numpy as np
from _spa import random_rotations
from _ops import At, disc, ft2, ft3, shell_filter, shells, solve
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY

rng = np.random.default_rng(4)
L, n, sigma, reps = 24, 300, 1.0, 40
R = random_rotations(n, rng)
near = R[np.abs(R[:, 2, 2]) > 0.7]                                  # 只留下投影方向靠近 z 軸的角度
near = np.concatenate([near] * 5)[:n]
s = shells(L); k = np.maximum(np.arange(L // 2), 0.5)
Dk = n * L / (2 * k)                                                # 投影方向均勻時每殼的資料精度
lam = Dk[6] * np.ones(L // 2)                                       # 固定的 Tikhonov 參數，只為示範

def replicate(R, lam):
    """純雜訊資料重建 reps 次，回傳所有重建。"""
    return np.stack([solve(ft2(rng.normal(scale=sigma, size=(n, L, L))), R, lam=lam, iters=25) for _ in range(reps)])

ls, tik, biased = replicate(R, 0.0), replicate(R, lam), replicate(near, lam)
formula_ls = sigma ** 2 / Dk                                        # σ² (A*A)⁻¹
formula_tik = sigma ** 2 * Dk / (Dk + lam) ** 2                     # σ² M⁻¹ A*A M⁻¹

# hide
def shell_power(stack): return np.mean([np.bincount(s.ravel(), abs(ft3(u)).ravel() ** 2)[:L // 2] for u in stack], 0) / np.bincount(s.ravel())[:L // 2]
p1, p2 = shell_power(ls), shell_power(tik); x = np.arange(1, L // 2)
half = np.mean([shell_power([(a - b) / 2]) for a, b in zip(ls[::2], ls[1::2])][:1], 0)
fig, ax = plt.subplots(1, 4, figsize=(11.6, 3), gridspec_kw={"width_ratios": [1.6, 1, 1, 1]})
ax[0].plot(x, p1[1:], "o", color=ORANGE, label="最小平方（模擬）"); ax[0].plot(x, formula_ls[1:], color=ORANGE, label="σ²/D")
ax[0].plot(x, p2[1:], "s", color=BLUE, label="Tikhonov（模擬）"); ax[0].plot(x, formula_tik[1:], color=BLUE, label="σ²D/(D+λ)²"); ax[0].legend(fontsize=8.5); ax[0].set_xlabel("頻率殼層"); ax[0].set_ylabel("雜訊功率")
v1, v2 = tik.var(0), biased.var(0); Pf = np.mean([abs(ft3(u)) ** 2 for u in biased], 0); m = v1.max()
show(ax[1], v1[:, L // 2], "投影方向均勻：變異數", vmin=0, vmax=m); show(ax[2], v2[:, L // 2], "偏向 z：變異數", vmin=0, vmax=m); show(ax[3], np.where(s < L // 2, Pf, 0)[:, L // 2], "偏向 z：雜訊功率譜", cmap="Blues")
ax[1].set_xlabel("x"); ax[1].set_ylabel("z"); ax[3].set_xlabel("kx"); ax[3].set_ylabel("kz")
save(fig, "variance")
r1, r2 = p1[2:] / formula_ls[2:], p2[2:] / formula_tik[2:]
rho = np.arange(L) - L // 2; rr = np.sqrt(sum(a ** 2 for a in np.meshgrid(rho, rho, rho, indexing="ij")))
print(f"模擬／公式（第 2 到 11 殼）　最小平方 {r1.min():.2f}–{r1.max():.2f}　Tikhonov {r2.min():.2f}–{r2.max():.2f}")
print(f"實空間變異數：中心（半徑 3 內）／邊緣（半徑 9–11） = {v1[rr < 3].mean() / v1[(rr > 9) & (rr < 11)].mean():.2f}")
c = L // 2; print(f"偏向 z 時，第 8 殼的雜訊功率：沿 kx {Pf[c, c, [c - 8, c + 8]].mean():.2e}　沿 kz {Pf[[c - 8, c + 8], c, c].mean():.2e}")
value(r1min=r1.min(), r1max=r1.max(), r2min=r2.min(), r2max=r2.max(), centre=v1[rr < 3].mean() / v1[(rr > 9) & (rr < 11)].mean(), kx=Pf[c, c, [c - 8, c + 8]].mean(), kz=Pf[[c - 8, c + 8], c, c].mean())
