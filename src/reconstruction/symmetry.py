"""C4 對稱：一張影像當四張用；對稱加錯時會抹掉不對稱的部分。"""
import numpy as np
from _spa import random_rotations, rot_z, volume
from _ops import disc, fsc, ft2, images, shell_filter, solve
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, PURPLE

rng = np.random.default_rng(2)
L = 32; g = rot_z(np.arange(4) * np.pi / 2)                          # C4 群，軸是 z
unit = np.array([[7.5, 0, 0], [5.5, 2.5, 4], [8.5, 1, -4], [4, -1, -7], [9, 3, 1.5]])
c4 = np.concatenate([unit @ q.T for q in g]); w = np.full(20, 1.2); a = np.ones(20)
extra = np.array([[11.5, 1, 4], [11, 3.5, -2.0]])                    # 只掛在一個次單元上的配體
tagged = (np.r_[c4, extra], np.full(22, 1.2), np.ones(22))

def expand(Y, R):
    """V(g r) = V(r) 時，旋轉 R 和 R gᵀ 產生同一張影像。"""
    return np.repeat(Y, 4, 0), (R[:, None] @ g.transpose(0, 2, 1)[None]).reshape(-1, 3, 3)

def data(n, mol):
    R = random_rotations(n, rng); y = images(R, L, mol)
    return ft2(y + rng.normal(scale=np.sqrt(y.var() / 0.4), size=y.shape)) * disc(L), R

lam = 100.0
Y, R = data(150, (c4, w, a)); U1 = solve(Y, R, lam=lam); U4 = solve(*expand(Y, R), lam=4 * lam)
Y6, R6 = data(600, (c4, w, a)); U600 = solve(Y6, R6, lam=4 * lam)
Yt, Rt = data(600, tagged); T1 = solve(Yt, Rt, lam=4 * lam); T4 = solve(*expand(Yt, Rt), lam=16 * lam)

# hide
V = volume(L, c4, w, a); Vt = volume(L, *tagged); z = L // 2 + 4
fig, ax = plt.subplots(1, 5, figsize=(12, 2.8), gridspec_kw={"width_ratios": [1.6, 1, 1, 1, 1]}); x = np.arange(1, 16)
f = {t: fsc(u, V) for t, u in (("150 張，不用對稱", U1), ("150 張，C4", U4), ("600 張，不用對稱", U600))}
for (t, y), c, ls in zip(f.items(), (ORANGE, BLUE, GREEN), ("-", "-", "--")): ax[0].plot(x, y[1:], ls, color=c, label=t)
ax[0].legend(fontsize=8.5, loc="lower left"); ax[0].set_xlabel("頻率殼層"); ax[0].set_title("和真值的 FSC"); ax[0].set_ylim(-.05, 1.05)
for q, u, t in zip(ax[1:], (U1, U4, T1, T4), ("150 張，C1", "150 張，C4", "有配體，C1", "有配體，硬加 C4")): show(q, u[z], t, vmin=-.2, vmax=1.1)
save(fig, "symmetry")
p = lambda u, i: float(u[tuple(np.rint(extra[i][::-1]).astype(int) + L // 2)])
print("第 10 殼的 FSC：", "　".join(f"{t} {y[10]:.2f}" for t, y in f.items()))
print(f"配體位置的密度：真值 {p(Vt, 0):.2f}　C1 {p(T1, 0):.2f}　硬加 C4 {p(T4, 0):.2f}")
v = list(f.values()); value(a=v[0][10], b=v[1][10], c=v[2][10], lt=p(Vt, 0), l1=p(T1, 0), l4=p(T4, 0))
