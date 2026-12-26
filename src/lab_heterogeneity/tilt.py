"""同一顆粒子的多張傾斜影像共用一個潛在變數：精度相加。"""
import numpy as np
from _spa import CENTERS, project, random_rotations
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY, RED

def tilts(J, top=60):
    """繞 y 軸的傾斜角 −top…top。"""
    a = np.deg2rad(np.linspace(-top, top, J) if J > 1 else [0.0]); c, s, o = np.cos(a), np.sin(a), 0 * a
    return np.stack([np.stack([c, o, s], -1), np.stack([o, o + 1, o], -1), np.stack([-s, o, c], -1)], 1)

def posterior(y, h, s2):
    """y_j = z h_j + 雜訊，z ~ N(0,1)。y、h：(粒子, 傾角, 像素)。精度與加權和都對傾角相加。"""
    prec = 1 + np.sum(h * h, (1, 2)) / s2
    return np.sum(h * y, (1, 2)) / s2 / prec, 1 / prec

# hide
rng = np.random.default_rng(4); L, n = 24, 800; R = random_rotations(n, rng); D = np.zeros_like(CENTERS); D[1], D[4] = [0, 1.2, .3], [-.9, .8, 0]; Js = [1, 3, 5, 11, 21, 41]; res = {}
def deriv(J):                                                       # 影像對 z 的導數（中央差分）
    Q = np.einsum("jab,nbc->njac", tilts(J), R).reshape(-1, 3, 3); f = lambda q: (project(q, L, centers=CENTERS + .05 * D) - project(q, L, centers=CENTERS - .05 * D)) / .1
    return np.concatenate([f(q) for q in np.array_split(Q, max(1, len(Q) // 800))]).reshape(n, J, -1)
h1 = deriv(1); s2 = float(np.mean(np.sum(h1 ** 2, (1, 2)))) / .5     # 單張影像的平均資訊量是 0.5
z = rng.normal(size=n); out = np.zeros((3, len(Js), 2)); V = {}
for i, J in enumerate(Js):
    h = deriv(J); e = rng.normal(size=h.shape)
    for q, v in ((0, s2), (1, s2 * J / 41)):                         # 每張劑量固定；總劑量固定（等於 41 張的總量）
        m, var = posterior(z[:, None, None] * h + v ** .5 * e, h, v); out[q, i] = np.sqrt(np.mean((m - z) ** 2)), np.sqrt(var.mean()); V[q, J] = var
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
for q, c, l in ((0, BLUE, "每張劑量固定"), (1, ORANGE, "總劑量固定")): ax[0].plot(Js, out[q, :, 0], "o", color=c, label=l); ax[0].plot(Js, out[q, :, 1], "-", color=c, lw=1.5)
ax[0].axhline(out[0, 0, 0], color=GRAY, ls=":", label="把每張傾斜影像當成不同粒子"); ax[0].set_ylim(0, 1); ax[0].set_xlabel("傾斜影像張數"); ax[0].set_ylabel("潛在變數的均方根誤差"); ax[0].legend(fontsize=9)
b = np.linspace(.15, .5, 36); [ax[1].hist(np.sqrt(V[1, J]), b, color=c, histtype="step", lw=1.8, label=f"{J} 張") for J, c in ((1, GRAY), (5, GREEN), (41, ORANGE))]; ax[1].set_xlabel("後驗標準差"); ax[1].set_ylabel("粒子數"); ax[1].set_title("總劑量固定"); ax[1].legend(fontsize=9); save(fig, "tilt")
print("張數  每張固定：模擬／公式   總量固定：模擬／公式   總量固定時最差 5% 粒子的標準差")
for i, J in enumerate(Js): print(f"{J:3d} {out[0,i,0]:10.3f} {out[0,i,1]:7.3f} {out[1,i,0]:14.3f} {out[1,i,1]:7.3f} {np.quantile(np.sqrt(V[1,J]), .95):14.3f}")
value(**{f"d{J}": out[0, i, 0] for i, J in enumerate(Js)}, **{f"t{J}": out[1, i, 0] for i, J in enumerate(Js)}, **{f"w{J}": np.quantile(np.sqrt(V[1, J]), .95) for J in Js})
