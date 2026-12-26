"""潛在座標變形與座標誤差：同一批構形，能量高低與能障都會變。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY
from _land import A, B, C, W, M, S, energy, grad, sample, string_method

a = .4
fwd = lambda x: np.stack([x[..., 0], x[..., 1] * np.exp(-a * (x[..., 0] - 1.5))], -1)     # z = g(x)
inv = lambda z: np.stack([z[..., 0], z[..., 1] * np.exp(a * (z[..., 0] - 1.5))], -1)
logdet = lambda x: -a * (x[..., 0] - 1.5)                                                # log|det J|
Fz = lambda z: energy(inv(z)) + logdet(inv(z)) - logdet(A)                                # z 座標的能量
gz = lambda z, h=1e-4: np.stack([(Fz(z + h * e) - Fz(z - h * e)) / (2 * h) for e in np.eye(2)], -1)

u = np.linspace(0, 1, 60)[:, None]
start = np.where(u < .5, A + 2 * u * (C - A), C + (2 * u - 1) * (B - C))
px = string_method(start, grad)                                # 用 F_x 找的路徑
pz = inv(string_method(fwd(start), gz))                        # 用 F_z 找的路徑，換回 x

# 潛在座標帶有獨立誤差 τ：高斯成分的變異數變成 s² + τ²
def blurred(q, tau):
    s = np.sqrt(S ** 2 + tau ** 2); d = (q[..., None, :] - M) / s
    return -np.log((W / (2 * np.pi * s.prod(1)) * np.exp(-.5 * (d ** 2).sum(-1))).sum(-1))
taus = np.linspace(0, .6, 13)
seg = A + np.linspace(0, 1, 400)[:, None] * (C - A)
bar = np.array([blurred(seg, t).max() - blurred(A, t) for t in taus])
# hide
x = sample(4000, np.random.default_rng(5)); z = fwd(x)
fig, ax = plt.subplots(1, 3, figsize=(11.4, 3.5)); arc = np.linspace(0, 1, 60)
ax[0].plot(*z.T, ".", ms=2, color=GRAY, alpha=.5); ax[0].plot(*fwd(px).T, color=BLUE, label="用 $F_x$ 找"); ax[0].plot(*fwd(pz).T, color=ORANGE, ls="--", label="用 $F_z$ 找")
ax[0].set_ylim(-1.8, 3.6); ax[0].set_xlabel("$z_1$"); ax[0].set_ylabel("$z_2$"); ax[0].legend(fontsize=9, loc="upper left"); ax[0].set_title("變形後的座標")
for p, s in ((A, "A"), (B, "B"), (C, "C")): ax[0].text(*(fwd(p) + [.12, -.75]), s, weight="bold", size=13)
ax[1].plot(arc, energy(px), color=BLUE, label="$F_x$"); ax[1].plot(arc, Fz(fwd(px)), color=ORANGE, label="$F_z$"); ax[1].legend(fontsize=9); ax[1].set_xlabel("沿同一條路徑，A 到 B"); ax[1].set_ylabel("能量（kT）"); ax[1].set_title("同一批構形，兩種能量")
ax[2].plot(taus, bar, "o-", color=BLUE); ax[2].set_xlabel("座標誤差 τ"); ax[2].set_ylabel("A 到 C 的能障（kT）"); ax[2].set_ylim(0, 2); ax[2].set_title("座標誤差把能障抹平")
save(fig, "warp")
P = np.array([A, C, B]); f0 = energy(P); f1 = Fz(fwd(P)); ma, mb = energy(px).max(), Fz(fwd(px)).max()
print("狀態       A       C       B    路徑最高點"); print("F_x " + "".join(f"{v:8.2f}" for v in f0) + f"{ma:12.2f}"); print("F_z " + "".join(f"{v:8.2f}" for v in f1) + f"{mb:12.2f}")
dev = np.linalg.norm(px[:, None] - pz[None], axis=2).min(1).max()
print(f"兩條路徑換回 x 座標後的最大距離：{dev:.3f}")
print("A→C 的能障：" + "，".join(f"τ={t:.1f} 時 {b:.2f}" for t, b in zip(taus[::4], bar[::4])))
value(dcz=-f1[1], bz=f1[2], ca=f0[1], cz=f1[1], ma=ma, mb=mb, dev=dev, b0=bar[0], b2=bar[4], b4=bar[8], b6=bar[12])
