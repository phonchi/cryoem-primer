"""潛在座標的密度不是自由能：座標變換、挑選偏差與座標誤差。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY, RED

rng = np.random.default_rng(4); n = 200_000
x = np.linspace(-2.2, 2.2, 4001); F = 3.0 * (x ** 2 - 1) ** 2 + .5 * x                   # 真自由能（單位 kT），x 是物理座標
p = np.exp(-F); p /= np.trapezoid(p, x); s = np.interp(rng.random(n), np.cumsum(p) / p.sum(), x)

def fe(v, grid, w=None):
    """由樣本（可帶權重）估 −log 密度，最低點設為 0。"""
    h, e = np.histogram(v, grid, weights=w, density=True); f = -np.log(np.maximum(h, 1e-12)); return (e[1:] + e[:-1]) / 2, f - f.min()

h = lambda v: v + .85 * np.sin(np.pi * v) / np.pi                                        # 可逆的潛在座標：u = h(x)
dh = lambda v: 1 + .85 * np.cos(np.pi * v)
acc = lambda v: 1 / (1 + np.exp(-2.0 * v))                                               # 被挑中並保留的機率隨構形改變
keep = rng.random(n) < acc(s); noisy = s + rng.normal(scale=.35, size=n)                 # 每顆粒子的座標誤差

# hide
gx = np.linspace(-1.75, 1.6, 68); gu = np.linspace(h(-1.75), h(1.6), 68); ctr = lambda f, g, a, b: f[(g > a) & (g < b)].min()
def wells(g, f): return ctr(f, g, .4, 1.5) - ctr(f, g, -1.5, -.4), f[(g > -.6) & (g < .6)].max() - ctr(f, g, -1.5, -.4)
u, fu = fe(h(s), gu); g0, f0 = fe(s, gx); xi = np.interp(u, h(x), x); fc = fu - np.log(dh(xi)); fc -= fc.min(); g1, f1 = fe(s[keep], gx); g2, f2 = fe(s[keep], gx, 1 / acc(s[keep])); g3, f3 = fe(noisy, gx)
fig, ax = plt.subplots(1, 4, figsize=(13, 3.2)); Ft = F - F.min()
ax[0].plot(u, fu, color=ORANGE, label="−log p(u)"); ax[0].plot(h(x), Ft, color=GRAY, label="F(x(u))"); ax[0].set_title("潛在座標 u 上"); ax[0].set_xlabel("u")
ax[1].plot(x, Ft, color=GRAY, label="真值"); ax[1].plot(g0, f0, ".", color=BLUE, label="直接在 x 上"); ax[1].plot(xi, fc, "x", ms=4, color=ORANGE, label="u 加 Jacobian 修正"); ax[1].set_title("換回物理座標 x")
ax[2].plot(x, Ft, color=GRAY, label="真值"); ax[2].plot(g1, f1, color=RED, label="有挑選偏差"); ax[2].plot(g2, f2, ".", color=BLUE, label="除以保留機率"); ax[2].set_title("挑選偏差")
ax[3].plot(x, Ft, color=GRAY, label="真值"); ax[3].plot(g3, f3, color=GREEN, label="座標有誤差"); ax[3].set_title("座標誤差")
for a in ax: a.set_ylim(-.2, 7); a.legend(fontsize=8)
for a in ax[1:]: a.set_xlim(-1.9, 1.8); a.set_xlabel("x")
ax[0].set_ylabel("自由能（kT）"); save(fig, "freeenergy"); tr = wells(x, F - F.min()); um = np.interp(u, h(x), x); inv = wells(um, fu)
res = {"t": tr, "x": wells(g0, f0), "u": inv, "j": wells(xi, fc), "b": wells(g1, f1), "r": wells(g2, f2), "n": wells(g3, f3)}
for k, nm in zip(res, ("真值", "直接在 x 上估", "潛在座標 u 上的 −log p(u)", "u 加 Jacobian 修正", "挑選偏差", "挑選偏差，除以保留機率", "座標有誤差")): print(f"{nm}：右谷減左谷 {res[k][0]:.2f} kT，能障 {res[k][1]:.2f} kT"); value(**{k + "w": res[k][0], k + "b": res[k][1]})
