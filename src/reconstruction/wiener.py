"""CTF 聯合反演：一種離焦、八種離焦，以及三種處理方式。"""
import numpy as np
from _spa import ctf, random_rotations, volume
from _ops import disc, fsc, ft2, ft3, images, molecule, shell_filter, shells, solve
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY, PURPLE

rng = np.random.default_rng(5)
L, n = 32, 800; mol = molecule(); V = volume(L, *mol); R = random_rotations(n, rng)
Y0 = ft2(images(R, L, mol)) * disc(L)
sigma = 0.8 * np.sqrt(np.mean(images(R[:100], L, mol) ** 2)); E = ft2(rng.normal(scale=sigma, size=Y0.shape))
T = shell_filter(V, np.ones(16)); s = shells(L).ravel()
tau2 = np.bincount(s, abs(ft3(V)).ravel() ** 2)[:16] / np.bincount(s)[:16]          # 示範用真的訊號功率

def dataset(defoci):
    H = np.stack([np.fft.fftshift(ctf(L, d)) for d in defoci])[np.arange(n) % len(defoci)]
    return H, H * Y0 + E

def methods(H, Y):
    return {"不管 CTF": solve(Y, R, None, sigma ** 2 / tau2),
            "只翻相位": solve(np.sign(H) * Y, R, None, sigma ** 2 / tau2),
            "聯合反演，不收縮": solve(Y, R, H, 0, iters=60),
            "聯合反演，MAP": solve(Y, R, H, sigma ** 2 / tau2)}

one, many = dataset([1.5]), dataset(np.linspace(0.8, 2.2, 8))
res = {"一種離焦": methods(*one), "八種離焦": methods(*many)}

# hide
err = lambda U: np.linalg.norm(U - T) / np.linalg.norm(T)
cs = dict(zip(res["一種離焦"], (GRAY, ORANGE, PURPLE, BLUE)))
fig = plt.figure(figsize=(11.2, 6.1)); gs = fig.add_gridspec(2, 6, width_ratios=[1, 1, 1, 1, 1.05, 1.05])
for r, (nm, dd) in enumerate(res.items()):
    for c, (t, U) in enumerate(dd.items()):
        a = fig.add_subplot(gs[r, c]); show(a, U[16], t if r == 0 else "", vmin=T.min() - .15 * T.max(), vmax=T.max() * .8)
        a.set_xlabel(f"誤差 {err(U):.2f}", fontsize=10)
        if c == 0: a.set_ylabel(nm, fontsize=12)
    a = fig.add_subplot(gs[r, 4:]); H = one[0] if r == 0 else many[0]; c0 = L // 2
    a.plot(np.arange(16), np.mean(H[:, c0, c0:] ** 2, 0), color=GRAY, ls=":", lw=1.5, label="CTF² 的平均")
    for t, U in dd.items(): a.plot(np.arange(1, 16), fsc(U, V)[1:], color=cs[t], label=t)
    a.set_ylim(-.25, 1.05); a.set_xlabel("頻率殼層"); a.set_title("和真值的 FSC"); 
    if r == 0: a.legend(fontsize=7.5, loc="lower left", frameon=True, facecolor="white", edgecolor="none", framealpha=.9)
save(fig, "wiener")
print("相對誤差　　　　　　一種離焦　八種離焦")
for t in cs: print(f"{t:<10s}　{err(res['一種離焦'][t]):8.2f}　{err(res['八種離焦'][t]):8.2f}")
for i, t in enumerate(cs): value(**{f"one{i}": err(res["一種離焦"][t]), f"many{i}": err(res["八種離焦"][t])})
h = np.array([.9, .2, -.6]); value(hsum=np.sum(h ** 2), v0=1 / np.sum(h ** 2), v1=np.sum(h ** 2) / (np.sum(h ** 2) + 1) ** 2, b1=(1 / (np.sum(h ** 2) + 1)) ** 2)
