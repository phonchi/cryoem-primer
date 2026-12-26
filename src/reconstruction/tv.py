"""影像很少時：Tikhonov、逐殼先驗與全變差（TV），TV 用 ADMM 求解。"""
import numpy as np
from _spa import random_rotations, volume
from _ops import At, apply, cg, disc, fsc, ft2, images, ft3, molecule, shell_filter, shells, solve, toeplitz
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN

rng = np.random.default_rng(8)
L, n = 32, 60; mol = molecule(); V = volume(L, *mol); R = random_rotations(n, rng)
y = images(R, L, mol); sigma = np.sqrt(y.var() / 1.0)
Y = ft2(y + rng.normal(scale=sigma, size=y.shape)) * disc(L)
K, b = toeplitz(np.repeat(disc(L)[None], n, 0), R), At(Y, R)

grad = lambda x: np.stack([np.roll(x, -1, a) - x for a in range(3)])
gradT = lambda p: sum(np.roll(p[a], 1, a) - p[a] for a in range(3))

def tv(mu, rho=300.0, outer=30):
    """min ½||Y - AV||² + mu Σ|∇V|，分裂 p = ∇V。"""
    x = np.zeros((L,) * 3); p = grad(x); u = 0 * p; gap = []
    for _ in range(outer):
        rhs = b + rho * gradT(p - u)
        op = lambda v: apply(K, v) + rho * gradT(grad(v))
        x = x + cg(op, rhs - op(x), 4)                              # 二次的子問題，只做 4 步 CG
        d = grad(x) + u; size = np.sqrt(np.sum(d ** 2, 0)) + 1e-12
        p = d * np.maximum(1 - mu / rho / size, 0)                  # 向量軟門檻
        u = d - p; gap.append(np.linalg.norm(grad(x) - p) / np.linalg.norm(p + 1e-12))
    return x, gap

# hide
T = shell_filter(V, np.ones(16)); err = lambda u: np.linalg.norm(u - V) / np.linalg.norm(V)
lams = np.geomspace(30, 3000, 7); mus = np.array([3.5, 7, 14, 28, 56.0])
tk = [solve(Y, R, lam=l) for l in lams]; tvs = [tv(m) for m in mus]
s = shells(L).ravel(); tau2 = (np.bincount(s, abs(ft3(V)).ravel() ** 2) / np.bincount(s))[:16]; U3 = solve(Y, R, lam=sigma ** 2 / tau2)
i, j = int(np.argmin([err(u) for u in tk])), int(np.argmin([err(u[0]) for u in tvs])); U1, (U2, gap) = tk[i], tvs[j]
fig, ax = plt.subplots(1, 6, figsize=(13, 2.7), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.4, 1.4]})
for a, u, t in zip(ax, (V, U1, U3, U2), ("真值", f"Tikhonov，誤差 {err(U1):.2f}", f"逐殼先驗，誤差 {err(U3):.2f}", f"TV，誤差 {err(U2):.2f}")): show(a, u[16], t, vmin=-.1 * V.max(), vmax=V[16].max())
ax[4].plot(np.arange(1, 16), fsc(U1, V)[1:], color=ORANGE, label="Tikhonov"); ax[4].plot(np.arange(1, 16), fsc(U3, V)[1:], color=GREEN, label="逐殼先驗"); ax[4].plot(np.arange(1, 16), fsc(U2, V)[1:], color=BLUE, label="TV"); ax[4].legend(fontsize=9); ax[4].set_title("和真值的 FSC"); ax[4].set_xlabel("頻率殼層")
ax[5].semilogx(lams / lams[i], [err(u) for u in tk], "o-", color=ORANGE); ax[5].semilogx(mus / mus[j], [err(u[0]) for u in tvs], "o-", color=BLUE); ax[5].axhline(err(U3), color=GREEN, ls=":"); ax[5].set_xlabel("參數／最佳參數"); ax[5].set_title("相對誤差")
save(fig, "tv")
print("Tikhonov 各參數的誤差", np.round([err(u) for u in tk], 2).tolist()); print("TV 各參數的誤差　　　", np.round([err(u[0]) for u in tvs], 2).tolist())
print(f"逐殼先驗（真的訊號功率）的誤差 {err(U3):.2f}")
print(f"ADMM 最後的 |∇V - p|/|p| = {gap[-1]:.3f}")
value(tik=err(U1), tv=err(U2), shell=err(U3), gap=gap[-1])
