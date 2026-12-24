"""投影比對的取向誤差：格點搜尋、局部最小平方與 Cramér–Rao 下界。"""
import numpy as np
from _spa import random_rotations, volume
from _ops import A, angle, disc, ft2, images, match, molecule, polar, so3_grid, templates
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY

rng = np.random.default_rng(1)
L, n = 32, 150; mol = molecule(); V = volume(L, *mol); R = random_rotations(n, rng); X = images(R, L, mol)
kr, nth = np.arange(1, 12.0), 48
G = so3_grid(4, nth); T = templates(V, G[:, 0], kr, nth)              # 192 個方向 × 48 個平面內角度

def rotvec(w):
    """小旋轉 exp([w]×)。"""
    a = np.linalg.norm(w, axis=-1)[:, None, None] + 1e-12; K = np.zeros((len(w), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -w[:, 2], w[:, 1], -w[:, 0]; K = K - K.transpose(0, 2, 1)
    return np.eye(3) + np.sin(a) / a * K + (1 - np.cos(a)) / a ** 2 * K @ K

def jacobian(R, h=0.01):
    """投影對三個旋轉參數的導數（中央差分）。"""
    e = np.eye(3) * h; one = np.ones((len(R), 1))
    return np.stack([(A(V, rotvec(one * e[a]) @ R) - A(V, rotvec(-one * e[a]) @ R)) / (2 * h) for a in range(3)], 1)

def gauss_newton(Y, R, steps=5):
    """min ||Y - A(V, exp(w)R)||²，每步解一個 3×3 線性系統。"""
    for _ in range(steps):
        Jc, r = jacobian(R), Y - A(V, R); m = disc(L)
        F = np.einsum("naij,nbij,ij->nab", Jc.conj(), Jc, m).real; b = np.einsum("naij,nij,ij->na", Jc.conj(), r, m).real
        w = np.linalg.solve(F, b[..., None])[..., 0]; w *= np.minimum(1, 0.2 / np.linalg.norm(w, axis=1))[:, None]
        R = rotvec(w) @ R
    return R, F

# hide
snrs = [2, 1, .5, .25, .12, .06, .03]; e1, e2, crb, neff = [], [], [], []
z = rng.normal(size=(n, 400, 3)); noise = rng.normal(size=X.shape); s2X = X.var()
for snr in snrs:
    s = np.sqrt(s2X / snr); y = X + s * noise; E = match(polar(y, kr, nth), T) / s ** 2
    # 極座標取樣的面積：Σ_θ (1/nth) 對應 2π/nth·k dk，換成方格頻率的平方和要乘 2π
    lp = -2 * np.pi * E; lp -= lp.max((1, 2), keepdims=True); w = np.exp(lp); w /= w.sum((1, 2), keepdims=True); neff.append(np.median(1 / np.sum(w ** 2, (1, 2))))
    i = E.reshape(n, -1).argmin(1); R0 = G.reshape(-1, 3, 3)[i]; R1, _ = gauss_newton(ft2(y), R0)
    Jt = jacobian(R); F = np.einsum("naij,nbij,ij->nab", Jt.conj(), Jt, disc(L)).real / s ** 2
    e1.append(angle(R0, R)); e2.append(angle(R1, R)); g = np.einsum("nab,nsb->nsa", np.linalg.cholesky(np.linalg.inv(F)), z)          # 誤差若剛好達到下界，會是 N(0, F⁻¹)
    crb.append(np.degrees(np.linalg.norm(g, axis=-1)))
fig, ax = plt.subplots(1, 3, figsize=(11.2, 3.3))
ax[0].loglog(snrs, [np.median(e) for e in e1], "o-", color=ORANGE, label="格點搜尋"); ax[0].loglog(snrs, [np.median(e) for e in e2], "o-", color=BLUE, label="再做 Gauss–Newton"); ax[0].loglog(snrs, [np.median(c) for c in crb], ":", color=GRAY, label="Cramér–Rao 下界"); ax[0].legend(fontsize=9); ax[0].set_xlabel("SNR"); ax[0].set_ylabel("角度誤差中位數（度）")
ax[1].semilogx(snrs, [np.mean(e > 20) for e in e2], "o-", color=GREEN); ax[1].set_xlabel("SNR"); ax[1].set_ylabel("誤差超過 20° 的比例"); ax[1].set_ylim(-.02, 1)
ax[2].loglog(snrs, neff, "o-", color=BLUE); ax[2].set_xlabel("SNR"); ax[2].set_ylabel("有效取向數 1/Σw²")
save(fig, "matching")
print("SNR　格點　Gauss–Newton　CRB　>20° 比例　有效取向數")
for j, q in enumerate(snrs): print(f"{q:5.2f}　{np.median(e1[j]):5.2f}　{np.median(e2[j]):6.2f}　　{np.median(crb[j]):5.2f}　{np.mean(e2[j] > 20):5.2f}　　{neff[j]:7.1f}")
value(g0=np.median(e1[0]), r0=np.median(e2[0]), c0=np.median(crb[0]), bad25=np.mean(e2[3] > 20), bad06=np.mean(e2[5] > 20), bad03=np.mean(e2[6] > 20), n0=neff[0], n06=neff[5], n03=neff[6], r25=np.median(e2[3]), c25=np.median(crb[3]))
