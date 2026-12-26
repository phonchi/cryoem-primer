"""位移與旋轉的 Cramér–Rao 下界，以及最大概似什麼時候達到它。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _tools import freq, view

L = 48; h = 1e-3
def jacobian(t):
    """模板對 (tx, ty, 角度) 的偏微分；t: (n,3)。回傳 (n, 3, L²)。"""
    J = []
    for j in range(3):
        e = np.zeros(3); e[j] = h
        p, m = t + e, t - e
        J.append((view(L, p[:, 2], p[:, :2]) - view(L, m[:, 2], m[:, :2])).reshape(len(t), -1) / (2 * h))
    return np.stack(J, 1)

J0 = jacobian(np.zeros((1, 3)))[0]; I0 = J0 @ J0.T            # σ = 1 時的 Fisher 資訊矩陣
s0 = view(L)[0]; F = np.abs(np.fft.fft2(s0, norm="ortho")) ** 2; kx, ky = freq(L)
I_f = 4 * np.pi ** 2 * np.array([[(F * a * b).sum() for b in (kx, ky)] for a in (kx, ky)])
print("位移資訊，實空間：", np.round(I0[:2, :2].ravel(), 1), " Fourier 空間：", np.round(I_f.ravel(), 1))

n_ang = 90; ang = 2 * np.pi * np.arange(n_ang) / n_ang
Fb = np.conj(np.fft.fft2(view(L, ang)))
def mle(y):
    """先在 90 個角度與所有整數位移上找最大互相關，再做 Gauss–Newton。"""
    C = np.real(np.fft.ifft2(np.fft.fft2(y)[None] * Fb)).reshape(-1)
    a, i, j = np.unravel_index(C.argmax(), (n_ang, L, L))
    w = lambda q: (q + L // 2) % L - L // 2
    t = np.array([[w(j), w(i), ang[a]]], float)
    for _ in range(4):
        J = jacobian(t)[0]; t = t + np.linalg.solve(J @ J.T, J @ (y - view(L, t[:, 2], t[:, :2])[0]).ravel())
    return t[0]
# hide
rng = np.random.default_rng(6); snrs = np.array([.004, .008, .015, .03, .06, .15, .5]); n = 100; R = []
for snr in snrs:
    sg = np.sqrt(s0.var() / snr); tr = np.c_[rng.uniform(-3, 3, (n, 2)), rng.uniform(0, 2 * np.pi, n)]
    e = np.array([mle(view(L, [q[2]], [q[:2]])[0] + sg * rng.normal(size=(L, L))) for q in tr]) - tr
    e[:, 2] = (e[:, 2] + np.pi) % (2 * np.pi) - np.pi
    c = np.sqrt(np.diag(np.linalg.inv(I0))) * sg
    R.append([np.sqrt((e[:, :2] ** 2).mean()), np.degrees(np.sqrt((e[:, 2] ** 2).mean())), np.sqrt((c[:2] ** 2).mean()), np.degrees(c[2]), np.median(np.abs(e[:, 2])) * 180 / np.pi, np.sqrt((s0 ** 2).sum()) / sg])
    print(f"SNR {snr:.3f}（ρ={R[-1][5]:.1f}）：位移 RMSE {R[-1][0]:.2f} 下界 {R[-1][2]:.2f} 像素；角度 RMSE {R[-1][1]:.1f} 下界 {R[-1][3]:.1f} 度")
R = np.array(R); fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.2))
for a, i, nm in ((ax[0], 0, "位移誤差（像素）"), (ax[1], 1, "角度誤差（度）")):
    a.loglog(snrs, R[:, i], "o-", color=BLUE, label="最大概似的 RMSE"); a.loglog(snrs, R[:, i + 2], "--", color=ORANGE, label="Cramér–Rao 下界"); a.set_xlabel("SNR"); a.set_ylabel(nm); a.legend(fontsize=9)
save(fig, "crb")
g = lambda s: int(np.argmin(np.abs(snrs - s)))
value(**{f"t{int(1000*s)}": R[g(s), 0] for s in snrs}, **{f"tb{int(1000*s)}": R[g(s), 2] for s in snrs}, **{f"a{int(1000*s)}": R[g(s), 1] for s in snrs}, **{f"ab{int(1000*s)}": R[g(s), 3] for s in snrs}, **{f"r{int(1000*s)}": R[g(s), 5] for s in snrs},
      krms=np.sqrt((F * (kx ** 2 + ky ** 2) / 2).sum() / F.sum()), corr=np.max(np.abs((I0 / np.sqrt(np.outer(np.diag(I0), np.diag(I0))))[np.triu_indices(3, 1)])))
# show
