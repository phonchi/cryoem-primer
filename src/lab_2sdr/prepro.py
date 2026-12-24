"""先去雜訊再比對：旋轉過的粒子，最像的那一張是不是同一個觀看方向？"""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.fft import irfft
from _data import particles
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _sdr import mpca, second_stage, two_sdr

L, V = 48, 20; radius = np.arange(2, 21); theta = np.arange(96) * 2 * np.pi / 96
def polar_ft(Y):
    c = (L - 1) / 2; R, T = np.meshgrid(radius, theta, indexing="ij")
    P = np.stack([map_coordinates(y, [c + R * np.sin(T), c + R * np.cos(T)], order=1) for y in Y])
    F = np.fft.rfft(P, axis=2) * np.sqrt(radius)[None, :, None]; F[:, :, 0] -= F[:, :, 0].mean(1, keepdims=True)
    return (F / np.sqrt(np.sum(np.abs(F) ** 2, (1, 2), keepdims=True))).astype(np.complex64)
def nearest(Y):
    """對所有平面內旋轉取最大的相關係數，再找最像的另一張。"""
    F = polar_ft(Y); C = np.empty((len(Y), len(Y)))
    for i in range(len(Y)): C[i] = irfft(np.einsum("rk,nrk->nk", F[i], F.conj()), 96).max(1)
    np.fill_diagonal(C, -np.inf); return C.argmax(1)

snrs = [0.02, 0.05, 0.1, 0.2]; res = {}
hit = lambda Z, lab: np.mean(lab[nearest(Z)] == lab)
for spin in (False, True):
    for s in snrs:
        Y, C, lab = particles(n=600, L=L, views=V, snr=s, seed=3, use_ctf=False, spin=spin)
        R = two_sdr(Y, 16, 16)                                         # 維度由 SURE 與 GIC 選
        A, B, _, _ = mpca(R["X"], 10, 10); fix = R["mean"] + second_stage(R["X"], A, B, 50)[2]   # 固定 (10,10)、r = 50
        res[spin, s] = [hit(Y, lab), hit(R["rec"], lab), hit(fix, lab), R["p0"], R["q0"], R["r"]]
# hide
fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.4), sharey=True)
for a, spin, t in zip(ax, (False, True), ("每個方向的影像都朝同一邊", "每張影像再隨機旋轉")):
    M = np.array([res[spin, s] for s in snrs])
    for k, (c, l, m) in enumerate(((ORANGE, "直接比含雜訊影像", "s--"), (BLUE, "2SDR，SURE＋GIC", "o-"), (GREEN, "2SDR，固定 (10,10)、r=50", "^-"))): a.semilogx(snrs, M[:, k], m, color=c, label=l)
    a.axhline(1 / V, color=GRAY, ls=":"); a.set_xticks(snrs, [str(s) for s in snrs]); a.minorticks_off(); a.set_xlabel("訊噪比"); a.set_title(t); a.set_ylim(0, 1.05)
ax[0].set_ylabel("最近鄰來自同一方向的比例"); ax[1].legend(fontsize=9); save(fig, "prepro")
print("旋轉  SNR    直接  SURE+GIC   固定秩   (p0,q0,r)")
for (sp, s), a in res.items(): print(f"{'有' if sp else '無'}  {s:.2f}{a[0]:8.3f}{a[1]:9.3f}{a[2]:9.3f}     {tuple(a[3:])}")
value(**{f"{'s' if sp else 'n'}{int(s*100)}{k}": a[i] for (sp, s), a in res.items() for i, k in enumerate("rsf")})
