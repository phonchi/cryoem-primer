"""先去雜訊再比對：旋轉過的粒子，最像的那一張是不是同一個投影方向？"""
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

snrs = [0.02, 0.05, 0.1, 0.2]; ns = [300, 600, 1200, 2400, 4800]; res = {}
hit = lambda Z, lab: np.mean(lab[nearest(Z)] == lab)
def run(n, s, spin, auto=True):
    """直接比、2SDR 自動選維度、2SDR 固定 (10,10) 與 r=50。"""
    Y, C, lab = particles(n=n, L=L, views=V, snr=s, seed=3, use_ctf=False, spin=spin)
    R = two_sdr(Y, 16, 16) if auto else None                           # 維度由 SURE 與 GIC 選
    X, mean = (R["X"], R["mean"]) if auto else (Y - Y.mean(0), Y.mean(0))
    A, B, _, _ = mpca(X, 10, 10); fix = mean + second_stage(X, A, B, 50)[2]
    return [hit(Y, lab), hit(R["rec"], lab) if auto else np.nan, hit(fix, lab)] + ([R["p0"], R["q0"], R["r"]] if auto else [])
for s in snrs: res[False, s] = run(600, s, False)
grow = {(sp, n): run(n, 0.1, sp, auto=False) for sp in (False, True) for n in ns}   # 訊雜比 0.1，張數越來越多
# hide
fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.4), sharey=True)
M = np.array([res[False, s] for s in snrs])
for k, (c, l, m) in enumerate(((ORANGE, "直接比含雜訊影像", "s--"), (BLUE, "2SDR，SURE＋GIC", "o-"), (GREEN, "2SDR，固定 (10,10)、r=50", "^-"))): ax[0].semilogx(snrs, M[:, k], m, color=c, label=l)
ax[0].set_xticks(snrs, [str(s) for s in snrs]); ax[0].set_xlabel("訊雜比"); ax[0].set_title("600 張，平面內角度一致")
for sp, ls, t in ((False, "-", "平面內角度一致"), (True, ":", "隨機旋轉")):
    G = np.array([grow[sp, n] for n in ns]); ax[1].semilogx(ns, G[:, 0], "s" + ls, color=ORANGE, label="直接比，" + t); ax[1].semilogx(ns, G[:, 2], "^" + ls, color=GREEN, label="2SDR，" + t)
ax[1].set_xticks(ns, [str(n) for n in ns]); ax[1].set_xlabel("影像張數"); ax[1].set_title("訊雜比 0.1，張數增加")
for a in ax: a.axhline(1 / V, color=GRAY, ls=":"); a.minorticks_off(); a.set_ylim(0, 1.05); a.legend(fontsize=8)
ax[0].set_ylabel("最近鄰來自同一方向的比例"); save(fig, "prepro")
print("平面內角度一致，600 張\nSNR    直接  SURE+GIC   固定秩   (p0,q0,r)")
for (sp, s), a in res.items(): print(f"{s:.2f}{a[0]:8.3f}{a[1]:9.3f}{a[2]:9.3f}     {tuple(a[3:])}")
print("\nSNR 0.1，張數增加\n            張數    直接   固定秩")
for (sp, n), a in grow.items(): print(f"{'隨機旋轉' if sp else '平面內角度一致'}{n:8d}{a[0]:8.3f}{a[2]:9.3f}")
value(**{f"n{int(s*100)}{k}": a[i] for (sp, s), a in res.items() for i, k in enumerate("rsf")})
value(**{f"{'s' if sp else 'g'}{n}{k}": a[i] for (sp, n), a in grow.items() for i, k in ((0, "r"), (2, "f"))})
