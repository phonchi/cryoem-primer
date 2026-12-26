"""Kam 的動差法：影像的二階動差只和密度圖的不變量有關，不需要任何角度。"""
import numpy as np
from scipy.special import eval_legendre, sph_harm_y
from _spa import random_rotations, volume
from _ops import images, molecule, polar, finufft
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY

rng = np.random.default_rng(5)
L, nth, lmax = 32, 72, 14; mol = molecule(); V = volume(L, *mol); radii = np.array([2.0, 4.0, 6.0])

def moment_from_images(n, snr):
    """平均 X̂(k₁,θ) 與 X̂(k₂,θ+ψ) 的乘積；對 θ 與影像平均，扣掉雜訊的貢獻。"""
    y = images(random_rotations(n, rng), L, mol); s2 = y.var() / snr
    y = y + rng.normal(scale=np.sqrt(s2), size=y.shape)
    F = np.fft.fft(polar(y, radii, nth) / np.sqrt(radii)[None, :, None], axis=-1)
    M = np.fft.ifft(np.einsum("iam,ibm->abm", F.conj(), F), axis=-1).real / nth / n
    g = np.arange(L) - L // 2; th = 2 * np.pi * np.arange(nth) / nth       # 雜訊在兩個頻率的共變異數，對影像的方向平均
    D = lambda q: np.exp(-2j * np.pi / L * q[..., None] * g).sum(-1); t1 = th[:, None]; t2 = t1 + th[None]
    for a, k1 in enumerate(radii):
        for b, k2 in enumerate(radii):
            M[a, b] -= s2 / L ** 2 * (D(k1 * np.cos(t1) - k2 * np.cos(t2)) * D(k1 * np.sin(t1) - k2 * np.sin(t2))).real.mean(0)
    return M

def moment_from_volume():
    """由球諧係數 A_lm(k) 計算 B_l = Σ_m A_lm(k₁) A_lm(k₂)*，再合成 Σ_l B_l P_l(cos ψ)/4π。"""
    x, wx = np.polynomial.legendre.leggauss(40); ph = 2 * np.pi * np.arange(80) / 80
    T, P = np.meshgrid(np.arccos(x), ph, indexing="ij"); q = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3)
    w = np.repeat(wx, 80) * 2 * np.pi / 80; A = {}
    for a, k in enumerate(radii):
        f = finufft.nufft3d2(*(np.ascontiguousarray(2 * np.pi * k / L * q[:, j]) for j in (2, 1, 0)), V.astype(complex), isign=-1, eps=1e-9) / L
        for l in range(lmax + 1): A[a, l] = np.array([np.sum(w * f * sph_harm_y(l, m, T.ravel(), P.ravel()).conj()) for m in range(-l, l + 1)])
    psi = 2 * np.pi * np.arange(nth) / nth
    return np.array([[sum(np.vdot(A[b, l], A[a, l]).real * eval_legendre(l, np.cos(psi)) for l in range(lmax + 1)) / (4 * np.pi) for b in range(3)] for a in range(3)])

theory, clean, noisy = moment_from_volume(), moment_from_images(4000, 1e6), moment_from_images(4000, 0.1)
# hide
fig, ax = plt.subplots(1, 3, figsize=(11, 3)); psi = 360 * np.arange(nth) / nth
for a, (i, j) in zip(ax, ((0, 0), (0, 1), (1, 2))):
    a.plot(psi, theory[i, j], color=GRAY, lw=5, alpha=.5, label="由密度圖的球諧係數"); a.plot(psi, clean[i, j], color=BLUE, label="4,000 張乾淨影像"); a.plot(psi, noisy[i, j], ":", color=ORANGE, label="4,000 張，SNR 0.1"); a.set_title(f"k₁ = {radii[i]:.0f}，k₂ = {radii[j]:.0f}"); a.set_xlabel("兩條射線的夾角 ψ（度）")
ax[0].legend(fontsize=8.5); ax[0].set_ylabel("二階動差")
save(fig, "kam")
e = lambda m: np.linalg.norm(m - theory) / np.linalg.norm(theory)
print(f"和理論的相對差　乾淨影像 {e(clean):.3f}　SNR 0.1 {e(noisy):.3f}"); value(clean=e(clean), noisy=e(noisy))
