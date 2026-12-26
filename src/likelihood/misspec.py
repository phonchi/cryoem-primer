"""雜訊其實有色卻當成白雜訊：估計變差，而且以為自己很準。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GRAY
from _tools import color, dft, freq, ice_psd, view

rng = np.random.default_rng(9)
L, n = 48, 600
S = ice_psd(L); s = 1.6 * view(L)[0]; F = dft(s); kx, ky = freq(L)
Dx, Dy = -2j * np.pi * kx * F, -2j * np.pi * ky * F                       # 模板對位移的偏微分（Fourier 空間）
y = dft(s + color(rng, S, n))
def fit(P):
    """以功率譜 P 為雜訊模型，用 Gauss–Newton 估計位移；同時回傳模型自報的標準誤。"""
    ip = lambda A, B: np.real(np.conj(A) * B / P).sum((-2, -1))
    I = np.array([[ip(Dx, Dx), ip(Dx, Dy)], [ip(Dy, Dx), ip(Dy, Dy)]]); t = np.zeros((n, 2))
    for _ in range(8):
        ph = np.exp(-2j * np.pi * (kx * t[:, 0, None, None] + ky * t[:, 1, None, None]))
        r = y - F * ph; t += np.linalg.solve(I, np.array([ip(Dx * ph, r), ip(Dy * ph, r)])).T
    return t, np.sqrt(np.diag(np.linalg.inv(I))), I
tw, sw, Iw = fit(np.full((L, L), S.mean())); tc, sc, Ic = fit(S)
G = lambda A, B: np.real(np.conj(A) * B * S / S.mean() ** 2).sum()          # 真正的分數變異數 J
J = np.array([[G(Dx, Dx), G(Dx, Dy)], [G(Dy, Dx), G(Dy, Dy)]]); sand = np.sqrt(np.diag(np.linalg.inv(Iw) @ J @ np.linalg.inv(Iw)))
# hide
cov = lambda t, se: (np.abs(t) < 1.96 * se).mean()
print(f"當成白雜訊：實際標準差 {tw.std():.3f}，模型自報 {sw.mean():.3f}，三明治公式 {sand.mean():.3f}，95% 區間涵蓋率 {cov(tw, sw):.2f}")
print(f"用正確的功率譜：實際標準差 {tc.std():.3f}，模型自報 {sc.mean():.3f}，95% 區間涵蓋率 {cov(tc, sc):.2f}")
value(tw=tw.std(), sw=sw.mean(), sand=sand.mean(), cw=cov(tw, sw), tc=tc.std(), sc=sc.mean(), cc=cov(tc, sc))
# show
