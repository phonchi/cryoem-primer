"""Branch-and-bound：只用低頻算誤差下界，把不可能的角度先丟掉。"""
import numpy as np
from _spa import random_rotations, volume
from _ops import angle, images, molecule, polar, so3_grid, templates
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY

rng = np.random.default_rng(6)
L, n, nth, kmax = 32, 60, 48, 12; mol = molecule(); V = volume(L, *mol); R = random_rotations(n, rng); X = images(R, L, mol)
G = so3_grid(4, nth); kr = np.arange(1, kmax + 1.0); T = templates(V, G[:, 0], kr, nth) * np.sqrt(2 * np.pi / nth)

def shell_errors(P):
    """½|影像 - 模板|² 依半徑分開：(影像, 方向, ψ, 半徑)。"""
    Pf, Tf = np.fft.fft(P, axis=-1), np.fft.fft(T, axis=-1)
    c = np.fft.fft(np.einsum("ikm,jkm->ijkm", Pf.conj(), Tf, optimize=True), axis=-1).real / nth
    return (0.5 * np.sum(abs(T) ** 2, -1)[None, :, :, None] + 0.5 * np.sum(abs(P) ** 2, -1)[:, None, :, None] - c).transpose(0, 1, 3, 2)

def search(e, P, sigma, probabilistic, levels=(3, 5, 7, 9, 12)):
    """e: 一張影像的 (方向, ψ, 半徑) 誤差。回傳 (最佳角度, 每一輪剩下的比例, 計算量)。"""
    alive = np.ones(e.shape[:2], bool); left, work = [], 0
    pt = np.sum(abs(T) ** 2, -1); pn = np.sum(abs(P) ** 2, -1)              # 每圈的功率
    for K in levels:
        low = e[..., :K].sum(-1); work += alive.sum() * np.sum(kr[:K])
        if probabilistic:                                                  # 高頻項的平均減 4 個標準差
            Q = pt[:, K:].sum(-1).max(); tail = 0.5 * pn[K:].sum() - 0.5 * Q - 4 * sigma * np.sqrt(Q)
        else:                                                              # Cauchy–Schwarz：½(|P| - |T|)²
            a, b = np.sqrt(pn[K:]), np.sqrt(pt[:, K:]); tail = 0.5 * np.min(np.maximum(np.maximum(b.min(0) - a, a - b.max(0)), 0) ** 2 + 0 * b, 0).sum()
        best = np.where(alive, low, np.inf).argmin(); upper = e.reshape(-1, kmax)[best].sum()      # 目前最好角度的完整誤差
        alive &= low + tail <= upper * (1 + 1e-9); left.append(alive.mean())
        if not alive.any(): break
    full = np.where(alive, e.sum(-1), np.inf)
    return full.argmin(), left, work / (e[..., 0].size * np.sum(kr))

# hide
out = {}
for snr in (2, .5, .1):
    s = np.sqrt(X.var() / snr); P = polar(X + rng.normal(scale=s, size=X.shape), kr, nth) * np.sqrt(2 * np.pi / nth); E = shell_errors(P); exact = E.sum(-1).reshape(n, -1).argmin(1)
    for pb in (False, True):
        r = [search(E[i], P[i], s, pb) for i in range(n)]; out[snr, pb] = (np.mean([a[0] == b for a, b in zip(r, exact)]), np.mean([a[1] for a in r if len(a[1]) == 5], 0), np.mean([a[2] for a in r]))
fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.3))
for a, pb, t in zip(ax, (False, True), ("必定成立的下界", "4σ 機率下界")):
    for snr, c in zip((2, .5, .1), (BLUE, GREEN, ORANGE)): a.semilogy((3, 5, 7, 9, 12), out[snr, pb][1], "o-", color=c, label=f"SNR {snr}")
    a.set_title(t); a.set_xlabel("用到的最高頻率殼層"); a.set_ylabel("還留著的角度比例"); a.set_ylim(5e-5, 1.5); a.legend(fontsize=9)
save(fig, "bnb")
print("SNR　下界　　　找到全域最佳　計算量／窮舉")
for (snr, pb), v in out.items(): print(f"{snr:3}　{'4σ 機率' if pb else '必定成立'}　　{v[0]:.2f}　　　　{v[2]:.2f}"); value(**{f"{'p' if pb else 'd'}{str(snr).replace('.', '_')}": v[2], f"ok_{'p' if pb else 'd'}{str(snr).replace('.', '_')}": v[0]})
