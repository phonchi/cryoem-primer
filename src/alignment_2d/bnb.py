"""先看低頻，用上界刪掉不可能的角度與位移。"""
import numpy as np
from _al import PART, shift_grid
from _lab import plt, save, show, value, BLUE, ORANGE, GRAY
from _spa import project, random_rotations, rot_z, add_noise

def prune(yh, G, rad, levels, sigma):
    """yh：影像的 Fourier 係數；G[g]：每個候選姿態的參考。回傳每一級剩下的候選與用掉的乘法次數。"""
    alive = np.arange(len(G)); low = np.zeros(len(G)); r0 = -1; cost = 0; hist = [len(G)]
    for r in levels:
        i, j = np.searchsorted(rad, [r0, r], side="right"); r0 = r       # 頻率已依半徑排好，這一級是第 i 到 j−1 個
        low[alive] += np.real(G[alive, i:j].conj() @ yh[i:j]); cost += len(alive) * (j - i)
        h = np.linalg.norm(G[alive, j:], axis=1)                         # 剩下的高頻還能貢獻多少
        g = alive[low[alive].argmax()]                                   # 目前最好的候選，算出完整分數
        best = np.real(G[g].conj() @ yh); cost += len(rad) - j
        alive = alive[low[alive] + h ** 2 + 4 * sigma * h >= best - 1e-3]       # 上界：高頻訊號完全吻合，加 4 倍標準差的雜訊
        hist.append(len(alive))
    return alive, low, hist, cost

# hide
rng = np.random.default_rng(6); L = 48; R0 = random_rotations(1, np.random.default_rng(3))
ang = np.deg2rad(np.arange(0, 360, 4)); S = shift_grid(4); P = np.repeat(ang, len(S)); T = np.tile(S, (len(ang), 1))
G = project(rot_z(P) @ np.repeat(R0, len(P), 0), L, T, **PART); G -= G.mean((1, 2), keepdims=True)
f = np.fft.fftfreq(L) * L; rad = np.hypot(*np.meshgrid(f, f)).ravel(); Gh = np.fft.fft2(G, norm="ortho").reshape(len(G), -1).astype(np.complex64)
keep = np.argsort(rad, kind="stable"); keep = keep[rad[keep] <= 20]; rad, Gh = rad[keep], Gh[:, keep]; lev = [2, 4, 6, 9, 13, 20]; res = {}
for snr in (.5, .1, .03):
    H, C, same = [], [], []
    for j in rng.integers(0, len(G), 40):
        y, sg = add_noise(G[j:j+1], snr, rng); yh = np.fft.fft2(y[0], norm="ortho").ravel()[keep]
        full = np.real(Gh.conj() @ yh); al, low, h, c = prune(yh, Gh, rad, lev, sg); g = al[low[al].argmax()]
        H.append(h); C.append(c / (len(G) * len(keep))); same.append(g == full.argmax())
    res[snr] = np.mean(H, 0) / len(G); print(f"SNR {snr}：剩下比例 " + " ".join(f"{v:.3f}" for v in res[snr][1:]) + f"，計算量為窮舉的 {np.mean(C):.1%}，結果與窮舉相同 {np.mean(same):.0%}")
    k = str(snr)[2:]; value(**{f"c{k}": np.mean(C), f"s{k}": np.mean(same)})
fig, ax = plt.subplots(figsize=(6, 3.2))
for (s, h), c in zip(res.items(), (BLUE, ORANGE, GRAY)): ax.semilogy([0] + lev, h, "o-", color=c, label=f"SNR {s}")
ax.set_xlabel("已使用的頻率半徑"); ax.set_ylabel("剩下的候選比例"); ax.legend(fontsize=9); save(fig, "bnb"); value(n=len(G))
