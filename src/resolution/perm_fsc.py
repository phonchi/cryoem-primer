"""用置換檢定決定 FSC 顯著到哪一殼。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, RED, GRAY
from _fsc import molecule, envelope, noise_with, shells, crossing

def permutation_pvalues(FA, FB, s, n_perm, rng):
    """殼內打散半圖 2 的係數，重算相關，得到虛無分布。每對 Friedel 係數只取一個。"""
    L = FA.shape[0]; f = np.fft.fftfreq(L) * L
    Z, Y, X = np.meshgrid(f, f, f, indexing="ij")
    half = (Z > 0) | ((Z == 0) & (Y > 0)) | ((Z == 0) & (Y == 0) & (X > 0))
    corr, p = [], []
    for r in range(1, L // 2):
        a, b = FA[(s == r) & half], FB[(s == r) & half]
        norm = np.sqrt(np.sum(abs(a) ** 2) * np.sum(abs(b) ** 2))
        obs = np.sum(a * b.conj()).real / norm
        null = np.array([np.sum(a * rng.permutation(b).conj()).real for _ in range(n_perm)]) / norm
        corr.append(obs); p.append((1 + np.sum(null >= obs)) / (n_perm + 1))
    return np.array(corr), np.array(p)

def by_reject(p, q=0.01):
    """Benjamini–Yekutieli：回傳每個假設是否拒絕。"""
    m = len(p); o = np.argsort(p); c = np.sum(1 / np.arange(1, m + 1))
    ok = np.nonzero(p[o] <= q * np.arange(1, m + 1) / (m * c))[0]
    r = np.zeros(m, bool); r[o[: ok[-1] + 1 if len(ok) else 0]] = True
    return r

# hide
rng = np.random.default_rng(10); L, pix = 48, 1.5; s = shells(L); V, _ = molecule(L, 400); S = np.fft.ifftn(np.fft.fftn(V) * envelope(L, 60)).real; P = np.full((L,) * 3, 1500.0)
FA, FB = (np.fft.fftn(S + noise_with(P, rng)) for _ in range(2)); c, p = permutation_pvalues(FA, FB, s, 3000, rng); rej = by_reject(p); last = int(np.nonzero(rej)[0].max()) + 1
k = np.arange(1, L // 2) / (L * pix); full = np.r_[1, c]; x143 = crossing(full, .143); n = np.bincount(s.ravel())[1: L // 2]
bad = [by_reject(permutation_pvalues(*(np.fft.fftn(rng.normal(size=(24,) * 3)) for _ in range(2)), shells(24), 999, rng)[1], .05).any() for _ in range(60)]
fig, ax = plt.subplots(figsize=(7, 3.4)); ax.plot(k, c, color=BLUE); ax.plot(k[rej], c[rej], "o", ms=5, color=BLUE, label="BY 1% 判定顯著"); ax.plot(k[~rej], c[~rej], "o", ms=5, mfc="white", color=GRAY, label="不顯著")
ax.plot(k, 3 / np.sqrt(n), color=ORANGE, lw=1.3, label="3σ"); ax.axhline(.143, color=RED, ls=":", lw=1.4, label="0.143"); ax.set_ylim(-.1, 1.05); ax.set_xlabel("空間頻率（1/Å）"); ax.set_ylabel("FSC"); ax.legend(fontsize=9)
save(fig, "perm_fsc")
print(f"0.143 交點 {L*pix/x143:.2f} Å；置換檢定的最後一個顯著殼層 {last}（{L*pix/last:.2f} Å），該殼 FSC = {c[last-1]:.3f}")
print(f"純雜訊資料 60 組，BY 5% 之下至少誤判一殼的比例 {np.mean(bad):.2f}")
value(r143=L * pix / x143, rperm=L * pix / last, cl=c[last - 1], bad=float(np.mean(bad)))
