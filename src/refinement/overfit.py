"""過度擬合：全部影像共用一個參考，與兩半各自精修。"""
import numpy as np
from _spa import random_rotations, volume
from _ops import angle, disc, fsc, images, molecule, register, shell_filter, so3_grid
from _ab import Data, accumulate, fsc_aligned, weights
from _ops import apply, cg
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY

rng = np.random.default_rng(3)
L, n, kmax = 32, 1200, 12; mol = molecule(); V = volume(L, *mol); R = random_rotations(n, rng); X = images(R, L, mol)
G = so3_grid(4, 48); half = [np.arange(0, n, 2), np.arange(1, n, 2)]; one = np.ones(kmax + 1)
start = shell_filter(V, (np.arange(16) <= 3) * 1.0)

def reconstruct(w, data, idx):
    """每張影像只用最佳角度（projection matching），不用 FSC 收縮。"""
    hard = np.zeros(w.shape); hard.reshape(len(w), -1)[np.arange(len(w)), w.reshape(len(w), -1).argmax(1)] = 1
    b, K = accumulate(hard, data, idx, G); lam = 0.05 * len(idx) * L / (2 * np.maximum(np.arange(kmax + 1), .5))
    return cg(lambda x: shell_filter(apply(K, x), one) + shell_filter(x, lam), shell_filter(b, one), 12)

def refine(data, shared, iters=6):
    refs = [start, start]
    for _ in range(iters):
        maps = [reconstruct(weights(refs[h], data, half[h], G), data, half[h]) for h in (0, 1)]
        refs = [(maps[0] + maps[1]) / 2] * 2 if shared else maps          # 差別只在這一行
    return maps

# hide
out = {}
for snr in (0.3, 0.03):
    s = np.sqrt(X.var() / snr); data = Data(X + rng.normal(scale=s, size=X.shape), s, kmax, 48)
    for shared in (True, False):
        m = refine(data, shared); Q = []
        for h in (0, 1): w = weights(m[h], data, half[h], G); _, _, fl, q = register(G.reshape(-1, 3, 3)[w.reshape(len(w), -1).argmax(1)], R[half[h]]); Q.append((q, fl))
        out[snr, shared] = (fsc(*m)[1:kmax + 1], fsc_aligned((m[0] + m[1]) / 2, V, np.eye(3), False, kmax))
fig, ax = plt.subplots(1, 4, figsize=(12.4, 3), sharey=True); x = np.arange(1, kmax + 1)
for a, ((snr, sh), (f, t)) in zip(ax, out.items()):
    c = np.clip(t, 0, 1) ** 2; expect = c / (2 - c)
    a.plot(x, f, color=ORANGE if sh else BLUE, label="兩半之間的 FSC"); a.plot(x, expect, "--", color=GREEN, label="由真值換算的應有值"); a.axhline(.143, color=GRAY, lw=.8); a.set_title(f"SNR {snr}，" + ("共用參考" if sh else "兩半獨立")); a.set_xlabel("頻率殼層"); a.set_ylim(-.2, 1.05)
ax[0].legend(fontsize=8.5, loc="lower left")
save(fig, "overfit")
cut = lambda f: int(np.nonzero(np.r_[f, -1] < .143)[0][0])
print("SNR　參考　　　報告的殼　應有的殼　第 10 殼 FSC　應有值")
for (snr, sh), (f, t) in out.items():
    c = np.clip(t, 0, 1) ** 2; e = c / (2 - c); print(f"{snr}　{'共用' if sh else '獨立'}　　　{cut(f):3d}　　　{cut(e):3d}　　　　{f[9]:.2f}　　　　{e[9]:.2f}")
    value(**{f"{'s' if sh else 'i'}{str(snr)[2:]}_{a}": b for a, b in (("rep", cut(f)), ("true", cut(e)), ("f10", f[9]), ("t10", e[9]))})
