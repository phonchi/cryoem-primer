"""高維常態向量的長度、夾角、距離與樣本特徵值。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN

rng = np.random.default_rng(6); R = {}
for d in (3, 100, 4096):
    e = rng.normal(size=(300, d)); r = np.linalg.norm(e, axis=1); G = e @ e.T; i = np.triu_indices(300, 1)
    c = (G / np.outer(r, r))[i]; D = np.sqrt(np.maximum(r[:, None] ** 2 + r ** 2 - 2 * G, 0)); np.fill_diagonal(D, np.nan); q = np.nanmin(D, 1) / np.nanmax(D, 1); R[d] = r / np.sqrt(d), c, q.mean()
    print(f"d = {d:4d}：長度/√d = {np.mean(r) / np.sqrt(d):.3f} ± {np.std(r) / np.sqrt(d):.3f}；夾角 cos 的標準差 {c.std():.3f}（1/√d = {d ** -.5:.3f}）；最近／最遠距離 {q.mean():.2f}")
ev = {g: np.linalg.eigvalsh(np.cov(rng.normal(size=(int(1000 / g), 1000)).T, bias=True))[::-1] for g in (0.1, 0.5)}
for g, v in ev.items(): print(f"d/n = {g}：真特徵值全是 1，樣本特徵值由 {v[-1]:.2f} 到 {v[0]:.2f}")
delta = 5.0; d = 4096; x = np.zeros(d); x[0] = delta; y = rng.normal(size=(4000, d)); acc1 = np.mean((y ** 2).sum(1) < ((y - x) ** 2).sum(1))   # 和已知中心比
a, b, c = rng.normal(size=(3, 4000, d)); acc2 = np.mean(((a - b) ** 2).sum(1) < ((a - c - x) ** 2).sum(1)); print(f"δ/σ = 5、d = 4096：和乾淨中心比，正確率 {acc1:.3f}；和各一張雜訊影像比，正確率 {acc2:.3f}")   # 和單張影像比
# hide
value(q3=R[3][2], q100=R[100][2], q4096=R[4096][2], lo=ev[.5][-1], hi=ev[.5][0], a1=acc1, a2=acc2); fig, ax = plt.subplots(1, 3, figsize=(12, 3.1))
for d, c in zip(R, (ORANGE, GREEN, BLUE)): ax[0].hist(R[d][0], np.linspace(0, 2.2, 90), density=True, color=c, alpha=.6, label=f"d = {d}"); ax[1].hist(R[d][1], np.linspace(-1, 1, 90), density=True, color=c, alpha=.6, label=f"d = {d}")
ax[0].set_yscale("log"); ax[1].set_yscale("log"); ax[0].set_xlabel("長度/√d"); ax[1].set_xlabel("兩個獨立向量的 cos"); ax[0].legend(fontsize=9); [ax[2].hist(v, 60, density=True, alpha=.6, color=c, label=f"d/n = {g}") for (g, v), c in zip(ev.items(), (ORANGE, BLUE))]; ax[2].axvline(1, color="k", ls="--", lw=1.2, label="真值"); ax[2].set_xlabel("樣本特徵值"); ax[2].legend(fontsize=9); save(fig, "highdim")
# show
