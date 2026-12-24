"""方法二：先對一部分影像建圖分群，其餘指派到最近的社群"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _cl import conformations, particles, lines, line_dist, knn_graph, split2, accuracy

V = conformations(2); n = 1200; rng = np.random.default_rng(0); z = rng.integers(0, 2, n)

def two_stage(P, m, near=8):
    """前 m 張建圖分群；其餘影像比較到兩個社群最近 near 張的平均距離。"""
    lab = split2(knn_graph(line_dist(P[:m]), min(12, m // 6))); D = line_dist(P[m:], P[:m])
    score = np.stack([np.sort(D[:, lab == c], 1)[:, :near].mean(1) for c in (0, 1)], 1); mean = np.stack([D[:, lab == c].mean(1) for c in (0, 1)], 1)
    return lab, score.argmin(1), mean.argmin(1)

print(" SNR    m   先分群  其餘（最近 8 張） 其餘（整群平均）  算過的影像對  占全部")
res = {}
for s in (30, 10):
    P = lines(particles(z, s, V, seed=5)[0], 60, 5)
    for m in (50, 100, 200, 400):
        lab, a, b = two_stage(P, m); ref = np.r_[lab, a]; pairs = m * (m - 1) // 2 + (n - m) * m
        flip = (lab == z[:m]).mean() < .5; tr = (1 - z if flip else z)
        res[s, m] = (accuracy(z[:m], lab), (a == tr[m:]).mean(), (b == tr[m:]).mean(), pairs / (n * (n - 1) / 2))
        print(f"{s:4d}{m:5d}{res[s, m][0]:9.2f}{res[s, m][1]:13.2f}{res[s, m][2]:17.2f}{pairs:15,d}{res[s, m][3]:9.2f}")
value(**{f"{k}{s}_{m}": float(v[i]) for (s, m), v in res.items() for i, k in enumerate("abcf")})
# hide
fig, ax = plt.subplots(figsize=(6.6, 3.3)); ms = (50, 100, 200, 400)
for s, c in ((30, BLUE), (10, ORANGE)): ax.plot(ms, [res[s, m][1] for m in ms], "o-", color=c, label=f"SNR {s}，指派的影像"); ax.plot(ms, [res[s, m][0] for m in ms], "s--", color=c, lw=1, alpha=.6, label=f"SNR {s}，先分群的影像")
ax.axhline(.5, color=GRAY, ls=":"); ax.set_xlabel("先建圖的張數 m"); ax.set_ylabel("正確率"); ax.legend(fontsize=8); save(fig, "assign")
