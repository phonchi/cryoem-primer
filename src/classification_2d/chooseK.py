"""類別數設得太少或太多的後果，以及換起點重跑的一致性。"""
import numpy as np
from sklearn.metrics import adjusted_rand_score, homogeneity_completeness_v_measure
from _cl import Poses, make_data
from ml2d import ml2d

def ari(a, b):
    """由列聯表直接算 ARI。"""
    N = np.zeros((a.max() + 1, b.max() + 1)); np.add.at(N, (a, b), 1); c2 = lambda v: np.sum(v * (v - 1) / 2)
    same, A, B, T = c2(N), c2(N.sum(1)), c2(N.sum(0)), len(a) * (len(a) - 1) / 2
    return (same - A * B / T) / ((A + B) / 2 - A * B / T)

# hide
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
Y, z, *_ = make_data(n=700, L=32, snr=.12); Y -= Y.mean(); P = Poses(32, npsi=30, tmax=2); Ks = [2, 3, 5, 8, 12]; rows = []
print("700 張 32×32 影像，5 個方向；每個 K 用三個起點\n K   和真類別的 ARI   同質性  完整性   兩次重跑之間的 ARI   空類別（< 10 張）")
for K in Ks:
    c = [ml2d(Y, K, P, 16, s)[1].argmax(1) for s in range(3)]; a = np.mean([ari(z, q) for q in c]); assert abs(ari(z, c[0]) - adjusted_rand_score(z, c[0])) < 1e-12
    h, m, _ = np.mean([homogeneity_completeness_v_measure(z, q) for q in c], 0); r = np.mean([ari(c[i], c[j]) for i in range(3) for j in range(i)]); e = np.mean([np.sum(np.bincount(q, minlength=K) < 10) for q in c])
    rows.append((a, h, m, r)); print(f"{K:2d}       {a:.2f}          {h:.2f}    {m:.2f}          {r:.2f}               {e:.1f}"); value(**{f"a{K}": a, f"h{K}": h, f"c{K}": m, f"r{K}": r})
R = np.array(rows); fig, ax = plt.subplots(figsize=(6, 3.1))
for j, (nm, c, m) in enumerate((("和真類別的 ARI", BLUE, "o-"), ("同質性", GREEN, "s-"), ("完整性", ORANGE, "^-"), ("重跑之間的 ARI", GRAY, "x--"))): ax.plot(Ks, R[:, j], m, color=c, label=nm)
ax.set_xticks(Ks); ax.set_xlabel("設定的類別數 K（真值 5）"); ax.set_ylim(0, 1.03); ax.legend(fontsize=9, loc="lower right"); save(fig, "chooseK")
