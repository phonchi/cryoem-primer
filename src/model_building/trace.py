"""主鏈追蹤：候選點是隱藏狀態，序列是觀察值，Viterbi 找最可能的路徑。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY
from _mol import chain
from _hmm import background, predict

def trace(P, E, x, q, step=3.8, s=0.45, weight=1.0):
    """P：候選 Cα 座標 (K, 3)；E：(K, 20) 胺基酸機率；x：序列。回傳每個殘基指派到哪個候選點。"""
    d = np.linalg.norm(P[:, None] - P[None], axis=2); A = -(d - step) ** 2 / (2 * s ** 2); np.fill_diagonal(A, -1e9)
    e = weight * np.log(E[:, x] / q[x]); S = e[:, 0].copy(); back = []       # A[k, l]：從候選 k 走到 l
    for i in range(1, len(x)):
        T = S[:, None] + A; b = T.argmax(0); back.append(b); S = T[b, np.arange(len(P))] + e[:, i]
    path = [int(S.argmax())]
    for b in back[::-1]: path.append(int(b[path[-1]]))
    return np.array(path[::-1])

# hide
q = background(); q = q / q.sum(); n, T = 60, 20; decoys = (0, 30, 60, 120); jit = .35; R = np.zeros((2, len(decoys), T)); dup = np.zeros((len(decoys), T)); keep = None
for a, m in enumerate(decoys):
    for t in range(T):
        rng = np.random.default_rng(1000 * a + t); ca = chain(n, rng); x = rng.choice(20, n, p=q); rad = np.linalg.norm(ca, axis=1).max()
        F = rng.normal(size=(m, 3)); F *= rad * rng.random((m, 1)) ** (1 / 3) / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-9); P = np.concatenate([ca + rng.normal(scale=jit / np.sqrt(3), size=ca.shape), F])
        E = np.concatenate([predict(x, rng, 5.0, q), predict(rng.choice(20, m, p=q), rng, 0., q)]) if m else predict(x, rng, 5.0, q)
        for k, w in enumerate((0., 1.)):
            p = trace(P, E, x, q, weight=w); R[k, a, t] = np.mean(p == np.arange(n))
        dup[a, t] = 1 - len(set(p)) / n
        if a == 2 and t == 0: keep = (ca, P, p)
ca, P, p = keep; m = R.mean(2); fig, ax = plt.subplots(1, 3, figsize=(12, 3.6)); ax[0].plot(*P[:, :2].T, "o", color=GRAY, ms=4); ax[0].set_title("候選點（60 真、60 假）"); ax[1].plot(*ca[:, :2].T, "-", color=GREEN, lw=4, alpha=.4, label="真主鏈"); ax[1].plot(*P[p][:, :2].T, "o-", color=BLUE, ms=3, lw=1, label="Viterbi 路徑"); ax[1].legend(fontsize=9); ax[1].set_title("加入序列之後")
for a in ax[:2]: a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
for k, (l, c) in enumerate((("只用距離", GRAY), ("距離＋序列", BLUE))): ax[2].errorbar(decoys, m[k], R[k].std(1) / np.sqrt(T), fmt="o-", color=c, label=l, capsize=2)
ax[2].set_ylim(0, 1.05); ax[2].set_xlabel("假候選點的數目"); ax[2].set_title("殘基指派正確的比例"); ax[2].legend(fontsize=9); save(fig, "trace")
print("假候選點  ", *[f"{v:5d}" for v in decoys]); print("只用距離  ", *[f"{v:5.2f}" for v in m[0]]); print("加入序列  ", *[f"{v:5.2f}" for v in m[1]]); print("重複使用的候選點比例", *[f"{v:5.2f}" for v in dup.mean(1)])
value(d0=100 * m[0, 0], s0=100 * m[1, 0], d2=100 * m[0, 2], s2=100 * m[1, 2], s3=100 * m[1, 3], dup=100 * dup.mean(1)[2], dup3=100 * dup.mean(1)[3])
