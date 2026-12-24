"""異質性的評分：per-image FSC、鄰居重疊與分群指標，各自會被什麼騙過。"""
import logging
import warnings
import numpy as np
from aspire.volume import Volume
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY, RED
warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)

# hide
rng = np.random.default_rng(6); L, M = 32, 60; x = np.arange(L) - L // 2; Z, Yg, X = np.meshgrid(x, x, x, indexing="ij"); core = [(*rng.normal(size=3) * 3.2, 1.2) for _ in range(40)]; arm = [(7 + rng.normal() * 1.5, rng.normal() * 1.3, rng.normal() * 1.3, 1.2) for _ in range(9)]
G = lambda c: np.exp(-((X - c[0]) ** 2 + (Yg - c[1]) ** 2 + (Z - c[2]) ** 2) / (2 * c[3] ** 2))
C0 = sum(G(c) for c in core); rot = lambda c, t: (c[0] * np.cos(t) - c[1] * np.sin(t), c[0] * np.sin(t) + c[1] * np.cos(t), c[2], c[3]); th = np.radians(np.linspace(-50, 50, M)); V = np.stack([C0 + sum(G(rot(c, t)) for c in arm) for t in th]).astype(np.float32)
# show
def fsc_auc(A, B):
    """每個構形各算一條 FSC，再取曲線下面積（範圍 0 到 0.5）。"""
    _, c = Volume(A, pixel_size=1.).fsc(Volume(B, pixel_size=1.), cutoff=.5); c = np.atleast_2d(c); f = np.linspace(0, .5, c.shape[1]); return np.trapezoid(c, f, axis=1)

def neighbor(E, t, k=10):
    """潛空間的 k 近鄰中，有多少也是真構形的 k 近鄰。"""
    a, b = (NearestNeighbors(n_neighbors=k + 1).fit(q).kneighbors(q)[1][:, 1:] for q in (E, t)); return np.mean([len(set(i) & set(j)) / k for i, j in zip(a, b)])
# hide
nz = lambda s, r: np.random.default_rng(r).normal(scale=s, size=V.shape).astype(np.float32); s0 = V.std() * .7; grp = np.arange(M) * 6 // M; six = np.stack([V[grp == k].mean(0) for k in range(6)])[grp]
wrong = V[::-1]
meth = [("完美結構加雜訊", V + nz(s0, 1)), ("6 類的平均", six + nz(s0 / 3, 2)), ("只有平均結構", np.repeat(V.mean(0, keepdims=True), M, 0)), ("運動方向相反", wrong)]
mask = ((X ** 2 + Yg ** 2 + Z ** 2 < 14 ** 2) * ((np.hypot(X, Yg) > 4.5) & (X > 2) & (abs(Z) < 6))).astype(np.float32); res = []
for nm, Q in meth: a, b = fsc_auc(Q, V).mean(), fsc_auc(Q * mask, V * mask).mean(); res.append((a, b)); print(f"{nm}：per-conformation FSC-AUC 整體 {a:.3f}，只看活動區 {b:.3f}")
n = 1500; t = rng.uniform(-1, 1, n); lab = np.digitize(t, np.linspace(-1, 1, 7)[1:-1]); em = [("準確", t[:, None] + rng.normal(scale=.05, size=(n, 1))), ("換刻度", np.sign(t)[:, None] * np.abs(t[:, None]) ** 3 + 0), ("拆成兩段", np.stack([t + 5 * (t > .1), 0 * t], 1)), ("雜訊大", t[:, None] + rng.normal(scale=.5, size=(n, 1)))]; r2 = []
for nm, E in em: k = KMeans(6, n_init=5, random_state=0).fit_predict(E); r2.append((neighbor(E, t[:, None], 50), adjusted_rand_score(lab, k))); print(f"潛座標{nm}：鄰居重疊 {r2[-1][0]:.3f}，k-means 的 ARI {r2[-1][1]:.3f}")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
for a, R, nm, lb in ((ax[0], res, [m[0] for m in meth], ("整體 FSC-AUC", "只看活動區")), (ax[1], r2, [e[0] for e in em], ("鄰居重疊", "k-means ARI"))):
    k = np.arange(len(R)); a.bar(k - .2, [r[0] for r in R], .38, color=BLUE, label=lb[0]); a.bar(k + .2, [r[1] for r in R], .38, color=ORANGE, label=lb[1]); a.set_xticks(k, nm, fontsize=9); a.legend(fontsize=8, ncol=2, loc="upper right"); a.set_ylim(0, (.62 if a is ax[0] else 1.25))
ax[0].set_title("四種重建結果"); ax[1].set_title("四種潛座標"); save(fig, "metrics"); value(**{f"a{j}": r[0] for j, r in enumerate(res)}, **{f"m{j}": r[1] for j, r in enumerate(res)}, **{f"k{j}": r[0] for j, r in enumerate(r2)}, **{f"r{j}": r[1] for j, r in enumerate(r2)})
