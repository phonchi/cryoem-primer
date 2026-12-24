"""PU learning：只有少量正例標記時的四種訓練目標。"""
import numpy as np
from sklearn.metrics import average_precision_score
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY, PURPLE, RED

sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -40, 40)))
# sigmoid 損失 l(z) = σ(-z)，導數 l'(z) = -σ(z)σ(-z)；logistic 損失 log(1+e^{-z})，導數 -σ(-z)
l, dl = lambda z: sig(-z), lambda z: -sig(z) * sig(-z)

def gradient(kind, gp, gu, pi, yu=None):
    """回傳（風險估計值, 對 gp 的導數, 對 gu 的導數）。gp、gu 是標記正例與未標記資料的分數。"""
    n, N = len(gp), len(gu)
    if kind == "PN":                                     # 對照：未標記資料的答案全給
        s = np.where(yu, 1, -1); return l(s * gu).mean(), 0 * gp, s * dl(s * gu) / N
    if kind == "naive":                                  # 未標記全當負例，兩組各自平均後依 π 加權
        return pi * l(gp).mean() + (1 - pi) * l(-gu).mean(), pi * dl(gp) / n, -(1 - pi) * dl(-gu) / N
    pos, neg = pi * l(gp).mean(), l(-gu).mean() - pi * l(-gp).mean()
    if kind == "uPU" or neg >= 0: return pos + neg, pi * (dl(gp) + dl(-gp)) / n, -dl(-gu) / N
    if kind == "nnPU": return pos, -pi * dl(-gp) / n, dl(-gu) / N       # 負例風險為負：只對它做反方向更新
    raise ValueError(kind)

def ge_binomial(gp, gu, pi):
    """Topaz 的目標：正例 logistic 損失 + 批次中正例數的分布與 Binomial(N, π) 的交叉熵（常態近似）。"""
    s, N = sig(gu), len(gu); mu, v = s.sum(), (s * (1 - s)).sum(); V = N * pi * (1 - pi)
    dmu = (mu - N * pi) / V; loss = np.log1p(np.exp(-gp)).mean() + ((mu - N * pi) ** 2 + v) / (2 * V)
    return loss, -sig(-gp) / len(gp), (dmu + (1 - 2 * s) / (2 * V)) * s * (1 - s)

# hide
rng = np.random.default_rng(9); D, pi, nl, N = 10, .1, 60, 2000
def draw(y, rng):                                        # 粒子有兩類外觀；背景有一小群像粒子的污染
    X = rng.normal(size=(len(y), D)); a = rng.random(len(y)) < .5; X[:, 0] += np.where(y & a, 2.6, 0); X[:, 1] += np.where(y & ~a, 2.6, 0)
    junk = ~y & (rng.random(len(y)) < .05); X[:, 2] += 3 * junk; X[:, 0] += 1.5 * junk; return X
M = 400; A = rng.normal(size=(D, M)) * .28; b0 = rng.uniform(0, 2 * np.pi, M); phi = lambda X: np.c_[np.cos(X @ A + b0) * np.sqrt(2 / M) * 4, np.ones(len(X))]
yt = rng.random(20000) < pi; Ft = phi(draw(yt, rng))
def run(kind, seed, steps=1500, lr=.02, wd=1e-4):
    r = np.random.default_rng(seed); yu = r.random(N) < pi; Fu, Fp = phi(draw(yu, r)), phi(draw(np.ones(nl, bool), r)); w = np.zeros(M + 1); m = v = 0 * w; tr = []
    for t in range(1, steps + 1):
        iu = r.integers(0, N, 512); gp, gu = Fp @ w, Fu[iu] @ w
        L_, dp, du = ge_binomial(gp, gu, pi) if kind == "GE" else gradient(kind, gp, gu, pi, yu[iu])
        g = Fp.T @ dp + Fu[iu].T @ du + wd * w; m = .9 * m + .1 * g; v = .999 * v + .001 * g * g; w = w - lr * m / (1 - .9 ** t) / (np.sqrt(v / (1 - .999 ** t)) + 1e-8)
        if t % 50 == 0:
            s = Ft @ w; gu = Fu @ w; gp = Fp @ w; tr.append((t, pi * l(gp).mean() + l(-gu).mean() - pi * l(-gp).mean(), np.where(yt, l(s), l(-s)).mean()))
    s = Ft @ w; h = s > 0; tp = (h & yt).sum(); return average_precision_score(yt, s), 2 * tp / (h.sum() + yt.sum()), h.mean(), np.array(tr)
# 先核對無偏性：固定一個分類器，反覆抽樣
w = rng.normal(size=M + 1) * .3; g = Ft @ w; true = np.where(yt, l(g), l(-g)).mean(); pt = yt.mean(); est = []
for _ in range(4000):
    a, b = g[yt][rng.integers(0, yt.sum(), nl)], g[rng.integers(0, len(g), 400)]; R = (pt * l(a).mean(), l(-b).mean() - pt * l(-a).mean(), (1 - pt) * l(-b).mean()); est.append((R[0] + R[1], R[0] + max(R[1], 0), R[0] + R[2]))
E1, E2, E3 = np.mean(est, 0); se = np.std(est, 0)[0] / np.sqrt(4000)
print(f"固定分類器：真實風險 {true:.4f}；uPU 平均 {E1:.4f}（標準誤 {se:.4f}）；nnPU 平均 {E2:.4f}；未標記當負例 {E3:.4f}")
kinds = {"PN": "全部標記（對照）", "naive": "未標記當負例", "uPU": "無偏 uPU", "nnPU": "非負 nnPU", "GE": "GE-binomial"}; res = {k: [run(k, s) for s in range(8)] for k in kinds}
print(f"標記正例 {nl}，未標記 {N}，π = {pi}；8 次重複的平均（標準差）\n                    AP            F1（門檻 0）   判為粒子的比例")
for k, n in kinds.items(): a = np.array([r[:3] for r in res[k]]); print(f"{n:<12s}" + "  ".join(f"{x:6.2f}（{y:.2f}）" for x, y in zip(a.mean(0), a.std(0))))
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4)); col = dict(PN=GRAY, naive=RED, uPU=ORANGE, nnPU=BLUE, GE=GREEN)
for k in ("uPU", "nnPU"):
    t = res[k][0][3]; ax[0].plot(t[:, 0], t[:, 1], color=col[k], label=f"{k} 訓練風險"); ax[0].plot(t[:, 0], t[:, 2], "--", color=col[k], label=f"{k} 測試風險")
ax[0].axhline(0, color=GRAY, lw=.8, ls=":"); ax[0].set_xlabel("更新次數"); ax[0].set_title("訓練風險與測試風險"); ax[0].legend(fontsize=8)
for a, j, ti in [(ax[1], 0, "平均 precision（只看排序）"), (ax[2], 1, "F1（門檻 0）")]:
    for i, k in enumerate(kinds): x = [r[j] for r in res[k]]; a.plot(np.full(8, i) + np.linspace(-.12, .12, 8), x, "o", color=col[k], ms=4, alpha=.6); a.plot([i - .25, i + .25], [np.mean(x)] * 2, color=col[k], lw=2.5)
    a.set_xticks(range(5), ["全標記", "當負例", "uPU", "nnPU", "GE"]); a.set_title(ti); a.set_ylim(0, 1)
save(fig, "pu"); value(true=true, e1=E1, e2=E2, e3=E3, se=se, **{f"{k}ap": np.mean([r[0] for r in res[k]]) for k in kinds}, **{f"{k}f": np.mean([r[1] for r in res[k]]) for k in kinds}, **{f"{k}h": np.mean([r[2] for r in res[k]]) for k in kinds})
