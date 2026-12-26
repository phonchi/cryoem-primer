"""主動學習：同一組起始標註、同一個測試集，比較幾種挑選候選粒子的規則。"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, PURPLE, RED, GRAY
from _spa import project, random_rotations, grid


def candidates(n, frac, rng, L=32, snr=0.1):
    """候選小圖：粒子、汙染物（亮盤或亮邊）、純雜訊。"""
    X, Y = grid(L)
    k = rng.choice(3, n, p=[frac, (1 - frac) * .4, (1 - frac) * .6])
    x = np.zeros((n, L, L))
    p = k == 0
    x[p] = project(random_rotations(p.sum(), rng), L, shifts=rng.normal(scale=1.0, size=(p.sum(), 2)))
    sd = x[p].std()
    for i in np.flatnonzero(k == 1):
        r, a, c = rng.uniform(5, 12), rng.uniform(0, 2 * np.pi), rng.normal(size=2) * 3
        b = (X - c[0]) ** 2 + (Y - c[1]) ** 2 < r * r if rng.random() < .5 else np.cos(a) * X + np.sin(a) * Y > r
        x[i] = b / b.std() * sd * rng.uniform(.5, 1.2)
    x += rng.normal(scale=sd / np.sqrt(snr), size=x.shape)
    x -= x.mean((1, 2), keepdims=True)
    return x.reshape(n, -1), p.astype(int)


def farthest(Z, lab, k):
    """k-center 貪婪法：每次挑離已標註集合最遠的一個。"""
    d = np.min(((Z[:, None] - Z[lab][None]) ** 2).sum(-1), 1)
    out = []
    for _ in range(k):
        i = int(d.argmax()); out.append(i)
        d = np.minimum(d, ((Z - Z[i]) ** 2).sum(1))
    return out


def query(rule, p, Z, lab, k, rng):
    rest = np.setdiff1d(np.arange(len(p)), lab)
    if rule == "隨機":
        return rng.choice(rest, k, replace=False)
    if rule == "熵（最接近 0.5）":
        return rest[np.argsort(abs(p[rest] - .5))[:k]]
    if rule == "最高機率":
        return rest[np.argsort(-p[rest])[:k]]
    if rule == "先不確定再分散":
        top = rest[np.argsort(abs(p[rest] - .5))[:5 * k]]
        pool = np.r_[lab, top]
        return pool[farthest(Z[pool], np.arange(len(lab)), k)]


RULES = ["隨機", "熵（最接近 0.5）", "先不確定再分散", "最高機率"]
INIT, STEP, ROUNDS, REP = 20, 20, 9, 20
F1 = np.zeros((4, REP, ROUNDS)); AP = F1.copy(); ACC = np.zeros((4, REP))
for r in range(REP):
    rng = np.random.default_rng(100 + r)
    x, y = candidates(1500, 0.2, rng)
    xt, yt = candidates(1500, 0.2, rng)
    pca = PCA(20, random_state=0).fit(x)                       # 沒有用到標籤
    Z, Zt = pca.transform(x), pca.transform(xt)
    s = Z.std(0); Z, Zt = Z / s, Zt / s
    while True:
        start = rng.choice(1500, INIT, replace=False)
        if 2 <= y[start].sum():
            break
    for a, rule in enumerate(RULES):
        lab, rg = start.copy(), np.random.default_rng(r)
        for t in range(ROUNDS):
            clf = LogisticRegression(C=0.3, max_iter=500).fit(Z[lab], y[lab])
            F1[a, r, t] = f1_score(yt, clf.predict(Zt)); AP[a, r, t] = average_precision_score(yt, clf.decision_function(Zt))
            if t < ROUNDS - 1:
                lab = np.r_[lab, query(rule, clf.predict_proba(Z)[:, 1], Z, lab, STEP, rg)]
        ACC[a, r] = y[lab[INIT:]].mean()

n = INIT + STEP * np.arange(ROUNDS)
print(f"{REP} 次重複，標註 {n[-1]} 個候選之後")
print("                  平均 precision AP（標準差）  F1（標準差）  查詢到粒子的比例")
for a, rule in enumerate(RULES):
    print(f"{rule:<14s} {AP[a, :, -1].mean():.3f} ({AP[a, :, -1].std(ddof=1):.3f})   {F1[a, :, -1].mean():.3f} ({F1[a, :, -1].std(ddof=1):.3f})   {ACC[a].mean():.2f}")
d = AP[1, :, -1] - AP[0, :, -1]
target = AP[0].mean(0)[-1]
need = [int(n[np.argmax(AP[a].mean(0) >= target)]) if (AP[a].mean(0) >= target).any() else -1 for a in range(4)]
print("達到隨機取樣最後的平均 AP 所需標註數", dict(zip(RULES, need)))
print(f"熵法減隨機法的 AP 差：{d.mean():.3f}，標準誤 {d.std(ddof=1) / np.sqrt(REP):.3f}")
value(**{f"ap{a}": AP[a, :, -1].mean() for a in range(4)}, **{f"sd{a}": AP[a, :, -1].std(ddof=1) for a in range(4)},
      **{f"f{a}": F1[a, :, -1].mean() for a in range(4)}, **{f"acc{a}": ACC[a].mean() for a in range(4)},
      **{f"need{a}": need[a] for a in range(4)}, n=int(n[-1]), rep=REP, d=d.mean(), se=d.std(ddof=1) / np.sqrt(REP))

# hide
fig, ax = plt.subplots(1, 3, figsize=(12.6, 3.6))
C = [GRAY, BLUE, PURPLE, ORANGE]
for a, rule in enumerate(RULES):
    for q, M in ((0, AP), (1, F1)):
        m, se = M[a].mean(0), M[a].std(0, ddof=1) / np.sqrt(REP)
        ax[q].plot(n, m, "o-", color=C[a], ms=4, label=rule); ax[q].fill_between(n, m - 2 * se, m + 2 * se, color=C[a], alpha=.15)
ax[0].set(xlabel="已標註候選數", ylabel="測試集平均 precision", title="排序能力"); ax[1].set(xlabel="已標註候選數", ylabel="測試集 F1", title="門檻 0.5 的分類")
ax[0].legend(fontsize=9)
ax[2].barh(range(4), ACC.mean(1), color=C); ax[2].axvline(.2, color=RED, ls="--", lw=1.2); ax[2].set_yticks(range(4), RULES)
ax[2].invert_yaxis(); ax[2].set(xlabel="查詢到的候選中粒子的比例", title="接受率")
save(fig, "active")
rng = np.random.default_rng(100); x, y = candidates(1500, .2, rng)
