"""大類別平均比較乾淨，會把別類的影像吸過去；和理論值比較，並試三種補救。"""
import numpy as np
from scipy.stats import norm

def trial(delta2, d, M0, M1, rng, ntest=300):
    """兩類、σ=1、已對齊。用 M0、M1 張影像做平均，再分類「沒有參與平均」的第 1 類影像。"""
    mu1 = np.zeros(d); mu1[0] = np.sqrt(delta2)                       # μ_0 = 0，‖μ_1 − μ_0‖² = delta2
    X0, X1 = rng.normal(size=(M0, d)), mu1 + rng.normal(size=(M1, d)); A0, A1 = X0.mean(0), X1.mean(0)
    dist = lambda X: np.stack([((X - A0) ** 2).sum(1), ((X - A1) ** 2).sum(1)], 1)
    y = mu1 + rng.normal(size=(ntest, d)); D = dist(y)
    wrong = lambda S: np.mean(S[:, 0] < S[:, 1])
    fix = D - d * np.array([1 / M0, 1 / M1])                          # 扣掉平均影像自己的雜訊能量
    DA, DB = dist(X0), dist(X1); own = np.mean(DB[:, 0] < DB[:, 1])   # 參與平均的影像自己
    raw = (DA.copy(), DB.copy()); DA[:, 0] *= (M0 / (M0 - 1)) ** 2; DB[:, 1] *= (M1 / (M1 - 1)) ** 2      # 成員和「不含自己的平均」的距離
    rank = lambda S, v: np.mean(S[None] > v[:, None], 1)               # 相似度比成員高的比例
    score = lambda a, b: -np.stack([rank(a[:, 0], D[:, 0]) * rank(b[:, 0], D[:, 0]), rank(b[:, 1], D[:, 1]) * rank(a[:, 1], D[:, 1])], 1)
    return wrong(D), wrong(fix), wrong(score(DA, DB)), own, wrong(score(*raw))

def theory(delta2, d, M0, M1):
    mean = delta2 + d * (1 / M0 - 1 / M1); var = 4 * (delta2 + d * (1 / M0 + 1 / M1))
    return norm.cdf(-mean / np.sqrt(var))

# hide
from _lab import plt, save, value, BLUE, ORANGE, GREEN, PURPLE, GRAY
rng = np.random.default_rng(0); d, D2, M0 = 1200, 16., 1000; Ms = [20, 35, 50, 75, 100, 200, 400, 1000]
R = np.array([np.mean([trial(D2, d, M0, m, rng) for _ in range(12)], 0) for m in Ms]); th = [theory(D2, d, M0, m) for m in Ms]
print(f"d = {d}，‖μ1−μ0‖² = {D2:.0f} σ²，大類 {M0} 張\n小類張數  最小距離  理論   扣除雜訊能量  排名準則  排名（不修正成員）  已參與平均的影像")
for m, r, t in zip(Ms, R, th): print(f"{m:6d}    {r[0]:.2f}     {t:.2f}     {r[1]:.2f}         {r[2]:.2f}        {r[4]:.2f}            {r[3]:.2f}")
Mstar = 1 / (D2 / d + 1 / M0); print(f"平均差為 0 的張數（錯誤率 50%）：M1 = {Mstar:.0f}")
value(Mstar=Mstar, **{f"w{m}": r[0] for m, r in zip(Ms, R)}, **{f"f{m}": r[1] for m, r in zip(Ms, R)}, **{f"c{m}": r[2] for m, r in zip(Ms, R)}, **{f"o{m}": r[3] for m, r in zip(Ms, R)})
fig, ax = plt.subplots(figsize=(6.4, 3.3)); g = np.geomspace(18, 1000, 100)
ax.semilogx(g, [theory(D2, d, M0, m) for m in g], color=BLUE, lw=1.5, label="最小距離（理論）"); ax.plot(Ms, R[:, 0], "o", color=BLUE, label="最小距離（模擬）")
ax.plot(Ms, R[:, 1], "s-", color=GREEN, lw=1.4, label="扣掉平均影像的雜訊能量"); ax.plot(Ms, R[:, 2], "^-", color=ORANGE, lw=1.4, label="排名準則（CL2D 的想法）"); ax.plot(Ms, R[:, 3], "x--", color=GRAY, lw=1.2, label="已參與平均的影像")
ax.axvline(Mstar, color=GRAY, ls=":", lw=1); ax.axhline(.5, color=GRAY, ls=":", lw=1); ax.set_xticks([20, 50, 100, 200, 400, 1000], [20, 50, 100, 200, 400, 1000]); ax.minorticks_off()
ax.set_xlabel("小類別的張數（大類別固定 1,000 張）"); ax.set_ylabel("小類影像被分到大類的比例"); ax.set_ylim(-.02, 1); ax.legend(fontsize=9); save(fig, "attractor")
