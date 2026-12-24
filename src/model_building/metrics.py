"""EMRinger 的 z 與計數型指標的抽樣誤差。"""
import numpy as np
from scipy.stats import beta, chi2, norm
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY

def emringer(angle, height, n_thr=20):
    """angle：每個殘基密度峰的 χ1（度，5° 一格）；height：峰的高度。回傳每個門檻的 z 與分數。"""
    dist = np.min(np.abs((angle[:, None] - np.array([60, 180, 300]) + 180) % 360 - 180), axis=1); rot = dist <= 30
    thr = np.linspace(height.min(), np.quantile(height, .98), n_thr); z = []
    for t in thr:
        k = height >= t; n = k.sum(); z.append((rot[k].sum() - n * 39 / 72) / np.sqrt(n * 39 / 72 * 33 / 72))
    return thr, np.array(z), 10 * np.array(z) / np.sqrt(len(angle))

def binom_ci(k, n, a=.05):
    """Clopper–Pearson 區間。"""
    return (0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)), (1 if k == n else beta.ppf(1 - a / 2, k + 1, n - k))

# hide
rng = np.random.default_rng(1); grid = np.arange(0, 360, 5)
def sim(n, good, rng):                                                     # good：峰反映真側鏈的比例，越高的峰越可信
    h = rng.gamma(4, 1, n); ok = rng.random(n) < good * h / (h + 2); a = rng.choice(grid, n); a[ok] = (np.round((rng.choice([60, 180, 300], ok.sum()) + rng.normal(0, 12, ok.sum())) / 5) * 5) % 360
    return a, h
null = [emringer(*sim(300, 0, rng)) for _ in range(2000)]; z0 = np.array([a[1][0] for a in null]); zm = np.array([a[1].max() for a in null]); S = {n: [emringer(*sim(n, .7, rng))[2].max() for _ in range(300)] for n in (100, 300, 1000, 3000)}
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4)); b = np.linspace(-4, 5, 46); ax[0].hist(z0, b, density=True, color=BLUE, alpha=.55, label="固定門檻"); ax[0].hist(zm, b, density=True, color=ORANGE, alpha=.55, label="對 20 個門檻取最大"); ax[0].plot(b, norm.pdf(b), "k--", lw=1.2, label="標準常態"); ax[0].legend(fontsize=9); ax[0].set_title("側鏈峰完全隨機時的 z"); ax[0].set_yticks([])
ax[1].errorbar(list(S), [np.mean(v) for v in S.values()], [np.std(v) for v in S.values()], fmt="o-", color=BLUE, capsize=3); ax[1].set_xscale("log"); ax[1].set_xlabel("殘基數"); ax[1].set_title("同樣品質下的 EMRinger 分數"); ax[1].set_ylim(0, None)
ns = np.array([100, 200, 300, 500, 1000, 3000]); [ax[2].plot(ns, [100 * binom_ci(int(round(p * n)), n)[1] for n in ns], "o-", color=c, label=f"觀察到 {100*p:g}%") for p, c in ((0, BLUE), (.01, ORANGE))]; ax[2].plot(ns, 300 / ns, "k:", lw=1.2, label="$3/n$"); ax[2].set_xscale("log"); ax[2].set_xlabel("殘基數"); ax[2].set_title("離群比例的 95% 上限（%）"); ax[2].legend(fontsize=9)
save(fig, "metrics"); c = 12; lo, hi = chi2.ppf(.025, 2 * c) / 2, chi2.ppf(.975, 2 * c + 2) / 2; u = binom_ci(0, 300)[1]
print(f"隨機峰：固定門檻 z > 1.645 的比例 {np.mean(z0>1.645):.3f}；取最大之後 {np.mean(zm>1.645):.3f}，平均 {zm.mean():.2f}"); [print(f"殘基 {n:5d}：分數 {np.mean(v):.2f} ± {np.std(v):.2f}") for n, v in S.items()]
print(f"300 個殘基 0 個離群：真比例的 95% 上限 {100*u:.1f}%"); print(f"4000 個原子 12 個衝突：clashscore 3.0，95% 區間 {lo/4:.1f}–{hi/4:.1f}")
value(f0=100 * np.mean(z0 > 1.645), fm=100 * np.mean(zm > 1.645), zm=zm.mean(), s1=np.mean(S[100]), d1=np.std(S[100]), s3=np.mean(S[3000]), d3=np.std(S[3000]), u=100 * u, lo=lo / 4, hi=hi / 4)
