"""密度圖的逐體素檢定：3σ、Bonferroni、BH 與 BY。"""
import numpy as np
from scipy.stats import norm
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, RED, GRAY
from _fsc import molecule, noise_with, shells

def adjusted(p, dependent=True):
    """Benjamini–Hochberg 的 q 值；dependent=True 時乘上 Σ1/i，成為 Benjamini–Yekutieli。"""
    m = p.size; o = np.argsort(p, axis=None)
    c = np.sum(1 / np.arange(1, m + 1)) if dependent else 1.0
    q = np.minimum.accumulate((p.ravel()[o] * m * c / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m); out[o] = np.minimum(q, 1)
    return out.reshape(p.shape)

# hide
rng = np.random.default_rng(8); L = 48; s = shells(L); V, _ = molecule(L, 260, rad=.26, width=1.3); V = np.where(V > .25, V, 0); null = V == 0
P = np.where(s < 14, 1.0, 0) ; P = P / P.mean() * 1.0; x = np.arange(L) - L // 2
rr = np.sqrt(sum(g ** 2 for g in np.meshgrid(x, x, x, indexing="ij"))); bg = (rr > .42 * L) & null; amp = 2.4
P = P * 1.0; names = ["3σ", "Bonferroni", "BH 1%", "BY 1%"]; F, W, thr = [], [], []
for t in range(12):
    N = noise_with(P * L ** 3, rng); N /= N.std(); Y = amp * V + N
    mu, sd = Y[bg].mean(), Y[bg].std(); z = (Y - mu) / sd; p = norm.sf(z)
    calls = [z > 3, p < .01 / p.size, adjusted(p, False) < .01, adjusted(p) < .01]
    F.append([(c & null).sum() / max(c.sum(), 1) for c in calls]); W.append([(c & ~null).sum() / (~null).sum() for c in calls]); thr.append([z[c].min() for c in calls])
F, W, thr = np.array(F), np.array(W), np.array(thr).mean(0)
fig, ax = plt.subplots(1, 5, figsize=(12, 2.7)); show(ax[0], V[L // 2], "真實密度"); show(ax[1], Y[L // 2], "加上雜訊")
for a, c, n in zip(ax[2:], (calls[0], calls[2], calls[3]), ("大於 3σ", "BH，1%", "BY，1%")):
    im = np.zeros((L, L, 3)) + 1; k = c[L // 2]; nl = null[L // 2]; im[k & ~nl] = [.12, .37, .75]; im[k & nl] = [.85, .2, .15]; show(a, im, n)
save(fig, "fdr")
print(f"體素 {L**3}，真正有密度的占 {1-null.mean():.1%}\n方法        z 門檻  錯誤比例  找到的比例")
for i, n in enumerate(names): print(f"{n:10s} {thr[i]:6.2f} {F[:,i].mean():8.4f} {W[:,i].mean():8.3f}")
value(f3=100 * F[:, 0].mean(), fb=100 * F[:, 2].mean(), fy=100 * F[:, 3].mean(), w3=W[:, 0].mean(), wb=W[:, 2].mean(), wy=W[:, 3].mean(), wbon=W[:, 1].mean(), tb=thr[2], ty=thr[3], tbon=thr[1], cm=np.sum(1 / np.arange(1, L ** 3 + 1)), nn=L ** 3)
