"""門檻：純雜訊會給多少偽陽性，以及用 Benjamini–Hochberg 控制錯誤比例。"""
import numpy as np
from scipy.stats import norm
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _mic import match, micrograph, nms, templates
from _ncc import MASK, fast_ncc

def bh(p, q, m):
    """m 個檢定中，p 值由小到大比較 q·i/m；回傳要拒絕的個數（p 已排序）。"""
    ok = np.flatnonzero(p <= q * np.arange(1, len(p) + 1) / m)
    return ok[-1] + 1 if len(ok) else 0

# hide
rng = np.random.default_rng(14); L, n = 512, 60; T = templates(10, rng); m = MASK.sum()
inside = lambda c: np.all((c >= 20) & (c < L - 20), 1)
def peaks(y):
    S, _ = fast_ncc(y, T, MASK); c, s = nms(S, -1, 22); k = inside(c); return c[k], s[k], S[20:-20, 20:-20]
null = []; pix = []
for _ in range(16):
    _, s, S = peaks(rng.normal(size=(L, L))); null.append(s); pix.append(S.ravel()[::7])
cnt = np.mean([len(s) for s in null]); null = np.sort(np.concatenate(null)); pix = np.concatenate(pix); g = np.linspace(.1, .35, 200)
one = lambda c: norm.sf(c * np.sqrt(m)); fp = lambda c: (null >= c).sum() / 16
qs = [.05, .1, .2, .4]; FDR = np.zeros((len(qs), 12)); REC = FDR.copy(); pr = []
for i in range(12):
    y, xy = micrograph(L, n, rng, amp=rng.uniform(1.8, 4.0, n)); c, s, _ = peaks(y); ok = match(c, xy, 7)
    p = (1 + (null[None] >= s[:, None]).sum(1)) / (1 + len(null))                                        # 峰值的 p 值，由純雜訊校準
    for j, q in enumerate(qs):
        k = bh(p, q, len(p)); FDR[j, i] = 1 - ok[:k].mean() if k else 0; REC[j, i] = ok[:k].sum() / n
    pr.append((s, ok))
print(f"純雜訊影像：每張平均 {cnt:.0f} 個峰；單一模板、單一位置的標準差 1/√m = {1/np.sqrt(m):.3f}")
for c in (.15, .2, .25): print(f"門檻 {c:.2f}：單一檢定的機率 {one(c):.1e}；每張影像的偽陽性 {fp(c):6.2f} 個")
print("設定的 q  實際錯誤比例  recall"); [print(f"{q:7.2f} {a.mean():12.3f} {b.mean():9.2f}") for q, a, b in zip(qs, FDR, REC)]
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
ax[0].semilogy(g, one(g), color=GRAY, label="單一模板（常態近似）"); ax[0].semilogy(g, [np.mean(pix >= c) for c in g], color=BLUE, label="120 個模板取最大"); ax[0].semilogy(g, np.minimum(1, 120 * one(g)), color=ORANGE, ls="--", label="Bonferroni 上限 120×")
ax[0].set_ylim(1e-6, 2); ax[0].set_xlabel("NCC 門檻"); ax[0].set_title("純雜訊中，一個位置過門檻的機率", fontsize=11); ax[0].legend(fontsize=8)
s = np.concatenate([a for a, _ in pr]); k = np.concatenate([b for _, b in pr]); b = np.linspace(.08, .5, 45)
ax[1].hist(null, b, weights=np.full(len(null), 1 / 16), color=GRAY, alpha=.7, label="純雜訊影像"); ax[1].hist(s[k], b, weights=np.full(k.sum(), 1 / 12), color=GREEN, alpha=.7, label="真實粒子")
ax[1].set_xlabel("峰值的 NCC"); ax[1].set_title("每張影像的峰值數"); ax[1].legend(fontsize=8.5)
ax[2].plot([0, .45], [0, .45], color=GRAY, ls=":"); ax[2].errorbar(qs, FDR.mean(1), FDR.std(1) / np.sqrt(12), fmt="o-", color=BLUE, label="實際錯誤比例"); ax[2].plot(qs, REC.mean(1), "s-", color=GREEN, label="recall"); ax[2].set_xlabel("設定的 q"); ax[2].set_ylim(0, 1); ax[2].set_title("BH 校正的結果"); ax[2].legend(fontsize=8.5)
save(fig, "threshold")
c = float(np.interp(1, [fp(x) for x in g[::-1]], g[::-1]))
value(cnt=cnt, sd=1 / np.sqrt(m), one20=one(.2), fp15=fp(.15), fp20=fp(.2), fp25=fp(.25), c1=c, **{f"f{int(100*q)}": a.mean() for q, a in zip(qs, FDR)}, **{f"r{int(100*q)}": a.mean() for q, a in zip(qs, REC)})
