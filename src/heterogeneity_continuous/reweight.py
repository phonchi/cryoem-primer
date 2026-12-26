"""用影像替一組候選構形重新加權，再看候選少了一種時會怎樣。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY, RED
from _toy import blobs

def em_weights(L, w, iters=400):
    """L:(n,M) 是 log p(y_i | 構形 m)。最大化 Σ_i log Σ_m w_m p(y_i|m)。"""
    G = np.exp(L - L.max(1, keepdims=True))
    for _ in range(iters):
        r = G * w; r /= r.sum(1, keepdims=True)          # 每張影像屬於各構形的後驗機率
        w = r.mean(0)                                    # 新的權重
    return w

# hide
rng = np.random.default_rng(5); p, M, n = 24, 60, 4000; th = np.radians(np.linspace(-70, 70, M)); T = np.stack([blobs(p, [(0, 0, 3., 1.), (-6, 4, 2, .8), (7.2 * np.cos(u), 7.2 * np.sin(u), 2., 1.4)]) for u in th]); d = np.degrees(th)
gs = lambda c, s: np.exp(-(d - c) ** 2 / (2 * s * s)); ptrue = .65 * gs(-35, 9) / gs(-35, 9).sum() + .35 * gs(30, 9) / gs(30, 9).sum(); w0 = .3 * gs(-35, 14) / gs(-35, 14).sum() + .7 * gs(25, 16) / gs(25, 16).sum()     # 模擬給的比例有偏差
z = rng.choice(M, n, p=ptrue); nb = 14; grp = np.arange(M) * nb // M; agg = lambda w: np.bincount(grp, w, nb); tv = lambda w: .5 * np.abs(agg(w) - agg(ptrue)).sum()
fig, ax = plt.subplots(1, 4, figsize=(13, 3.1)); cen = np.bincount(grp, d) / np.bincount(grp)
for j, (snr, a) in enumerate(((.1, ax[0]), (.01, ax[1]))):
    s2 = T.var() / snr; Y = T[z] + rng.normal(scale=np.sqrt(s2), size=(n, p * p)); LL = (Y @ T.T - (T ** 2).sum(1) / 2) / s2; hard = np.bincount(LL.argmax(1), minlength=M) / n; w = em_weights(LL, w0.copy(), 200); up = np.maximum(LL + np.log(w0), -np.inf); sm = np.exp(up - up.max(1, keepdims=True)); sm = (sm / sm.sum(1, keepdims=True)).mean(0)
    a.fill_between(cen, agg(ptrue), color=GRAY, alpha=.4, label="真值"); a.plot(cen, agg(w0), ":", color=RED, label="模擬的先驗"); a.plot(cen, agg(hard), "s-", ms=3, lw=1, color=ORANGE, label="硬指派的計數"); a.plot(cen, agg(w), "o-", ms=3, lw=1.5, color=BLUE, label="重新加權"); a.set_title(f"SNR = {snr}"); a.set_xlabel("轉角（度）")
    left = lambda w: w[d < 0].sum(); print(f"SNR {snr}：與真值的總變異距離　先驗 {tv(w0):.3f}，硬指派的計數 {tv(hard):.3f}，只做一次 E 步 {tv(sm):.3f}，重新加權 {tv(w):.3f}；左側比例　真值 {left(ptrue):.2f}，計數 {left(hard):.2f}，重新加權 {left(w):.2f}"); value(**{f"p{j}": tv(w0), f"h{j}": tv(hard), f"w{j}": tv(w), f"s{j}": tv(sm), f"lh{j}": left(hard), f"lw{j}": left(w)})
    if j == 0:
        miss = np.abs(d + 35) > 16; w3 = np.zeros(M); w3[miss] = em_weights(LL[:, miss], w0[miss] / w0[miss].sum(), 200); ax[2].fill_between(cen, agg(ptrue), color=GRAY, alpha=.4, label="真值"); ax[2].plot(cen, agg(w3), "o-", ms=3, lw=1.5, color=BLUE, label="重新加權"); ax[2].axvspan(-51, -19, color=RED, alpha=.12); ax[2].set_title("候選缺了一段（紅色）"); ax[2].set_xlabel("轉角（度）"); ax[2].legend(fontsize=8)
        rs = lambda L, w: np.log(np.exp(L - LL.max(1, keepdims=True)) @ w) + LL.max(1); gap = np.mean(rs(LL, w) - rs(LL[:, miss], w3[miss])); print(f"候選缺一段時：總變異距離 {tv(w3):.3f}，缺口兩側的權重和 {w3[(np.abs(d + 35) > 16) & (np.abs(d + 35) < 24)].sum():.2f}（真值 {ptrue[(np.abs(d + 35) > 16) & (np.abs(d + 35) < 24)].sum():.2f}）；平均對數概似低 {gap:.2f}"); value(tvm=tv(w3), edge=w3[(np.abs(d + 35) > 16) & (np.abs(d + 35) < 24)].sum(), gap=gap)
        ess = [1 / np.sum(em_weights(LL, w0.copy(), k) ** 2) for k in (1, 5, 20, 100, 400, 1500)]; tvs = [.5 * np.abs(em_weights(LL, w0.copy(), k) - ptrue).sum() for k in (1, 5, 20, 100, 400, 1500)]; ax[3].semilogx((1, 5, 20, 100, 400, 1500), ess, "o-", color=GREEN); ax[3].set_title("有效構形數 1/Σw²"); ax[3].set_xlabel("EM 輪數"); print("EM 輪數 1,5,20,100,400,1500：有效構形數", np.round(ess, 1), "，逐構形的距離", np.round(tvs, 3)); value(ess0=ess[0], ess1=ess[-1], fine0=min(tvs), fine1=tvs[-1])
ax[0].legend(fontsize=8); save(fig, "reweight")
