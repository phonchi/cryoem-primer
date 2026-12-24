"""把降維與動態 γ-SUP 換成實驗室的 RE2DC 套件"""
import numpy as np
from sklearn.metrics import homogeneity_completeness_v_measure as hcv
from rsup_em.core.gamma_sup import Clustering_sup_r3
from rsup_em.preprocessing.two_sdr import TwoSDR_t
from _lab import value
from _align import data, small_re2dc

sizes = [200] * 4 + [25] * 8
cluster = lambda F, tau: np.unique(Clustering_sup_r3(np.ascontiguousarray(F / tau, dtype=np.float32), 0.025).ravel(), return_inverse=True)[1]
reduce = lambda X: np.asarray(TwoSDR_t(X, 8, 8, 12)[0])

def small_found(z, lab):
    """有幾個小類找到自己的群：某群過半數是它，而且收了它一半以上的影像。"""
    ok = 0
    for k in range(4, len(sizes)):
        c = lab[(z == k) & (lab >= 0)]
        if len(c): g = np.bincount(c).argmax(); ok += (c == g).sum() * 2 >= sizes[k] and (z[lab == g] == k).mean() > .5
    return ok

print("兩份資料各執行三次的平均\n SNR  同質性  完整性  V-measure（最低–最高）  採用比例  找到的小類（共 8）")
for snr in (1.0, 0.5, 0.2):
    out = []
    for seed in (0, 1):
        Y, _, z, sig = data(sizes, snr, seed=seed)
        for rep in range(3):                                          # 近鄰搜尋是近似的，每次略有不同
            lab = small_re2dc(Y, sig, cluster, reduce=reduce)[0]; out.append([*hcv(z, lab), (lab >= 0).mean(), small_found(z, lab)])
    v = np.mean(out, 0); a = np.array(out)[:, 2]; key = str(snr).replace(".", "")
    print(f"{snr:4}{v[0]:8.2f}{v[1]:8.2f}{v[2]:10.2f}（{a.min():.2f}–{a.max():.2f}）{v[3]:10.2f}{v[4]:12.1f}"); value(**{f"v{key}": v[2], f"s{key}": v[4], f"lo{key}": a.min(), f"hi{key}": a.max()})
