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
print(" SNR  同質性  完整性  V-measure  採用比例")
for snr in (1.0, 0.5, 0.2):
    out = []
    for seed in (0, 1):
        Y, _, z, sig = data(sizes, snr, seed=seed); lab = small_re2dc(Y, sig, cluster, reduce=reduce)[0]; out.append([*hcv(z, lab), (lab >= 0).mean()])
    v = np.mean(out, 0); print(f"{snr:4}" + "".join(f"{x:8.2f}" for x in v)); value(**{f"v{str(snr).replace('.', '')}": v[2]})
