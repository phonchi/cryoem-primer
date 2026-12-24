"""教學版與實驗室 RE2DC 套件對照（同一批 ASPIRE 影像）"""
import numpy as np
from sklearn.metrics import adjusted_rand_score as ari
from rsup_em.core.gamma_sup import Clustering_sup_r3
from rsup_em.preprocessing.two_sdr import TwoSDR_t
from _lab import value
from _gsup import gamma_sup, groups
from _views import views, mpca_scores

Y, clean, z, sig = views(20, [50] * 20, snr=0.2, L=32, seed=0)
mine = mpca_scores(Y, 8, 12) / sig
F = np.asarray(TwoSDR_t(Y, 8, 8, 12)[0]) / sig                          # 套件的兩階段降維
print("降維係數的差距（不計正負號）", f"{np.abs(np.abs(mine) - np.abs(F)).max():.1e}")
print("\n  τ     教學版 群數  ARI |  套件動態版 群數  ARI"); best = np.zeros(2)
for tau in (1.4, 1.6, 1.8, 2.0, 2.2, 2.6):
    out = [groups(gamma_sup(F, tau, iters=30) / tau, 0.05), Clustering_sup_r3(F / tau, 0.025).ravel()]
    a = [ari(z, l) for l in out]; best = np.maximum(best, a)
    print(f"{tau:4.1f}" + " |".join(f"{len(set(l)):12d} {x:9.2f}" for l, x in zip(out, a)))
value(a=best[0], b=best[1])
