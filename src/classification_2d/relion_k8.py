"""同一批影像、同一個亂數種子，只把 relion_refine 的類別數改成 8。"""
import numpy as np
from sklearn.metrics import adjusted_rand_score, homogeneity_completeness_v_measure
from _cl import make_data
from _rel import relion2d

Y, z, *_, sigma = make_data()
c, pmax, A = relion2d(Y / sigma, K=8, seed=1)
N = np.zeros((5, 8), int); np.add.at(N, (z, c), 1)                  # 列：真方向；行：RELION 的類別

# hide
from _lab import value
h, m, _ = homogeneity_completeness_v_measure(z, c); print("RELION K = 8 的列聯表（列是真方向，行是類別）"); print(N[:, np.argsort(-N.sum(0))])
print(f"同質性 {h:.2f}，完整性 {m:.2f}，ARI {adjusted_rand_score(z, c):.2f}"); value(h=h, c=m, a=adjusted_rand_score(z, c))
