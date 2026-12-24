"""同一批影像交給 relion_refine 做二維分類，和自寫 ML2D 比較。"""
import numpy as np
from sklearn.metrics import adjusted_rand_score as ari
from _cl import Poses, make_data, register
from _rel import relion2d
from ml2d import ml2d

# hide
import re, subprocess, time
from _lab import plt, save, show, value
# show
Y, z, psi, t, true, sig = make_data(); P = Poses(Y.shape[-1]); n, L = len(Y), P.L
# hide
ver = subprocess.run(["relion_refine", "--version"], capture_output=True, text=True).stdout.split("\n")[0]; print(re.search(r"RELION version: ?(\S+)|(\d+\.\d+\S*)", ver).group(0))
rows = []
for s in (1,):
    t0 = time.time(); c, pm, A = relion2d(Y / sig, 5, seed=s); sec = time.time() - t0
    rows.append((ari(z, c), c, A, pm)); print(f"relion_refine --K 5，亂數種子 {s}：ARI {rows[-1][0]:.2f}，各類張數 {np.bincount(c, minlength=5)}，最大姿態機率平均 {pm.mean():.2f}，{sec:.0f} 秒")
A0, r0, ll, _ = ml2d(Y, 5, P, 22, 1); c0 = r0.argmax(1); print(f"自寫 ML2D（起點 1）        ：ARI {ari(z, c0):.2f}，各類張數 {np.bincount(c0, minlength=5)}")
b = max(rows, key=lambda q: q[0]); print(f"兩套程式的分類互相比較 ARI {ari(b[1], c0):.2f}")
value(r1=rows[0][0], own=ari(z, c0), cross=ari(b[1], c0), sec=sec)
fig, ax = plt.subplots(3, 5, figsize=(7.2, 4.6)); m = P.mask.reshape(L, L)
for k in range(5): show(ax[0, k], true[k] * m, f"真值 {k + 1}")
for q, (A, c, nm) in enumerate([(A0, c0, "ML2D"), (b[2], b[1], "RELION")]):
    lab, cc, B = register(A.astype(np.float32), true, P); value(**{f"cc_{nm}": cc.mean()}); print(f"{nm} 類別平均和最像的真投影，相關係數 " + " ".join(f"{v:.2f}" for v in cc) + "；對到的方向 " + " ".join(str(v + 1) for v in lab))
    for j, k in enumerate(np.lexsort((cc, lab))): show(ax[q + 1, j], B[k] * m, f"{nm}，方向 {lab[k] + 1}\n{np.sum(c == k)} 張")
save(fig, "relion2d")
