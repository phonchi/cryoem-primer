"""分半檢查：哪些方向在另一半資料也找得到？"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GRAY
from _spa import project, random_rotations

rng = np.random.default_rng(11)
L, n = 32, 4000
X = project(random_rotations(n, rng), L); clean = X - X.mean(0)
Y = X + rng.normal(scale=np.sqrt(X.var() / 0.3), size=X.shape)
def pcs(A, k=25):
    A = A.reshape(len(A), -1); return np.linalg.svd(A - A.mean(0), full_matrices=False)[2][:k]
V1, V2, V0 = pcs(Y[::2]), pcs(Y[1::2]), pcs(clean, 60)
k = np.arange(1, 26)
half = np.array([np.linalg.norm(V1[:r] @ V2[:r].T) ** 2 / r for r in k])     # 兩個子空間的平均 cos²
new = np.array([np.sum((V1[r - 1] @ V2.T) ** 2) for r in k])                 # 第 r 個方向有多少落在另一半的 25 維內
true = np.array([np.sum((V1[r - 1] @ V0.T) ** 2) for r in k])
fig, ax = plt.subplots(figsize=(6.8, 3.4))
ax.plot(k, new, "o-", color=BLUE, label="落在另一半資料的子空間"); ax.plot(k, true, "s--", color=ORANGE, label="落在乾淨影像的子空間")
ax.axhline(25 / L ** 2, color=GRAY, ls=":", label="隨機方向的期望值"); ax.set_ylim(0, 1.02)
ax.set_xlabel("第幾個主成分"); ax.set_ylabel("平方投影長度"); ax.legend(fontsize=9)
save(fig, "split")
print("主成分  分半  對乾淨影像"); [print(f"{r:4d}   {new[r-1]:.2f}   {true[r-1]:.2f}") for r in (1, 2, 5, 10, 15, 20, 25)]
value(h1=new[0], h10=new[9], h25=new[24], t25=true[24], rand=25 / L ** 2)
