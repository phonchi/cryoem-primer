"""梯度下降、共軛梯度與隨機梯度。"""
import numpy as np
from scipy.sparse.linalg import LinearOperator, cg
from _lab import plt, save, steps, value, BLUE, ORANGE, GREEN, GRAY

def gd(A, b, x, iters):
    h = np.linalg.eigvalsh(A); eta = 2 / (h[0] + h[-1]); P = [x]                      # 最佳的固定步長
    for _ in range(iters): x = x - eta * (A @ x - b); P.append(x)
    return np.array(P)
def conj_grad(A, b, x, iters):
    r = b - A @ x; p = r; P = [x]
    for _ in range(iters):
        Ap = A @ p; a = (r @ r) / (p @ Ap); x = x + a * p; new = r - a * Ap
        p = new + (new @ new) / (r @ r) * p; r = new; P.append(x)
    return np.array(P)
rng = np.random.default_rng(10); n, p = 5000, 50
X = rng.normal(size=(n, p)) * np.geomspace(1, .1, p); beta = rng.normal(size=p); y = X @ beta + rng.normal(size=n); A = X.T @ X / n; b = X.T @ y / n; opt = np.linalg.solve(A, b)
gap = lambda P: np.array([.5 * (q - opt) @ A @ (q - opt) for q in P]); G, C = gap(gd(A, b, np.zeros(p), 60)), gap(conj_grad(A, b, np.zeros(p), 40))
def sgd(eta, decay, epochs=40, B=50):
    x = np.zeros(p); P = [x]
    for e in range(epochs):
        for idx in rng.permutation(n).reshape(-1, B): x = x - eta / (1 + decay * e) * X[idx].T @ (X[idx] @ x - y[idx]) / B
        P.append(x)
    return np.array(P)
S1, S2 = gap(sgd(.3, 0)), gap(sgd(.3, .3)); cnt = [0]; op = LinearOperator((p, p), matvec=lambda v: (cnt.__setitem__(0, cnt[0] + 1), A @ v)[1], dtype=float); sol, _ = cg(op, b, rtol=1e-8)
w = np.linalg.eigvalsh(A); print(f"條件數 {w[-1] / w[0]:.0f}；目標函數差距降到 1e-4 所需的次數：梯度下降 {np.argmax(G < 1e-4) or '超過 60'}，共軛梯度 {np.argmax(C < 1e-4)}")
print(f"讀完一遍資料後的差距：梯度下降 {G[1]:.3f}，共軛梯度 {C[1]:.3f}，SGD {S1[1]:.4f}；40 遍後 SGD 固定步長 {S1[-1]:.1e}，遞減步長 {S2[-1]:.1e}"); print(f"scipy 的 cg：{cnt[0]} 次矩陣乘法，與直接求解的最大差 {np.abs(sol - opt).max():.1e}")
# hide
value(kappa=w[-1] / w[0], cgn=int(np.argmax(C < 1e-4)), g1=G[1], c1=C[1], s1=S1[1], s40=S1[-1], d40=S2[-1], g60=G[-1]); fig, ax = plt.subplots(figsize=(7.4, 3.4))
for P, l, c in ((G, "梯度下降", GRAY), (C, "共軛梯度", BLUE), (S1, "SGD，固定步長", ORANGE), (S2, "SGD，遞減步長", GREEN)): ax.semilogy(P[:41], color=c, label=l)
ax.set_ylim(1e-12, 20); ax.set_xlabel("讀完全部資料的次數"); ax.set_ylabel("目標函數與最小值的差"); ax.legend(fontsize=9); save(fig, "optim")
A2 = np.array([[1, 0], [0, 9.]]); x0 = np.array([4.5, 1.6]); P1, P2 = gd(A2, np.zeros(2), x0, 12), conj_grad(A2, np.zeros(2), x0, 2); gx, gy = np.meshgrid(np.linspace(-2, 5, 200), np.linspace(-1.9, 1.9, 200)); F = .5 * gx ** 2 + 4.5 * gy ** 2; fr = []
def pic(a, c, t, line):
    fig, ax = plt.subplots(figsize=(7.4, 3.6)); ax.contour(gx, gy, F, np.geomspace(.1, 25, 12), colors="#c5ccd8", linewidths=1); ax.plot(*P1[:a + 1].T, "o-", color=ORANGE, ms=5, lw=1.5, label="梯度下降"); ax.plot(*P2[:c + 1].T, "s-", color=BLUE, ms=5, label="共軛梯度"); ax.plot(0, 0, "k*", ms=11); ax.set_xticks([]); ax.set_yticks([]); ax.legend(loc="lower right"); fr.append((fig, t, line))
pic(0, 0, "兩種方法從同一點出發。橢圓是等高線，星號是最小值。條件數是 9。", [1, 2]); pic(1, 1, "第一步都沿著負梯度。共軛梯度用精確的步長，停在這條線上的最低點。", [4, 5, 6]); pic(2, 2, "第二步，共軛梯度修正了方向，直接到達最小值。二維問題最多兩步。梯度下降則越過谷底，來回擺動。", [7, 8, 4, 5]); pic(12, 2, "梯度下降走了 12 步，仍在谷底兩側來回，每步的誤差縮小為 0.8 倍。", [9])
steps("cg-steps", fr, """共軛梯度(A, b, x)
  r = b - A x；p = r
  重複：
      a = (r·r) / (p·A p)          沿 p 的精確步長
      x = x + a p
      r_new = r - a A p
      β = (r_new·r_new) / (r·r)
      p = r_new + β p              新方向與舊方向 A-正交
  直到 r 夠小""")
# show
