"""ASPIRE 的三維共變異數估計，與自己解的正規方程式對照。"""
import logging
import aspire
import numpy as np
from aspire.basis import Coef, FBBasis3D
from aspire.covariance import CovarianceEstimator
from aspire.noise import WhiteNoiseAdder
from aspire.operators import RadialCTFFilter
from aspire.reconstruction import MeanEstimator
from aspire.source import Simulation
from aspire.volume import Volume
from sklearn.mixture import GaussianMixture
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY
from _spa import volume
logging.disable(logging.CRITICAL)

L, n, K = 8, 1024, 3
C = np.array([[0, 0, 0], [1.6, .4, .3], [-.8, 1.2, -1.3], [-1, -1.6, 1.]]); W = np.array([1.1, .9, .9, .9]); amp = np.array([[1, 1.2, 0, 1], [1, 0, 1.2, 1], [1, 1.2, 1.2, .2]])
vols = np.stack([volume(L, C, W, a) for a in amp]).astype(np.float32)
filt = [RadialCTFFilter(voltage=200, defocus=d, Cs=2.0, alpha=0.1) for d in np.linspace(1.5e4, 2.5e4, 7)]
clean = Simulation(L=L, n=n, vols=Volume(vols, pixel_size=5.0), unique_filters=filt, offsets=0, amplitudes=1, seed=3, dtype=np.float32)
s2 = float(np.var(clean.images[:].asnumpy())) / 3.
sim = Simulation(L=L, n=n, vols=Volume(vols, pixel_size=5.0), unique_filters=filt, offsets=0, amplitudes=1, seed=3, dtype=np.float32, noise_adder=WhiteNoiseAdder(var=s2, seed=4))
basis = FBBasis3D((L,) * 3, dtype=np.float32)
me = MeanEstimator(sim, basis=basis, checkpoint_iterations=None); mean = me.estimate()
cov = CovarianceEstimator(sim, basis=basis, mean_kernel=me.kernel, checkpoint_iterations=None).estimate(mean, s2, tol=1e-3).reshape(L ** 3, L ** 3)

# 自己解：把每張影像的 A_i 寫成矩陣，在同一組基底上做共軛梯度
B = basis.evaluate(Coef(basis, np.eye(basis.count, dtype=np.float32))).asnumpy().reshape(basis.count, -1).astype(float)
Q = np.linalg.qr(B.T)[0]; m = Q.shape[1]                                      # 正交化的基底，(512, m)
A = np.stack([sim.vol_forward(Volume(q.reshape(L, L, L).astype(np.float32), pixel_size=5.0), 0, n).asnumpy().reshape(n, -1) for q in Q.T], -1).astype(float)     # (n, 64, m)
Y = sim.images[:].asnumpy().reshape(n, -1).astype(float)
mu = np.linalg.solve(np.einsum("nqi,nqj->ij", A, A, optimize=True), np.einsum("nqi,nq->i", A, Y))
D = Y - A @ mu; g = np.einsum("nqi,nq->ni", A, D); M = np.einsum("nqi,nqj->nij", A, A, optimize=True)
rhs = (g.T @ g - s2 * M.sum(0)) / n                                           # Σ A_iᵀ(r rᵀ − σ²I)A_i / n
op = lambda S: (M @ S @ M).mean(0)                                            # Σ_V ↦ Σ A_iᵀA_i Σ_V A_iᵀA_i / n
S = np.zeros((m, m)); r = rhs - op(S); p = r; rz = np.sum(r * r); t0 = rz
for it in range(60):
    q = op(p); a = rz / np.sum(p * q); S += a * p; r -= a * q; rz, old = np.sum(r * r), rz
    if rz < 1e-6 * t0: break
    p = r + rz / old * p

# hide
z = sim.states - 1; w = np.bincount(z, minlength=K) / n; tm = np.tensordot(w, vols.reshape(K, -1), 1); D0 = (vols.reshape(K, -1) - tm) * np.sqrt(w)[:, None]; Ut = np.linalg.svd(D0, full_matrices=False)[2][:K - 1].T; et = np.linalg.svd(D0, compute_uv=False) ** 2
e1, U1 = np.linalg.eigh((cov + cov.T) / 2); e2, U2 = np.linalg.eigh(S); e1, U1, e2, U2 = e1[::-1], U1[:, ::-1], e2[::-1], Q @ U2[:, ::-1]
al = lambda U: np.linalg.norm(U[:, :K - 1].T @ Ut) ** 2 / (K - 1); both = np.linalg.norm(U1[:, :K - 1].T @ U2[:, :K - 1]) ** 2 / (K - 1)
PW = A @ (Q.T @ U1[:, :K - 1]); G = np.einsum("nqa,nqb->nab", PW, PW) + s2 * np.diag(1 / e1[:K - 1]); co = np.linalg.solve(G, np.einsum("nqa,nq->na", PW, D)[..., None])[..., 0]
lab = GaussianMixture(K, random_state=0, n_init=5).fit_predict(co); from itertools import permutations; acc = max(np.mean(np.array(pm)[lab] == z) for pm in permutations(range(K)))
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2)); ax[0].plot(range(1, 13), e1[:12], "o-", color=BLUE, label=f"ASPIRE"); ax[0].plot(range(1, 13), e2[:12], "x--", color=ORANGE, label="自己解"); ax[0].plot([1, 2, 3], list(et[:2]) + [0], "s", mfc="none", color=GREEN, label="真值"); ax[0].legend(); ax[0].set_title("共變異數的特徵值"); ax[0].set_xlabel("序號")
for k, c in enumerate((BLUE, ORANGE, GREEN)): ax[1].scatter(*co[z == k].T, s=5, color=c, label=f"狀態 {k+1}")
ax[1].legend(fontsize=9, markerscale=2); ax[1].set_title("每張影像的座標（顏色是真狀態）")
c = np.corrcoef(cov.ravel(), (Q @ S @ Q.T).ravel())[0, 1]; ax[2].plot(cov.ravel()[::97], (Q @ S @ Q.T).ravel()[::97], ".", ms=3, color=GRAY); ax[2].set_title("兩個 Σ 估計逐元素比較"); ax[2].set_xlabel("ASPIRE"); ax[2].set_ylabel("自己解")
save(fig, "aspire_cov")
print(f"ASPIRE {aspire.__version__}：L={L}，n={n}，基底 {m} 個係數，Σ 有 {m*(m+1)//2} 個自由元素"); print("特徵值　真值", np.round(et[:3], 3), "　ASPIRE", np.round(e1[:4], 3), "　自己解", np.round(e2[:4], 3))
print(f"前 2 維子空間與真值一致：ASPIRE {al(U1):.3f}，自己解 {al(U2):.3f}；兩者彼此 {both:.3f}；元素相關 {c:.4f}；共軛梯度 {it + 1} 輪"); print(f"用前 2 個座標分三群，正確率 {acc:.3f}")
value(ver=aspire.__version__, m=m, nf=m * (m + 1) // 2, a1=al(U1), a2=al(U2), both=both, corr=c, acc=acc, e1=e1[0], e2=e1[1], e3=e1[2], t1=et[0], t2=et[1])
