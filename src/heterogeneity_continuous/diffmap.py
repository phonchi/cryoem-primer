"""擴散映射：手寫一次，再和 sklearn 的 SpectralEmbedding 對照。"""
import numpy as np
from sklearn.manifold import SpectralEmbedding
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _toy import blobs

def diffusion_map(D2, eps, alpha=1., k=3):
    """D2 是兩兩距離的平方；alpha=1 時除掉取樣密度的影響。"""
    K = np.exp(-D2 / (4 * eps))
    q = K.sum(1); K = K / np.outer(q, q) ** alpha                 # 密度校正
    d = K.sum(1); S = K / np.sqrt(np.outer(d, d))                 # 與轉移矩陣 P = D⁻¹K 相似的對稱矩陣
    lam, U = np.linalg.eigh(S); lam, U = lam[::-1][:k + 1], U[:, ::-1][:, :k + 1]
    return lam[1:], (U / np.sqrt(d)[:, None])[:, 1:]              # P 的右特徵向量，去掉常數那一個

# hide
rng = np.random.default_rng(1); p, n, w = 32, 900, np.radians(75)
u = np.where(rng.random(n) < .75, rng.normal(-.55, .16, n), rng.normal(.5, .22, n)); t = w * np.clip(u, -1, 1)            # 不均勻的取樣
X = np.stack([blobs(p, [(0, 0, 3.5, 1.), (-7, -4, 2.5, .8), (9 * np.cos(a), 9 * np.sin(a), 2.4, 1.2)]) for a in t]); sg = np.sqrt(X.var() / .5)
def dist(Y): s = (Y ** 2).sum(1); D = s[:, None] + s[None] - 2 * Y @ Y.T; np.fill_diagonal(D, 0); return np.maximum(D, 0)
Y = X + rng.normal(scale=sg, size=X.shape); C = Y - Y.mean(0); U, S, Vt = np.linalg.svd(C, full_matrices=False); Z = U[:, :8] * S[:8]
from scipy.stats import spearmanr
D0, D1, DP = dist(X), dist(Y), dist(Z); off = ~np.eye(n, dtype=bool); print(f"無雜訊距離平方的中位數 {np.median(D0[off]):.1f}；加雜訊後 {np.median(D1[off]):.1f}，理論多出 2dσ² = {2*p*p*sg**2:.1f}")
near = lambda D: np.mean(np.abs(t[np.argsort(np.where(off, D, np.inf), 1)[:, :10]] - t[:, None])) * 180 / np.pi
print(f"10 個最近鄰的平均轉角差：無雜訊 {near(D0):.1f}°，原始影像 {near(D1):.1f}°，前 8 個主成分 {near(DP):.1f}°"); value(m0=np.median(D0[off]), m1=np.median(D1[off]), add=2 * p * p * sg ** 2, n0=near(D0), n1=near(D1), n8=near(DP))
fig, ax = plt.subplots(1, 4, figsize=(13, 3.1)); deg = np.degrees(t); ax[0].hist(deg, 40, color=GRAY); ax[0].set_title("真實轉角的取樣（度）"); ax[1].scatter(Z[:, 0], Z[:, 1], c=deg, s=5); ax[1].set_title("PCA 的前兩個座標")
eps = np.median(np.sort(DP, 1)[:, 40]) / 2
for al, c in ((0., ORANGE), (1., BLUE)):
    lam, psi = diffusion_map(DP, eps, al); f = psi[:, 0] * np.sign(np.corrcoef(psi[:, 0], t)[0, 1]); r = abs(spearmanr(f, t)[0]); lin = abs(np.corrcoef(f, np.cos(np.pi * (t - t.min()) / np.ptp(t)))[0, 1])
    ax[2].scatter(deg, f / np.std(f), s=4, color=c, label=f"α = {al:.0f}"); print(f"α={al:.0f}：第一座標與轉角的 Spearman {r:.3f}，特徵值 {np.round(lam, 3)}"); value(**{f"r{al:.0f}": r})
ax[2].legend(markerscale=3); ax[2].set_title("擴散映射第一座標對轉角"); ax[3].scatter(psi[:, 0], psi[:, 1], c=deg, s=5); ax[3].set_title("第一、二座標（α = 1）")
K = np.exp(-DP / (4 * eps)); se = SpectralEmbedding(3, affinity="precomputed", eigen_solver="arpack", random_state=0).fit_transform(K); l0, p0 = diffusion_map(DP, eps, 0.); cor = [abs(np.corrcoef(se[:, j], p0[:, j])[0, 1]) for j in range(3)]
print("與 sklearn SpectralEmbedding（α=0）前三個座標的相關：", np.round(cor, 5)); value(sk=min(cor), pc1=abs(spearmanr(Z[:, 0], t)[0])); print(f"PCA 第一座標的 Spearman {abs(spearmanr(Z[:, 0], t)[0]):.3f}"); save(fig, "diffmap")
