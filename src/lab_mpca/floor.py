"""雜訊底：把行方向先投影到 q0 維，列方向的特徵值就看得見了。"""
import logging; logging.disable()
import numpy as np
from aspire.noise import WhiteNoiseAdder
from aspire.source import Simulation
from aspire.volume import AsymmetricVolume
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _mpca import mpca, two_d_pca

L, n, k, snr = 48, 150, 6, 0.05
vol = AsymmetricVolume(L=L, C=1, K=32, seed=2, dtype=np.float64).generate()
src = Simulation(n=n, vols=vol, offsets=0, amplitudes=1, seed=5, dtype=np.float64)
clean = src.clean_images[:].asnumpy()
s2 = clean.var() / snr
noisy = Simulation(n=n, vols=vol, offsets=0, amplitudes=1, seed=5, dtype=np.float64,
                   noise_adder=WhiteNoiseAdder(var=s2)).images[:].asnumpy()
X, X0 = noisy - noisy.mean(0), clean - clean.mean(0)

rows = lambda X, P: np.einsum("nij,jk,nlk->il", X, P, X, optimize=True) / len(X)
A1, B1 = two_d_pca(X, k, k); A, B = mpca(X, k, k)
A0, B0 = mpca(X0, k, k)                                                # 乾淨影像的答案
same = lambda U, V: np.linalg.norm(U.T @ V) ** 2 / k

# hide
eI = np.linalg.eigvalsh(rows(X, np.eye(L)))[::-1] / s2; eB = np.linalg.eigvalsh(rows(X, B @ B.T))[::-1] / s2
fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.3))
i = np.arange(1, L + 1)
ax[0].plot(i, eI, "s-", ms=3, color=GREEN, label="(2D)²PCA：全部 48 行"); ax[0].plot(i, eB, "o-", ms=3, color=BLUE, label="MPCA：投影到 6 行")
ax[0].axhline(L, color=GREEN, ls=":", lw=1.2); ax[0].axhline(k, color=BLUE, ls=":", lw=1.2)
ax[0].set_ylim(0, eI[0] * 1.35); ax[0].set_xlabel("特徵值序號"); ax[0].set_ylabel(r"特徵值 / $\sigma^2$"); ax[0].legend(fontsize=9)
S = np.array([[np.sum((U[:, j] @ V) ** 2) for j in range(k)] for U, V in ((A1, A0), (A, A0))])
j = np.arange(k); ax[1].bar(j - .2, S[0], .4, color=GREEN, label="(2D)²PCA"); ax[1].bar(j + .2, S[1], .4, color=BLUE, label="MPCA")
ax[1].set_ylim(0, 1.25); ax[1].set_xticks(j, j + 1); ax[1].set_xlabel("第幾個列方向"); ax[1].set_ylabel("落在乾淨影像子空間的比例"); ax[1].legend(fontsize=9, ncol=2)
save(fig, "floor")
print(f"列子空間與乾淨影像的一致程度：(2D)²PCA {same(A1, A0):.3f}，MPCA {same(A, A0):.3f}")
print(f"行子空間　　　　　　　　　　：(2D)²PCA {same(B1, B0):.3f}，MPCA {same(B, B0):.3f}")
value(a1=same(A1, A0), a=same(A, A0), b1=same(B1, B0), b=same(B, B0), top1=eI[0], top=eB[0], s6=S[1, 5], s61=S[0, 5])
