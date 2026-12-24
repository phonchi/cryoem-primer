"""ASPIRE 的 RIRClass2D：用旋轉不變特徵找最近鄰，再只和鄰居對齊、平均。"""
import logging
import numpy as np
from aspire.basis import FFBBasis2D
from aspire.classification import BFSRAverager2D, RIRClass2D
from aspire.image import Image
from aspire.source import ArrayImageSource

logging.disable(logging.CRITICAL)
def neighbours(Y, k=20):
    """steerable PCA → 雙頻譜 → 再做一次 PCA → 最近鄰。"""
    np.random.seed(0)                       # 雙頻譜係數的抽樣用全域亂數
    src = ArrayImageSource(Image(Y.astype(np.float32)), pixel_size=1.0)
    rir = RIRClass2D(src, fspca_components=200, bispectrum_components=100, n_nbor=k, large_pca_implementation="legacy",
                     nn_implementation="sklearn", bispectrum_implementation="legacy", seed=0)
    classes, reflections, _ = rir.classify()
    return src, classes, reflections

# hide
import aspire, time
from _cl import PART
from _lab import plt, save, show, value, BLUE, ORANGE, GRAY
from _spa import project, random_rotations, rot_z, add_noise
rng = np.random.default_rng(3); n, L, k = 1500, 40, 20
R = random_rotations(n, rng); X = project(R, L, **PART)
view = lambda R: R[:, 2, :]                                                                # 觀看方向：Rᵀe_z
def angle(i, j, refl):
    c = np.sum(view(R)[i] * view(R)[j], -1); return np.degrees(np.arccos(np.clip(np.where(refl, -c, c), -1, 1)))
print(f"ASPIRE {aspire.__version__}；{n} 張影像，觀看方向均勻分布，每張找 {k - 1} 個鄰居"); res = {}
for snr in (1.0, .4, .1):
    Y, _ = add_noise(X, snr, np.random.default_rng(1)); t0 = time.time(); src, C, F = neighbours(Y, k); sec = time.time() - t0
    a = angle(C[:, :1], C[:, 1:], F[:, 1:]); G = Y.reshape(n, -1); D = (G ** 2).sum(1) - 2 * G @ G.T + (G ** 2).sum(1)[:, None]; e = np.argsort(D, 1)[:, 1:k]; b = angle(np.arange(n)[:, None], e, False)
    res[snr] = a.ravel(); print(f"SNR {snr:<5}：鄰居的方向差中位數 {np.median(a):4.1f}°（直接比像素 {np.median(b):4.1f}°），15° 以內的比例 {np.mean(a < 15):.2f}，{sec:.0f} 秒"); s = str(snr).replace(".", "")
    value(**{f"m{s}": np.median(a), f"p{s}": np.median(b), f"w{s}": np.mean(a < 15)})
    if snr == .4: keep = (Y, src, C, F)
Y, src, C, F = keep; av = BFSRAverager2D(FFBBasis2D(L, dtype=np.float32), src, radius=1, n_angles=120); pick = [0, 1, 2, 3, 4]
M = av.average(C[pick], F[pick]).asnumpy(); cc = [np.corrcoef(X[C[i, 0]].ravel(), m.ravel())[0, 1] for i, m in zip(pick, M)]; c0 = [np.corrcoef(X[C[i, 0]].ravel(), Y[C[i, 0]].ravel())[0, 1] for i in pick]
print(f"SNR 0.4：20 張平均後和真投影的相關 {np.mean(cc):.2f}，單張影像 {np.mean(c0):.2f}"); value(cc=np.mean(cc), c0=np.mean(c0))
fig = plt.figure(figsize=(9.2, 3.6)); gs = fig.add_gridspec(3, 8)
for q, i in enumerate(pick):
    for r, (im, nm) in enumerate(((X[C[i, 0]], "真投影"), (Y[C[i, 0]], "單張影像"), (M[q], "鄰居平均"))):
        ax = fig.add_subplot(gs[r, q]); show(ax, im, nm if q == 2 else "")
ax = fig.add_subplot(gs[:, 5:]); b = np.arange(0, 181, 5)
for (s, a), c in zip(res.items(), (BLUE, ORANGE, GRAY)): ax.plot(b[:-1] + 2.5, np.histogram(a, b)[0] / a.size, color=c, label=f"SNR {s}")
ax.set_xlabel("和鄰居的觀看方向差（度）"); ax.set_ylabel("比例"); ax.legend(fontsize=9); save(fig, "rir")
