"""去雜訊影像拿來分類，原始影像拿來平均：兩件事分開比較。"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY, RED
from _den import views, rings

def lowpass(y, S, s2):
    """逐張 Wiener 濾波：低中頻留下，高頻壓掉。"""
    return np.fft.ifft2(np.fft.fft2(y) * S / (S + s2)).real

def class_average(images, labels, K):
    return np.stack([images[labels == k].mean(0) for k in range(K)])

# hide
rng = np.random.default_rng(9); L, K, n = 48, 6, 1200; X = views(K, rng); z = rng.integers(K, size=n)
P = np.mean(abs(np.fft.fft2(views(500, rng))) ** 2, 0) / L ** 2; sh = rings(L).ravel(); S = (np.bincount(sh, P.ravel()) / np.bincount(sh))[sh].reshape(L, L)
snrs = [.02, .03, .045, .07, .1]; acc = np.zeros((2, 5, 4)); err = np.zeros((4, 5, 4))
for i, snr in enumerate(snrs):
    s2 = 1 / snr
    for rep in range(4):
        y = X[z] + s2 ** .5 * rng.normal(size=(n, L, L)); d = lowpass(y, S, s2); lab = []
        for a, f in enumerate((y, d)):
            l = KMeans(K, n_init=5, random_state=rep).fit_predict(f.reshape(n, -1)); C = np.zeros((K, K)); np.add.at(C, (l, z), 1)
            r, c = linear_sum_assignment(-C); acc[a, i, rep] = C[r, c].sum() / n; lab.append(c[l])
        for q, (img, l) in enumerate(((y, lab[0]), (y, lab[1]), (d, lab[1]), (y, z))):
            err[q, i, rep] = np.mean((class_average(img, l, K) - X) ** 2)
acc, err = acc.mean(-1), err.mean(-1)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for a, c, l in ((0, GRAY, "用原始影像分類"), (1, BLUE, "用去雜訊影像分類")): ax[0].plot(snrs, acc[a], "o-", color=c, label=l)
for q, c, l in ((0, GRAY, "原始分類，原始平均"), (1, BLUE, "去雜訊分類，原始平均"), (2, ORANGE, "去雜訊分類，去雜訊平均"), (3, GREEN, "已知類別，原始平均")): ax[1].semilogy(snrs, err[q], "o-" if q != 3 else ":", color=c, label=l)
for a in ax: a.set_xscale("log"); a.set_xticks(snrs, snrs); a.minorticks_off(); a.set_xlabel("SNR")
ax[0].set_title("分類正確率"); ax[1].set_title("類別平均的每像素誤差"); ax[0].legend(fontsize=9); ax[1].legend(fontsize=8.5); save(fig, "classify")
print("SNR   原始正確率  去雜訊正確率 | 誤差：原始/原始  去雜訊/原始  去雜訊/去雜訊  已知類別")
for i, s in enumerate(snrs): print(f"{s:5.3f} {acc[0,i]:9.2f} {acc[1,i]:11.2f}   |{err[0,i]:12.3f} {err[1,i]:11.3f} {err[2,i]:13.3f} {err[3,i]:10.3f}")
value(**{f"a{a}_{i}": acc[a, i] for a in (0, 1) for i in range(5)}, **{f"e{q}_{i}": err[q, i] for q in range(4) for i in range(5)})
