"""姿態已知時的重建：把投影的 Fourier 係數逐張填進三維。"""
import numpy as np
from _lab import plt, steps, show, value, BLUE, ORANGE, GRAY
from _spa import project, random_rotations, volume, add_noise

L = 32; h = L // 2
F2 = lambda a: np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(a, axes=(-2, -1))), axes=(-2, -1))
g = np.arange(L) - h
KX, KY = np.meshgrid(g, g); low = np.hypot(KX, KY).ravel() <= 11                         # 只重建到第 11 圈
K2 = np.stack([KX.ravel(), KY.ravel(), 0 * KX.ravel()])[:, low]                           # 切片上的頻率 (kx, ky, 0)

def insert(num, den, y, R):
    """把每張影像放到平面 Rᵀ(kx, ky, 0)，最近的格點累加。"""
    for Yk, Ri in zip(F2(y), R):
        q = np.rint(Ri.T @ K2).astype(int) + h
        i = np.ravel_multi_index(q[::-1], (L, L, L))                        # 陣列順序 [z, y, x]
        v = Yk.ravel()[low]
        num += np.bincount(i, v.real, L ** 3) + 1j * np.bincount(i, v.imag, L ** 3)
        den += np.bincount(i, minlength=L ** 3)

def finish(num, den, lam):
    """每個格點取加權平均，再轉回實空間。"""
    Vh = (num / (den + lam)).reshape(L, L, L)
    return np.real(np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(Vh))))

# hide
rng = np.random.default_rng(4); n = 1000
R = random_rotations(n, rng); clean = project(R, L); y, sig = add_noise(clean, .2, rng); V = volume(L)
wrong = random_rotations(n, rng)
G = np.stack(np.meshgrid(g, g, g, indexing="ij")); inside = (G ** 2).sum(0) <= (h - 1) ** 2
sh = np.rint(np.sqrt((G ** 2).sum(0))).astype(int)
ns = lambda a: (a - (np.bincount(sh.ravel(), a.ravel()) / np.bincount(sh.ravel()))[sh])[inside]    # 扣掉球對稱的部分
cc = lambda a: np.corrcoef(ns(a), ns(V))[0, 1]
frames, num, den, done, hist = [], np.zeros(L ** 3, complex), np.zeros(L ** 3), 0, []
def draw(U, den, title, last):
    fig, ax = plt.subplots(1, 4, figsize=(9.6, 2.7))
    show(ax[0], last, "剛加入的影像"); show(ax[1], np.log1p(den.reshape(L, L, L)[:, h, :]), "填到的頻率（$k_y=0$ 剖面）", cmap="viridis")
    show(ax[2], U[h], title); show(ax[3], V[h], "真實剖面（$z=0$）")
    return fig
for m, text in [(1, "一張影像只填滿一個通過原點的平面。剖面上看到的是這個平面和 k_y=0 平面的交線，反轉換後結構還看不出來。"),
                (5, "五張影像，五個平面。它們兩兩都相交於一條通過原點的直線，這就是第 11 章的共同線。"),
                (30, "30 張。低頻附近已經填得很密，高頻還有空隙，因為平面之間的距離隨頻率變大。"),
                (200, "200 張。每個格點平均了許多次，雜訊開始降下來。"),
                (1000, "1,000 張。姿態已知時，重建只是分格平均，結構已經清楚。")]:
    insert(num, den, y[done:m], R[done:m]); done = m
    U = finish(num, den, lam=2.0); hist.append(cc(U))
    frames.append((draw(U, den, f"{m} 張，相關 {hist[-1]:.2f}", y[m - 1]), text, [4, 5, 6] if m < 1000 else [7]))
num2, den2 = np.zeros(L ** 3, complex), np.zeros(L ** 3); insert(num2, den2, y, wrong); U = finish(num2, den2, 2.0)
frames.append((draw(U, den2, f"姿態全錯，相關 {cc(U):.2f}", y[-1]), "同樣 1,000 張影像，姿態改用亂數。填到的頻率一樣多，平均後只剩一團球狀的低頻。資料沒有變，差別全在姿態。", [3]))
value(c1=hist[0], c30=hist[2], c1000=hist[-1], cw=cc(U))
print("張數    與真實結構的相關")
for n, c in zip((1, 5, 30, 200, 1000), hist): print(f"{n:5,d} {c:12.2f}")
print(f"1,000 張，姿態全錯：{cc(U):.2f}")
steps("slice-steps", frames, """
# 姿態已知的重建(y, R)
num, den = 0, 0
for each image i:
    Y = FFT(y_i)
    for each frequency k in Y:
        q = R_i^T (kx, ky, 0)
        num[q] += Y[k]; den[q] += 1
return IFFT(num / (den + lam))
""")
