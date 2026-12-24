"""匹配濾波找粒子：估功率譜、白化、逐角度相關、取最大、訂門檻、去重複。"""
import numpy as np
from scipy.stats import norm
from _lab import plt, show, steps, value, BLUE, ORANGE, GREEN
from _tools import color, ice_psd, view, freq

rng = np.random.default_rng(10)
M = 192; S = ice_psd(M); pos = np.array([[40, 44], [44, 130], [100, 80], [96, 160], [150, 40], [152, 118]]); angs = rng.uniform(0, 2 * np.pi, 6)
mic = color(rng, S, 1)[0]
for (i, j), a in zip(pos, angs): mic[i - 24:i + 24, j - 24:j + 24] += 0.42 * view(48, a)[0]

def whitening(mic, box=48):
    """用重疊的加窗小塊估計功率譜（Welch），再內插到整張顯微照片的頻率網格。"""
    w = np.outer(np.hanning(box), np.hanning(box))
    P = np.mean([np.abs(np.fft.fft2((q - q.mean()) * w)) ** 2 for i in range(0, M - box + 1, box // 2) for j in range(0, M - box + 1, box // 2)
                 for q in [mic[i:i + box, j:j + box]]], 0) / (w ** 2).sum()
    kb = np.hypot(*freq(box)); km = np.hypot(*freq(M)); b = np.arange(box // 2 + 1) / box
    rad = np.array([P[np.abs(kb - c) <= .5 / box].mean() for c in b]); rad[0] = rad[1]
    return np.interp(km, b, rad)

P = whitening(mic); Y = np.fft.fft2(mic - mic.mean()) / np.sqrt(P); best = np.full((M, M), -np.inf); arg = np.zeros((M, M)); maps = []
for a in 2 * np.pi * np.arange(36) / 36:
    T = np.fft.fft2(np.fft.ifftshift(view(M, a)[0])) / np.sqrt(P)               # 模板用同一個濾波器白化
    t = np.real(np.fft.ifft2(Y * np.conj(T))) / np.sqrt((np.abs(T) ** 2).mean())  # 虛無假設下 N(0,1)
    arg = np.where(t > best, a, arg); best = np.maximum(best, t); maps.append(best.copy())
u = norm.isf(0.05 / (M * M)); C = best.copy(); found = []
while C.max() > u:
    i, j = np.unravel_index(C.argmax(), C.shape); found.append((i, j)); yy, xx = np.ogrid[:M, :M]; C[(yy - i) ** 2 + (xx - j) ** 2 < 18 ** 2] = -np.inf
# hide
found = np.array(found); near = np.array([np.hypot(*(pos - f).T).min() for f in found])
print(f"門檻 {u:.2f}；找到 {len(found)} 個，其中 {np.sum(near < 5)} 個離真粒子 5 像素以內（共 {len(pos)} 顆）；最高分 {best.max():.1f}")
value(u=u, nf=len(found), ok=int(np.sum(near < 5)), n=len(pos), top=best.max(), lowest=float(best[tuple(found[-1])]))
def fr(imgs, titles, pts=None, thr=None):
    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    for q, (a, im, t) in enumerate(zip(ax, imgs, titles)): show(a, im, t, **({} if im.min() < -1.5 and q == 0 else {}))
    if pts is not None: ax[1].scatter(pts[:, 1], pts[:, 0], s=260, facecolors="none", edgecolors=ORANGE, lw=1.8)
    return fig
wm = np.real(np.fft.ifft2(Y)); frames = [(fr([mic, np.fft.fftshift(np.log(np.abs(np.fft.fft2(mic)) ** 2 / M ** 2))], ["顯微照片（六顆粒子）", "功率譜（對數）"]), "低頻背景比粒子還強。直接用模板去比，分數的起伏會由背景決定。", [1]),
 (fr([mic, np.fft.fftshift(np.log(P))], ["顯微照片", "估計的 σ²(k)（對數）"]), "切成重疊小塊、加窗、平均週期圖，再沿環平均，得到平滑的雜訊功率譜。", [2]),
 (fr([wm, np.fft.fftshift(view(M, 0)[0])[M//2-24:M//2+24, M//2-24:M//2+24] if False else view(48, 0)[0]], ["白化後的顯微照片", "一個模板（放大）"]), "影像與模板都乘上 1/σ(k)。白化後雜訊變得均勻；粒子看起來變淡，因為它的能量集中在被壓低的低頻。", [3, 4]),
 (fr([wm, maps[0]], ["白化後的顯微照片", "一個角度的 T"]), "一次 FFT 得到所有位置的統計量。只用一個角度，方向不合的粒子分數偏低。", [5, 6, 7]),
 (fr([maps[0], maps[-1]], ["一個角度的 T", "36 個角度取最大"]), f"取最大之後粒子更清楚，背景的分數也整體升高，所以門檻要跟著提高。最高分是 {best.max():.1f}。", [8]),
 (fr([mic, maps[-1]], ["顯微照片", f"T > {u:.2f}，去除重複"], found), f"檢定次數取成像素總數，門檻是 {u:.2f}。由高到低取峰值，並清掉附近的格點。找到 {len(found)} 個，{np.sum(near < 5)} 個是真粒子。", [9, 10, 11])]
steps("pick-steps", frames, """
匹配濾波(顯微照片 y, 投影模板 s_1..s_K)
  P(k) = 重疊加窗小塊的週期圖平均，再沿環平均
  Y(k) = FFT(y) / sqrt(P)
  對每個模板 s_v 與平面內角度 a:
      S(k) = FFT(旋轉 a 的 s_v) / sqrt(P)
      T = IFFT(Y · conj(S)) / 白化後模板的範數
      T 在每個位置都服從 N(0,1)（沒有粒子時）
      Tmax = max(Tmax, T)，並記下 (v, a)
  門檻 u：依搜尋的位置與角度數決定
  當 max(Tmax) > u：
      輸出峰值位置，清掉半徑 r 內的格點
""")
# show
