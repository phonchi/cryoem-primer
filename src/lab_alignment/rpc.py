"""旋轉互相關：極座標 FFT 與逐角度計算的核對"""
import time
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, RED
from _align import data, polar, corr, TH, AREA, A

Y, clean, z, sig = data([40], 0.3, seed=2)
P = polar(Y); R = polar(clean[:1])

def brute(P, R):
    """每個角度把參考圖轉過去再相乘加總：每對 A² 次乘法。"""
    return np.stack([np.einsum("nrt,krt,r->nk", P, np.roll(R, s, axis=2), AREA) for s in range(A)], 2)

direct = brute(P, R); fast = corr(np.fft.rfft(P, axis=2), np.fft.rfft(R, axis=2))
print(f"兩種計算方式的最大相對差距 {np.abs(direct - fast).max() / np.abs(direct).max():.1e}")
big = np.repeat(P, 25, 0); refs = np.repeat(R, 20, 0)
t = time.perf_counter(); brute(big, refs); t1 = time.perf_counter() - t
t = time.perf_counter(); corr(np.fft.rfft(big, axis=2), np.fft.rfft(refs, axis=2)); t2 = time.perf_counter() - t
print(f"{len(big)} 張 × {len(refs)} 張參考圖：逐角度 {t1:.2f} 秒，FFT {t2:.2f} 秒")
value(gap=float(np.abs(direct - fast).max() / np.abs(direct).max()), t1=t1, t2=t2, ratio=t1 / t2)
# hide
i = 7; fig, ax = plt.subplots(1, 4, figsize=(11.5, 2.7), gridspec_kw=dict(width_ratios=[1, 1, 1.4, 1.9])); show(ax[0], clean[0], "參考圖"); show(ax[1], Y[i], "粒子影像")
ax[2].imshow(P[i], aspect="auto", extent=[0, 360, 14, 1]); ax[2].set_title("極座標重取樣"); ax[2].set_xlabel("角度"); ax[2].set_ylabel("半徑")
tr = corr(np.fft.rfft(polar(clean[i:i + 1]), axis=2), np.fft.rfft(R, axis=2))[0, 0]; d = np.rad2deg(TH)
ax[3].plot(d, fast[i, 0], color=ORANGE, label="含雜訊"); ax[3].plot(d, tr, color=BLUE, label="無雜訊"); ax[3].axvline(d[tr.argmax()], color=RED, ls="--", lw=1); ax[3].set_xlabel("旋轉角度"); ax[3].set_title("旋轉相關"); ax[3].legend(fontsize=8)
save(fig, "rpc")
