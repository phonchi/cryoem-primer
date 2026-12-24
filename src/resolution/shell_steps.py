"""逐殼計算 FSC 的動畫。"""
import numpy as np
from _lab import plt, steps, value, BLUE, ORANGE, GRAY
from _fsc import molecule, envelope, noise_with, shells, fsc

rng = np.random.default_rng(4); L = 48; s = shells(L)
V, _ = molecule(L, 300); S = np.fft.ifftn(np.fft.fftn(V) * envelope(L, 45)).real
P = np.full((L,) * 3, 900.0); A, B = S + noise_with(P * 1.2, rng), S + noise_with(P * 1.2, rng)
FA, FB = np.fft.fftn(A), np.fft.fftn(B); c = fsc(A, B); s2 = np.fft.fftshift(s[0]); frames = []
view = lambda F: np.fft.fftshift(np.log(abs(F[0]) + 1))
info = ["第 {} 殼：係數又少又強，兩張半圖的點幾乎落在對角線上，相關是 {:.2f}。", "第 {} 殼：仍以訊號為主，相關是 {:.2f}。", "第 {} 殼：雜訊讓點散開，相關降到 {:.2f}。",
        "第 {} 殼：訊號與雜訊差不多，相關是 {:.2f}。", "第 {} 殼：雜訊占多數，相關是 {:.2f}。", "第 {} 殼：點雲接近圓形，相關是 {:.2f}，和 0 分不開。"]
order = [2, 5, 8, 10, 12, 20]
for j, r in enumerate(order):
    fig, ax = plt.subplots(1, 3, figsize=(9, 3), gridspec_kw={"width_ratios": [1, 1, 1.35]})
    ax[0].imshow(view(FA), cmap="gray"); ov = np.ma.masked_where(s2 != r, np.ones_like(s2)); ax[0].imshow(ov, cmap="autumn", alpha=.75)
    ax[0].set_xticks([]); ax[0].set_yticks([]); ax[0].set_title("半圖 1 的頻譜切面")
    a, b = FA[s == r].real, FB[s == r].real; q = rng.permutation(len(a))[:500]; m = 1.05 * max(abs(a[q]).max(), abs(b[q]).max())
    ax[1].plot(a[q], b[q], ".", ms=4, color=BLUE, alpha=.6); ax[1].plot([-m, m], [-m, m], color=GRAY, lw=1); ax[1].set_xlim(-m, m); ax[1].set_ylim(-m, m); ax[1].set_xticks([]); ax[1].set_yticks([])
    ax[1].set_xlabel("半圖 1 的係數（實部）"); ax[1].set_ylabel("半圖 2 的係數"); ax[1].set_title(f"殼內 {np.sum(s == r)} 個係數")
    ax[2].plot(range(1, r + 1), c[1:r + 1], "o-", ms=4, color=BLUE); ax[2].plot(r, c[r], "o", ms=9, color=ORANGE); ax[2].axhline(.143, color=GRAY, ls=":"); ax[2].set_xlim(0, L // 2); ax[2].set_ylim(-.1, 1.05); ax[2].set_xlabel("殼層"); ax[2].set_title("FSC")
    frames.append((fig, info[j].format(r, c[r]), [2, 3] if j == 0 else [3, 4, 5]))
steps("shell-steps", frames, """
    # FSC(A, B)
    FA, FB ← 兩張半圖的三維 Fourier 轉換
    for 殼層 s = 1, 2, …, L/2 − 1
      取出半徑四捨五入等於 s 的所有係數
      FSC[s] ← Re Σ FA·conj(FB) / sqrt(Σ|FA|² · Σ|FB|²)
    return FSC
    """)
print("殼層與 FSC：", {r: round(float(c[r]), 3) for r in order})
