"""離焦一路改變，CTF 與影像怎麼跟著變。"""
import numpy as np
from _lab import plt, steps, show, value, BLUE, ORANGE, GRAY
from _spa import project, random_rotations, ctf, apply_ctf

L, px = 96, 2.0
clean = project(random_rotations(1, np.random.default_rng(2)), L)[0]
corr = lambda a: np.corrcoef(a.ravel(), clean.ravel())[0, 1]
# hide
text = {0.0: "正焦。低頻的 CTF 只剩振幅對比 0.1，大尺度的輪廓幾乎看不見；球差在高頻才帶來一點相位對比。",
        0.3: "離焦 0.3 µm。低頻開始爬升，但要到約 11 Å 才接近最大值，影像只留下邊緣。",
        0.8: "離焦 0.8 µm。粒子出現了，而且是暗的，因為第一個零點之前 CTF 是負的。",
        1.5: "離焦 1.5 µm。低頻對比更強，粒子更醒目。零點往低頻移，圖上的環變密。",
        2.5: "離焦 2.5 µm。輪廓外面多出一圈一圈的條紋，訊號被推到粒子外面。",
        4.0: "離焦 4 µm。低頻對比最好，高頻振盪已經快到像素幾乎跟不上。挑粒子容易，救回細節困難。"}
frames = []
for dz, tx in text.items():
    H = ctf(L, dz, px, B=0); im = apply_ctf(clean, H); k = np.arange(L // 2) / (L * px)
    fig, ax = plt.subplots(1, 4, figsize=(10.4, 2.7), gridspec_kw=dict(width_ratios=[1.5, 1, 1, 1]))
    q = np.linspace(0, .25, 1500); lam = .01969
    ax[0].plot(q, -np.sin(np.pi * lam * dz * 1e4 * q ** 2 - .5 * np.pi * 2.7e7 * lam ** 3 * q ** 4 + np.arcsin(.1)), color=BLUE, lw=1.5)
    ax[0].axhline(0, color=GRAY, lw=.8); ax[0].set_ylim(-1.05, 1.05); ax[0].set_xlabel("空間頻率（1/Å）"); ax[0].set_title(f"CTF，離焦 {dz} µm")
    show(ax[1], np.fft.fftshift(H), "二維 CTF", vmin=-1, vmax=1); show(ax[2], im, "通過 CTF 的影像", vmin=-.6 * clean.max(), vmax=.6 * clean.max()); show(ax[3], clean, "乾淨投影")
    frames.append((fig, tx, [2, 3] if dz < 1 else [3, 4]))
    print(f"離焦 {dz} µm：影像標準差 / 乾淨影像標準差 = {im.std() / clean.std():.2f}，與乾淨影像的相關 {corr(im):+.2f}")
    value(**{f"s{int(dz*10)}": im.std() / clean.std(), f"c{int(dz*10)}": corr(im)})
steps("defocus-steps", frames, """
# 套用 CTF(影像 x, 離焦 dz)
for each frequency k:
    chi = pi*lambda*dz*|k|^2 - (pi/2)*Cs*lambda^3*|k|^4
    X[k] = -sin(chi + arcsin(w)) * X[k]
return IFFT(X)
""")
