"""位移未知的平均：EM 與硬指派。"""
import numpy as np
from _lab import plt, save, steps, value, BLUE, ORANGE, GREEN, GRAY
from _mra import align_error, e_step, harden, m_step, signal, simulate

def run(Y, x, sigma, iters, hard=False):
    """x、sigma 是初始值。hard=True 時每張只留最好的位移。"""
    hist = []
    for _ in range(iters):
        w, ll = e_step(Y, x, sigma)
        x_new, sigma = m_step(Y, harden(w) if hard else w)
        hist.append((x, w, ll)); x = x_new
    return x, sigma, hist

truth = signal(); d = len(truth); n = 4000
smooth = np.fft.irfft(np.fft.rfft(truth) * (np.arange(d // 2 + 1) <= 3), d)     # 初始值：只留最低的三個頻率
# hide
snrs = np.array([.05, .1, .2, .4, .8, 1.6]); E = {"soft": [], "hard": [], "oracle": []}
for j, snr in enumerate(snrs):
    rng = np.random.default_rng(20 + j); s = 1 / np.sqrt(snr); Y, t = simulate(truth, n, s, rng)
    for k, h in (("soft", False), ("hard", True)):
        x, sg, hist = run(Y, smooth, s, 150 if snr < .3 else 60, h); E[k].append(align_error(x, truth)[0])
        if snr in (.1, .2): value(**{f"{k}{int(snr*100)}": E[k][-1], f"{k}s{int(snr*100)}": sg / s, f"{k}n{int(snr*100)}": np.linalg.norm(x) / np.linalg.norm(truth)})
        if k == "soft": mono = np.all(np.diff([q[2] for q in hist]) > -1e-6); print(f"SNR {snr:.2f}：EM 誤差 {E[k][-1]:.3f}，概似單調上升 {bool(mono)}", end="；")
        else: print(f"硬指派 {E[k][-1]:.3f}")
        if snr == .1: globals()["x_" + k] = align_error(x, truth)[1]
    E["oracle"].append(np.linalg.norm(Y[np.arange(n)[:, None], (np.arange(d) + t[:, None]) % d].mean(0) - truth) / np.linalg.norm(truth))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
ax[0].loglog(snrs, E["hard"], "o-", color=ORANGE, label="硬指派"); ax[0].loglog(snrs, E["soft"], "o-", color=BLUE, label="EM"); ax[0].loglog(snrs, E["oracle"], "--", color=GRAY, label="位移已知")
ax[0].set_xlabel("SNR"); ax[0].set_ylabel("相對誤差"); ax[0].legend(fontsize=9)
ax[1].plot(truth, color="k", lw=1.2, label="真值"); ax[1].plot(x_hard, color=ORANGE, label="硬指派"); ax[1].plot(x_soft, color=BLUE, label="EM"); ax[1].set_title("SNR = 0.1 的估計"); ax[1].legend(fontsize=9); ax[1].set_xlabel("像素")
save(fig, "mra_em")
# 逐步動畫
rng = np.random.default_rng(3); s = 1.6; Y, t = simulate(truth, 600, s, rng); g = np.arange(d)
x0 = 1.2 * np.exp(-((g - 30) / 9.0) ** 2 / 2); x0 -= x0.mean(); _, _, H = run(Y, x0, 2.2, 61)
fr = []
for it, txt, ln in ((0, "初始參考只是一個寬的凸起。三張影像的後驗權重很分散，因為參考和資料都不可靠。", [1, 2]), (0, "", None), (2, "第 2 輪。兩個峰與中間的低谷已經成形，三張影像的權重也各自出現主要的峰。", [3, 4, 5]),
                    (8, "第 8 輪。右邊細窄的峰也出現了。權重越集中，平均越銳利，兩者互相推動。", [3, 4, 5, 6, 7]), (25, "第 25 輪。概似幾乎不再上升。橘色那張影像在兩個相近的位移之間仍然不確定，權重就分給兩邊。", [6, 7]), (60, "更新已經很小。參考和真值只差一個整體位移，這個自由度資料無法決定。", [8])):
    if ln is None: continue
    x, w, ll = H[it]; k = np.argmax(np.fft.irfft(np.fft.rfft(x) * np.conj(np.fft.rfft(truth)), d))
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.9), width_ratios=[1.3, 1.2, 1])
    ax[0].plot(np.roll(truth, k), color=GRAY, lw=1.2, label="真值（已對齊）"); ax[0].plot(x, color=BLUE, label=f"第 {it} 輪的參考"); ax[0].set_ylim(-4.8, 3.2); ax[0].legend(fontsize=9, loc="lower left")
    for q, c in zip((0, 1, 4), (ORANGE, GREEN, "#7a3ea8")): ax[1].plot(w[q], color=c, lw=1.5)
    ax[1].set_ylim(0, 1); ax[1].set_title("三張影像的位移權重"); ax[1].set_xlabel("位移")
    ax[2].plot([h[2] / 600 for h in H], color=GRAY, lw=1.2); ax[2].plot([it], [ll / 600], "o", color=BLUE); ax[2].set_title("每張影像的對數概似"); ax[2].set_xlabel("迭代"); fr.append((fig, txt, ln))
steps("mra-steps", fr, """
MRA_EM(影像 y_1..y_n)
  設定初始參考 x 與雜訊 σ
  重複：
      E 步：c[i,t] = <y_i, x 平移 t>          用 FFT 一次算完所有 t
            w[i,t] = exp(c[i,t]/σ²)，對 t 正規化
      M 步：x = 平均_i Σ_t w[i,t] · (y_i 移回 t)
            σ² = 平均_i Σ_t w[i,t] · ||y_i 移回 t − x||² / d
  直到對數概似不再上升
""")
# show
