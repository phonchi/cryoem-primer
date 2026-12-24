"""一維的 non-uniform refinement：用另一半資料挑每個位置的濾波寬度。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY, RED

rng = np.random.default_rng(4)
N = 512; x = np.arange(N); f = np.fft.rfftfreq(N)
core = sum(a * np.exp(-(x - c) ** 2 / (2 * 2.0 ** 2)) for c, a in zip(range(120, 260, 9), rng.uniform(.6, 1.3, 16)))      # 剛性區：細節多
loop = sum(a * np.exp(-(x - c) ** 2 / (2 * 14.0 ** 2)) for c, a in ((300, .5), (345, .35), (385, .4)))                    # 柔性區：只剩低頻
truth = core + loop; s = 0.35
m1, m2 = truth + rng.normal(scale=s, size=N), truth + rng.normal(scale=s, size=N)

cuts = np.geomspace(0.008, 0.45, 24)                                     # 候選的截止頻率
butter = lambda m, c: np.fft.irfft(np.fft.rfft(m) / np.sqrt(1 + (f / c) ** 4), N)      # 二階 Butterworth 低通
bell = np.hanning(51) / np.hanning(51).sum()                            # 平均用的窗；一維的樣本少，取寬一點

F1, F2 = np.array([butter(m1, c) for c in cuts]), np.array([butter(m2, c) for c in cuts])
E = (F1 - m2) ** 2 + (F2 - m1) ** 2                                      # 拿一半濾波，預測另一半的原始值
Es = np.array([np.convolve(e, bell, "same") for e in E])                 # 在位置附近平均
pick = Es.argmin(0); nu = lambda F: F[pick, x]                           # 每個位置挑誤差最小的

# 對照：整段只用一個截止頻率，用同一個交叉驗證準則挑
one = E.sum(1).argmin()
# hide
P = lambda m: abs(np.fft.rfft(m)) ** 2; A, B = np.fft.rfft(m1), np.fft.rfft(m2); sm = lambda v: np.convolve(v, np.ones(9) / 9, "same")
fsc = np.clip(sm((A * B.conj()).real) / np.sqrt(sm(abs(A) ** 2) * sm(abs(B) ** 2)), 0, 1); wien = np.fft.irfft((A + B) / 2 * 2 * fsc / (1 + fsc), N)
est = {"不濾波": (m1 + m2) / 2, "由 FSC 的 Wiener 濾波": wien, "單一截止頻率": (F1[one] + F2[one]) / 2, "逐點挑選": (nu(F1) + nu(F2)) / 2}
e = {k: np.sqrt(np.mean((v - truth) ** 2)) for k, v in est.items()}; reg = {k: [np.sqrt(np.mean((v - truth)[a:b] ** 2)) for a, b in ((110, 265), (280, 500))] for k, v in est.items()}
fig, ax = plt.subplots(3, 1, figsize=(10.4, 5.6), sharex=True, gridspec_kw={"height_ratios": [1.2, 1.2, 1]})
for a, k, c in ((ax[0], "由 FSC 的 Wiener 濾波", ORANGE), (ax[1], "逐點挑選", BLUE)): a.plot(x, est["不濾波"], color=GRAY, lw=.6, alpha=.6); a.plot(x, est[k], color=c, label=k); a.plot(x, truth, "k--", lw=1, label="真值"); a.legend(fontsize=9, loc="upper right")
ax[2].semilogy(x, cuts[pick], color=BLUE, label="挑到的截止頻率"); ax[2].axhline(cuts[one], color=GREEN, ls=":", label="單一截止頻率"); ax[2].legend(fontsize=9, loc="lower left"); ax[2].set_xlabel("位置")
save(fig, "nur1d")
print("方法　　　　　　　　　全部　　剛性區　柔性區與背景")
for k in est: print(f"{k:<12s}　{e[k]:.3f}　　{reg[k][0]:.3f}　　{reg[k][1]:.3f}")
v = list(e.values()); value(raw=v[0], wiener=v[1], one=v[2], nu=v[3], wr=reg["由 FSC 的 Wiener 濾波"][0], wf=reg["由 FSC 的 Wiener 濾波"][1], nr=reg["逐點挑選"][0], nf=reg["逐點挑選"][1])
