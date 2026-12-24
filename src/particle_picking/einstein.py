"""模板偏差：在純雜訊裡挑粒子，平均起來就是模板。"""
import numpy as np
from scipy.stats import norm
from _lab import plt, save, show, value, BLUE, ORANGE, GRAY, GREEN
from _mic import BOX, nms, templates
from _ncc import MASK, conv
from _spa import project, random_rotations

rng = np.random.default_rng(5); L, c, h = 1024, 3.0, BOX // 2
def unit(t):
    t = (t - t[MASK > 0].mean()) * MASK; return t / np.linalg.norm(t)
def lowpass(t, cut):                                     # cut：像素為單位的截止週期
    f = np.fft.fftfreq(BOX); return np.real(np.fft.ifft2(np.fft.fft2(t) * (np.hypot(f[None], f[:, None]) < 1 / cut)))
raw = project(random_rotations(2, rng), BOX)
def pick(noise, tau):
    """回傳挑到的視窗與分數。雜訊的變異數是 1，所以分數就是 z 值。"""
    p, s = nms(conv(np.fft.fft2(noise), tau, L), c, 16); k = np.all((p >= h) & (p < L - h), 1)
    return [noise[y - h:y + h, x - h:x + h] for x, y in p[k]], s[k]

# hide
sharp = raw + 0.9 * raw.max() * np.sin(2 * np.pi * np.arange(BOX) / 5)[None] * (raw > .15 * raw.max())        # 加上週期 5 像素的細條紋，方便看高頻
T = {"A": unit(sharp[0]), "B": unit(raw[1])}; T["低通後的 A"] = unit(lowpass(sharp[0], 8)); W = {k: [] for k in T}; Z = {k: [] for k in T}
for _ in range(8):
    N = rng.normal(size=(L, L))
    for k in T:
        w, s = pick(N, T[k]); W[k] += w; Z[k] += list(s)
avg = {k: np.mean(w, 0) for k, w in W.items()}; cc = lambda a, b: np.corrcoef(a[MASK > 0], b[MASK > 0])[0, 1]
amp = {k: float((avg[k] * T[k]).sum()) for k in T}; mills = norm.pdf(c) / norm.sf(c)
print(f"門檻 {c:.0f}σ；挑到的視窗數：" + "，".join(f"{k} {len(w)}" for k, w in W.items()))
for k in T: print(f"模板 {k}：平均影像與模板的相關 {cc(avg[k], T[k]):.3f}，與另一個模板 {cc(avg[k], T['B' if k != 'B' else 'A']):.3f}；沿模板方向的分量 {amp[k]:.2f}σ，分數平均 {np.mean(Z[k]):.2f}σ")
print(f"只看門檻的理論值 φ(c)/Φ̄(c) = {mills:.2f}σ")
half = [np.mean(W["A"][i::2], 0) for i in (0, 1)]; hc = cc(*half); f = np.fft.fftfreq(BOX); R = np.hypot(f[None], f[:, None]); e = np.arange(.02, .5, .04)
def frc(a, b):
    a, b = np.fft.fft2(a * MASK), np.fft.fft2(b * MASK); return [np.real(np.vdot(a[q], b[q])) / np.linalg.norm(a[q]) / np.linalg.norm(b[q]) for q in [(R >= x) & (R < x + .04) for x in e]]
fA, fL = frc(avg["A"], T["A"]), frc(avg["低通後的 A"], T["A"])
fig, ax = plt.subplots(1, 6, figsize=(12.4, 2.7), width_ratios=[1, 1, 1, 1, 1, 1.7])
show(ax[0], T["A"], "模板 A"); show(ax[1], W["A"][0], "一個挑到的視窗"); show(ax[2], avg["A"], f"{len(W['A'])} 個的平均"); show(ax[3], T["B"], "模板 B"); show(ax[4], avg["B"], f"{len(W['B'])} 個的平均")
ax[5].plot(e + .02, fA, color=ORANGE, label="用原模板挑"); ax[5].plot(e + .02, fL, color=BLUE, label="模板先低通"); ax[5].axvline(1 / 8, color=GRAY, ls=":"); ax[5].set_xlabel("空間頻率（1/像素）"); ax[5].set_title("平均影像與模板 A 的相關", fontsize=11); ax[5].legend(fontsize=8)
save(fig, "einstein")
hi = (e + .02) > .15
value(nA=len(W["A"]), cA=cc(avg["A"], T["A"]), cAB=cc(avg["A"], T["B"]), cB=cc(avg["B"], T["B"]), aA=amp["A"], mills=mills, half=hc, hiA=np.mean(np.array(fA)[hi]), hiL=np.mean(np.array(fL)[hi]), z=np.mean(Z["A"]))
