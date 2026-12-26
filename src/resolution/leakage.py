"""資料洩漏：共用參考、重複粒子與共同的雜訊各把 FSC 抬高多少。"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, RED, GRAY
from _fsc import fsc
from _spa import project, random_rotations

def align_average(Y, ref):
    """每張影像平移到和參考互相關最大的位置再平均（循環平移，FFT 一次算完所有位移）。"""
    FY = np.fft.fft2(Y); cc = np.fft.ifft2(FY.conj() * np.fft.fft2(ref)).real
    j = cc.reshape(len(Y), -1).argmax(1); L = Y.shape[1]
    f = np.fft.fftfreq(L); u, v = np.unravel_index(j, (L, L))
    ph = np.exp(-2j * np.pi * (f[None, :, None] * u[:, None, None] + f[None, None, :] * v[:, None, None]))
    return np.fft.ifft2(FY * ph).real.mean(0)

def refine(Y, ref, rounds):
    for _ in range(rounds):
        ref = align_average(Y, ref)
    return ref

# hide
rng = np.random.default_rng(5); L, n = 32, 1500
# 參考：同一個分子的投影加上細節，零平均
x = project(random_rotations(1, rng), L)[0]; x = x - x.mean(); x += 1.2 * np.std(x) * np.fft.ifft2(np.fft.fft2(rng.normal(size=(L, L))) * (np.hypot(*np.meshgrid(np.fft.fftfreq(L), np.fft.fftfreq(L))) < .45)).real * (x > np.std(x) * .3)
x -= x.mean(); x /= x.std()
noise = lambda n: rng.normal(size=(n, L, L))
reps = 5; R = {k: [] for k in "abcdef"}; ns = [50, 100, 200, 400, 800, 1500]; tau2 = .002; P = {k: [] for k in ns}
for t in range(reps):
    N1, N2 = noise(n), noise(n)
    a1, a2 = align_average(N1, x), align_average(N2, x); R["a"].append(fsc(a1, a2)); ex = a1
    i1, i2 = noise(2)                               # 各自的隨機起點
    b1, b2 = refine(N1, i1, 3), refine(N2, i2, 3); b2 = align_average(b2[None], b1); R["b"].append(fsc(b1, b2))
    sig = 9.0
    m = 400; k = m // 5; lo = np.fft.ifft2(np.fft.fft2(x) * (np.hypot(*np.meshgrid(np.fft.fftfreq(L), np.fft.fftfreq(L))) < .28)).real; X1 = lo + sig * N1[:m]; X2 = lo + sig * N2[:m]; Z2 = X2.copy(); X2[:k] = X1[:k]      # 重複粒子（已知姿態）
    R["d"].append(fsc(X1.mean(0), X2.mean(0))); R["e"].append(fsc(X1.mean(0), Z2.mean(0)))
    g = np.sqrt(tau2) * rng.normal(size=(L, L)); [P[k].append(fsc(N1[:k].mean(0) + g, N2[:k].mean(0) + g)[1:]) for k in ns]      # 每張影像都帶同一個固定圖樣
mean = {k: np.mean(v, 0) for k, v in R.items() if v}; r = np.arange(L // 2)
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.5))
ax[0].plot(r[1:], mean["a"][1:], color=RED, label="兩半共用同一張參考"); ax[0].plot(r[1:], mean["b"][1:], color=BLUE, label="兩半各自從隨機圖開始"); ax[0].set_title("純雜訊影像"); ax[0].axhline(.143, color=GRAY, ls=":", lw=1.2)
q = np.arange(30, 1600); w = lambda f: np.average(f, axis=-1)
ax[1].semilogx(q, q * tau2 / (1 + q * tau2), color=GRAY, label=r"$n\tau^2/(\sigma^2+n\tau^2)$"); ax[1].semilogx(ns, [w(P[k]).mean() for k in ns], "o", color=RED, label="模擬"); ax[1].set_title("每張都有同一個微弱圖樣")
ax[2].plot(r[1:], mean["d"][1:], color=RED, label="兩半重複 20% 粒子"); ax[2].plot(r[1:], mean["e"][1:], color=BLUE, label="沒有重複"); ax[2].axhline(.2, color=GRAY, ls="--", lw=1.2); ax[2].set_title("重複粒子")
ax[1].set_xticks([50, 200, 1000], ["50", "200", "1000"]); ax[1].minorticks_off()
for a, l in zip(ax, ("環", "每一半的影像數", "環")): a.set_ylim(-.15, 1.05); a.set_xlabel(l); a.legend(fontsize=9)
save(fig, "leakage")
fig, ax = plt.subplots(1, 4, figsize=(8.4, 2.4)); show(ax[0], x, "參考"); show(ax[1], N1[0], "一張輸入（純雜訊）"); show(ax[2], ex, "對齊後平均，第一半"); show(ax[3], a2, "第二半"); save(fig, "leakage_img")
hi = slice(8, 16)
print(f"純雜訊、共用參考：平均 FSC {mean['a'][1:].mean():.2f}；各自起點：{mean['b'][1:].mean():+.2f}（隨機波動的尺度 {1/np.sqrt(2*np.pi*8):.2f}）")
print(f"重複 20%：第 13–15 環平均 {mean['d'][13:].mean():.2f}，沒有重複 {mean['e'][13:].mean():+.2f}")
p4 = [w(P[k]).mean() for k in ns]; print("固定圖樣（功率是雜訊的 0.2%）"); print("  每半張數", ns); print("  平均 FSC", [round(float(v), 2) for v in p4])
value(a=mean["a"][1:].mean(), b=mean["b"][1:].mean(), d=mean["d"][13:].mean(), e=mean["e"][13:].mean(), cc=np.corrcoef(ex.ravel(), x.ravel())[0, 1], p200=p4[2], p1500=p4[-1])
