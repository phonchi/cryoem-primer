"""不看乾淨影像，估計一個濾波器的誤差：四種做法和真實誤差比較。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, PURPLE, RED
from _den import views, colored

def kernel(L, width, blind=False):
    """高斯濾波器（總和為 1）；blind 時把中心歸零再正規化。"""
    r = np.fft.fftfreq(L) * L
    k = np.exp(-(r[:, None] ** 2 + r[None] ** 2) / (2 * width ** 2))
    if blind: k[0, 0] = 0
    return k / k.sum()

def estimates(x, y, y2, width, s2):
    """每像素的誤差估計。x 只用來算真實誤差。"""
    L = x.shape[-1]; k, b = kernel(L, width), kernel(L, width, True)
    conv = lambda h: np.fft.ifft2(np.fft.fft2(y) * np.fft.fft2(h)).real
    f, g = conv(k), conv(b); m = lambda u: np.mean(u ** 2)
    return {"真實誤差": m(f - x), "SURE": m(f - y) + 2 * s2 * k[0, 0] - s2,
            "Noise2Noise": m(f - y2) - s2, "Noise2Same 上界": m(f - y) + 2 * np.sqrt(s2 * m(f - g)) - s2,
            "blind-spot": m(g - y) - s2, "blind-spot 真實誤差": m(g - x)}

# hide
rng = np.random.default_rng(1); snr = .25; s2 = 1 / snr; x = views(150, rng); ws = np.linspace(.4, 5, 24)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
sty = {"真實誤差": (GREEN, "-", 5), "SURE": (BLUE, "--", 2), "Noise2Noise": (ORANGE, ":", 2.6), "Noise2Same 上界": (PURPLE, "-", 1.6),
       "blind-spot 真實誤差": ("#9ccdb9", "-", 5), "blind-spot": (RED, "--", 2)}
for a, nm in zip(ax, ("白雜訊", "相鄰像素相關的雜訊")):
    gen = (lambda: rng.normal(size=x.shape) * s2 ** .5) if nm == "白雜訊" else (lambda: colored(x.shape, s2 ** .5, rng))
    y, y2 = x + gen(), x + gen(); E = [estimates(x, y, y2, w, s2) for w in ws]
    for k, (c, ls, lw) in sty.items():
        a.plot(ws, [e[k] for e in E], color=c, ls=ls, lw=lw, label=k)
    a.axhline(0, color="#c9d1dc", lw=1); a.set_title(nm); a.set_xlabel("濾波器寬度（像素）"); a.set_ylim(-1.2, 3)
    pick = {k: ws[int(np.argmin([e[k] for e in E]))] for k in sty}; t = "w" if nm == "白雜訊" else "c"
    print(nm, "各準則選到的寬度：", {k: round(float(v), 2) for k, v in pick.items()})
    i = int(np.argmin(abs(ws - 1.2)))
    value(**{f"{t}_true": pick["真實誤差"], f"{t}_sure": pick["SURE"], f"{t}_n2n": pick["Noise2Noise"], f"{t}_same": pick["Noise2Same 上界"],
             f"{t}_risk": min(e["真實誤差"] for e in E), f"{t}_risk_sure": E[int(np.argmin([e["SURE"] for e in E]))]["真實誤差"],
             f"{t}_risk_same": E[int(np.argmin([e["Noise2Same 上界"] for e in E]))]["真實誤差"], f"{t}_bs_min": min(e["blind-spot"] for e in E)})
ax[0].set_ylabel("每像素平方誤差"); ax[1].legend(fontsize=9, loc="upper right")
save(fig, "estimators")
