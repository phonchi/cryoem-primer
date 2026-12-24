"""四種訓練目標學出來的濾波器：乾淨影像、另一份雜訊、挖掉中心的自己、原封不動的自己。"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, RED, GRAY
from _den import views, colored, offsets, fit, apply

def train_all(x, noise, h=3):
    """x：乾淨影像。noise()：每次呼叫產生一份獨立雜訊。回傳各種目標學到的 (濾波器, 位移表)。"""
    y1, y2 = x + noise(), x + noise()
    full, blind = offsets(h), offsets(h, blind=True)
    return {"乾淨目標": (fit(y1, x, full), full),
            "Noise2Noise": (fit(y1, y2, full), full),
            "blind-spot": (fit(y1, y1, blind), blind),
            "輸入等於目標": (fit(y1, y1, full), full)}

# hide
rng = np.random.default_rng(0); snr = .25; s = snr ** -.5
xtr, xte = views(300, rng), views(200, rng)
kinds = {"白雜訊": lambda sh: rng.normal(size=sh) * s, "相鄰像素相關": lambda sh: colored(sh, s, rng)}
fig, ax = plt.subplots(2, 6, figsize=(11.5, 4.3)); out = {}
print(f"SNR = {snr}，雜訊變異數 {s*s:.1f}；表中是測試影像的每像素平方誤差")
print(f"{'':10s}" + "".join(f"{k:>14s}" for k in ("乾淨目標", "Noise2Noise", "blind-spot", "輸入等於目標")))
for r, (nm, gen) in enumerate(kinds.items()):
    F = train_all(xtr, lambda: gen(xtr.shape)); yte = xte + gen(xte.shape)
    show(ax[r, 0], xte[3], "乾淨影像" if r == 0 else ""); show(ax[r, 1], yte[3], "含雜訊" if r == 0 else "")
    ax[r, 0].set_ylabel(nm)
    for c, (k, (w, o)) in enumerate(F.items()):
        d = apply(w, yte, o); out[r, c] = np.mean((d - xte) ** 2)
        show(ax[r, c + 2], d[3], f"{k}\n{out[r, c]:.2f}" if r == 0 else f"{out[r, c]:.2f}", vmin=xte[3].min(), vmax=xte[3].max())
    print(f"{nm:8s}" + "".join(f"{out[r, c]:16.3f}" for c in range(4)))
save(fig, "targets")
value(**{f"{'wc'[r]}{c}": v for (r, c), v in out.items()}, nv=s * s)
