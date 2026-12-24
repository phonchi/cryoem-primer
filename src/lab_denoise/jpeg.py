"""把含雜訊的顯微照片存成 8 位元與 JPEG：檔案多大、對平均後的粒子有什麼影響。"""
import io
import numpy as np
from PIL import Image
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY, PURPLE
from _den import views, frc

def to_uint8(m, clip=4):
    """減平均、除標準差、截在 ±clip 倍標準差，再量化成 256 階。回傳影像與還原用的 (平均, 階距)。"""
    mu, d = m.mean(), 2 * clip * m.std() / 255
    return np.clip(np.rint((m - mu) / d + 127.5), 0, 255).astype(np.uint8), (mu, d)

def jpeg(m, quality):
    """回傳 (還原後的影像, 檔案位元組數)。"""
    u, (mu, d) = to_uint8(m); buf = io.BytesIO()
    Image.fromarray(u).save(buf, "JPEG", quality=quality)
    return (np.asarray(Image.open(buf), float) - 127.5) * d + mu, buf.tell()

# hide
rng = np.random.default_rng(12); L, g, nm = 48, 16, 14; s2 = 10.0; X = views(4, rng); q = np.arange(L // 2) / L
cfg = [("原始浮點", None, GRAY), ("8 位元", "u8", GREEN), ("JPEG 95", 95, BLUE), ("JPEG 80", 80, PURPLE), ("JPEG 50", 50, ORANGE), ("JPEG 20", 20, RED)]
size = {c[0]: 0 for c in cfg}; dist = dict(size); acc = {c[0]: np.zeros((4, L, L)) for c in cfg}; cnt = np.zeros(4)
for _ in range(nm):
    z = rng.integers(4, size=(g, g)); m = X[z].transpose(0, 2, 1, 3).reshape(g * L, g * L) + s2 ** .5 * rng.normal(size=(g * L, g * L)); cnt += np.bincount(z.ravel(), minlength=4)
    for nme, c, _c in cfg:
        if c is None: r, b = m, m.size * 4
        elif c == "u8": u, (mu, d) = to_uint8(m); r, b = (u - 127.5) * d + mu, m.size
        else: r, b = jpeg(m, c)
        size[nme] += b; dist[nme] += np.mean((r - m) ** 2) / nm; p = r.reshape(g, L, g, L).transpose(0, 2, 1, 3)
        for k in range(4): acc[nme][k] += p[z == k].sum(0)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5)); print("格式       檔案大小  多出的誤差÷σ²  平均影像對真值的誤差")
for nme, c, col in cfg:
    a = acc[nme] / cnt[:, None, None]; fr = np.mean([frc(i, t) for i, t in zip(a, X)], 0); ratio = size[nme] / size["原始浮點"]; e = np.mean((a - X) ** 2)
    ax[0].plot(q[1:], fr[1:], color=col, lw=4 if c is None else 1.8, alpha=.5 if c is None else 1, label=nme); ax[1].plot(100 * ratio, e, "o", color=col); ax[1].annotate(nme, (100 * ratio, e), xytext=(-4, 9) if c != 95 else (-14, -18), textcoords="offset points", fontsize=9)
    print(f"{nme:8s} {ratio:8.1%} {dist[nme] / s2:12.4f} {e:16.5f}")
    if c: value(**{f"r{c}": 100 * ratio, f"d{c}": dist[nme] / s2, f"e{c}": e})
    else: value(e0=e)
ax[0].set_xlabel("頻率（1／像素）"); ax[0].set_title(f"平均影像對真值的 FRC（每類約 {int(cnt.mean())} 張）"); ax[0].legend(fontsize=9, loc="lower left")
ax[1].set_xscale("log"); ax[1].set_xticks([2, 5, 10, 25, 100], ["2%", "5%", "10%", "25%", "100%"]); ax[1].minorticks_off(); ax[1].set_xlabel("檔案大小（相對於 32 位元浮點）"); ax[1].set_title("平均影像的每像素誤差"); ax[1].set_ylim(0, .0145); ax[1].set_xlim(2, 220); save(fig, "jpeg")
value(n=int(cnt.mean()), th=(8 / 255) ** 2 / 12)
