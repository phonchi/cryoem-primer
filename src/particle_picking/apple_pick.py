"""ASPIRE 的 APPLE picker：不給模板，也不給標記。"""
import contextlib, io, logging, tempfile, warnings
from pathlib import Path
import mrcfile
import numpy as np
from _lab import plt, save, value, GREEN, RED
from _mic import RAD, match, micrograph, prf
from scipy.ndimage import gaussian_filter

logging.disable(logging.CRITICAL); warnings.filterwarnings("ignore")

def apple(y, size, query, container, tau1, tau2):
    """把影像寫成 MRC，交給 aspire.apple。分數最高的 tau1 個視窗當粒子，tau2 名之後的當雜訊。
    APPLE 內部會把尺寸除以 2（預設影像已縮小一半），這裡不縮小，所以傳入兩倍的值。"""
    from aspire.apple.apple import Apple
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        f = Path(d) / "m.mrc"; mrcfile.write(f, y.astype(np.float32))
        p = Apple(size, d, query_image_size=query, container_size=container, tau1=tau1, tau2=tau2, mrc_shrink_factor=1, mrc_gauss_filter_size=7, mrc_gauss_filter_sigma=1.5,
                  mrc_margin_left=4, mrc_margin_right=4, mrc_margin_top=4, mrc_margin_bottom=4, conv_map_nthreads=4, minimum_overlap_amount=6)
        return np.asarray(p.process_micrograph_centers(str(f)), float)

rng = np.random.default_rng(23); L, n = 1024, 150; q = (L // 12) ** 2; out = {}
y, xy = micrograph(L, n, rng, amp=4.0, junk=8, ramp=0.0)
for a, b in ((.03, .3), (.08, .5)): out[a, b] = apple(y, 32, 24, 220, int(a * q), int(b * q))
# hide
print("當作粒子／雜訊的比例　挑選數　precision　recall"); r = {}
for (a, b), c in out.items(): ok = match(c, xy, 10); r[a] = (len(c), *prf(ok, n)[:2]); print(f"  前 {a:.0%}，後 {1 - b:.0%}　　　　{len(c):4d}　　{r[a][1]:.2f}　　　{r[a][2]:.2f}")
c = out[.08, .5]; ok = match(c, xy, 10); lp = gaussian_filter(y, 2); fig, ax = plt.subplots(1, 2, figsize=(9, 4.6))
for a in ax: a.imshow(lp, cmap="gray", vmin=np.quantile(lp, .002), vmax=np.quantile(lp, .998)); a.set_xticks([]); a.set_yticks([])
for (u, v), k in zip(c, ok): ax[1].add_patch(plt.Circle((u, v), RAD + 4, fill=False, color=GREEN if k else RED, lw=1.2))
ax[0].set_title("低通後的影像"); ax[1].set_title("APPLE 的結果"); save(fig, "apple_pick")
value(n=n, k=r[.08][0], p=r[.08][1], r=r[.08][2], p3=r[.03][1], r3=r[.03][2])
