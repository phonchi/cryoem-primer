"""LoG 挑粒子：自寫版與 RELION 的 relion_autopick --LoG。"""
import tempfile
from pathlib import Path
import mrcfile
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY, RED
from _mic import BOX, PX, RAD, match, micrograph, nms, prf
from _blob import log_score
from _relion import read_star, relion, version

# hide
rng = np.random.default_rng(2); L, n = 1024, 180
y, xy = micrograph(L, n, rng, amp=4.0, junk=12, ramp=2.0)
S = log_score(y, [10, 12, 14]); med = np.median(S); sd = 1.4826 * np.median(np.abs(S - med)); Z = (S - med) / sd
edge = lambda p: np.all((p >= 20) & (p < L - 20), 1)
c, s = nms(Z, 3.0, 22); k = edge(c); c, s = c[k], s[k]; ok = match(c, xy, 8)
with tempfile.TemporaryDirectory() as d:
    d = Path(d); ver = version(d); (d / "Mic").mkdir(); mrcfile.write(d / "Mic/m1.mrc", y.astype(np.float32), voxel_size=PX)
    (d / "mics.star").write_text("data_optics\n\nloop_\n_rlnOpticsGroupName\n_rlnOpticsGroup\n_rlnMicrographPixelSize\n_rlnVoltage\n_rlnSphericalAberration\n_rlnAmplitudeContrast\n"
                                 f"og1 1 {PX} 300 2.7 0.1\n\ndata_micrographs\n\nloop_\n_rlnMicrographName\n_rlnOpticsGroup\nMic/m1.mrc 1\n")
    def autopick(adj):
        relion("relion_autopick", "--i", "mics.star", "--odir", "Pick/", "--pickname", "autopick", "--LoG", "--LoG_diam_min", 80, "--LoG_diam_max", 112,
               "--LoG_adjust_threshold", adj, "--Log_invert", "--lowpass", 20, cwd=d)
        st = next(iter(b for b in read_star(next((d / "Pick").rglob("m1_autopick.star"))).values() if b))
        q, fom = np.c_[np.array(st["rlnCoordinateX"], float), np.array(st["rlnCoordinateY"], float)], np.array(st["rlnAutopickFigureOfMerit"], float)
        o = np.argsort(-fom); q = q[o]; return q[edge(q)]
    R = {a: autopick(a) for a in (0, 1, 2, 3)}
rc = R[0][:len(ok)]; rok = match(rc, xy, 8)
print(f"RELION {ver}；真實粒子 {n} 顆，污染 12 塊，對位容差 8 像素（{8 * PX:.0f} Å）")
print("                      挑出   precision   recall      F1")
rows = [("自寫 LoG", ok)] + [(f"RELION，門檻 +{a}", match(q, xy, 8)) for a, q in R.items()] + [(f"RELION，前 {len(ok)} 名", rok)]
for nm, q in rows: print(f"{nm:<18s}{len(q):6d}" + "".join(f"{x:10.2f}" for x in prf(q, n)))
fig, ax = plt.subplots(1, 3, figsize=(11, 3.9)); w = slice(0, 512); lim = dict(cmap="gray")
from scipy.ndimage import gaussian_filter
g = gaussian_filter(y, 2)[w, w]; lo, hi = np.percentile(g, [1, 99.7])
def circ(a, p, good):
    for q, o in zip(p, good):
        if q[0] < 512 and q[1] < 512: a.add_patch(plt.Circle(q, RAD, fill=False, color=GREEN if o else RED, lw=1.3))
show(ax[0], g, "顯微照片（低通後，左上四分之一）", vmin=lo, vmax=hi)
show(ax[1], Z[w, w], "LoG 分數與自寫版的挑選", vmin=-3, vmax=8); circ(ax[1], c, ok)
show(ax[2], g, f"RELION，分數前 {len(ok)} 名", vmin=lo, vmax=hi); circ(ax[2], rc, rok)
for a in ax[1:]: a.set_xlim(0, 511); a.set_ylim(511, 0)
save(fig, "blob")
p, r, f = prf(ok, n); P, R, F = prf(rok, n)
P0, R0, F0 = prf(rows[1][1], n); P1, R1, _ = prf(rows[2][1], n); value(P1=P1, R1=R1, P0=P0, R0=R0, n0=len(rows[1][1]), ver=ver, n=n, nm=len(ok), nr=len(rok), p=p, r=r, f=f, P=P, R=R, F=F)
