"""公開套件怎麼算投影與 CTF：ASPIRE、RELION、EMAN2 與 numpy 版對照。"""
import logging
logging.disable(logging.WARNING)
import subprocess
import tempfile
import numpy as np
import mrcfile
from aspire.operators import RadialCTFFilter
from aspire.volume import Volume
from scipy.spatial.transform import Rotation
from _lab import plt, save, show, value
from _spa import ctf, project, volume

L, px, (rot, tilt, psi) = 64, 3.0, (30.0, 65.0, -40.0)                    # 角度為度，RELION 的 rot、tilt、psi
R = Rotation.from_euler("ZYZ", (rot, tilt, psi), degrees=True).as_matrix().T   # 本站的 R：結構轉到影像座標
V = volume(L); truth = project(R[None], L)[0]; H = np.fft.fftshift(ctf(L, 1.5, px, B=0))
P, C = {}, {}
P["ASPIRE"] = Volume(V, pixel_size=px).project(R.T[None]).asnumpy()[0] * L
C["ASPIRE"] = RadialCTFFilter(voltage=300, defocus=1.5e4, Cs=2.7, alpha=0.1).evaluate_grid(L, pixel_size=px)

with tempfile.TemporaryDirectory() as d:
    def run(*args): subprocess.run([str(a) for a in args], cwd=d, check=True, capture_output=True, timeout=90)
    def write(name, a):
        with mrcfile.new(f"{d}/{name}") as m: m.set_data(a.astype(np.float32)); m.voxel_size = px
    read = lambda name: mrcfile.read(f"{d}/{name}").squeeze()
    write("v.mrc", V); write("blank.mrc", np.zeros((L, L)))
    run("relion_project", "--i", "v.mrc", "--o", "p.mrc", "--angpix", px, "--rot", rot, "--tilt", tilt, "--psi", psi)
    run("relion_ctf_toolbox", "--simulate", "c.mrc", "--angpix", px, "--box", L, "--kV", 300, "--Cs", 2.7, "--Q0", 0.1, "--defU", 15000)
    run("e2project3d.py", "v.mrc", "--outfile=q.mrc", f"--orientgen=single:az={rot + 90}:alt={tilt}:phi={psi - 90}", "--projector=standard", "--compressbits=0")
    run("e2proc2d.py", "blank.mrc", "h.mrc", f"--process=math.simulatectf:purectf=1:defocus=1.5:voltage=300:cs=2.7:ampcont=10:apix={px}:bfactor=0:phaseflip=1")
    P["RELION"], C["RELION"], P["EMAN2"] = read("p.mrc"), read("c.mrc"), read("q.mrc")
    C["EMAN2"] = np.fft.fftshift(np.fft.fft2(read("h.mrc")).real)                    # EMAN2 輸出的是點擴散函數，轉回頻率
fx = np.fft.fftshift(np.fft.fftfreq(L, px)); X, Y = np.meshgrid(fx, fx)
print("套件      投影的相對誤差   零頻率的 CTF   與本站的最大差（已乘上正負號）：沿 y 軸    全部頻率")
for k in P:
    e = np.linalg.norm(P[k] - truth) / np.linalg.norm(truth); r = np.sign(C[k][L // 2, L // 2] * H[L // 2, L // 2])
    D = np.abs(C[k] - r * H)
# hide
    value(**{f"p{k}": e, f"c{k}": D[:, L // 2].max(), f"a{k}": D.max()})
# show
    print(f"{k:8s} {e:12.1e} {C[k][L // 2, L // 2]:+15.3f} {D[:, L // 2].max():38.0e} {D.max():11.0e}")
def H_scaled(a):
    """本站的 CTF，但 x 方向的頻率乘上 a。"""
    s2, lam = (a * X) ** 2 + Y ** 2, 0.0196876
    return -np.sin(np.pi * lam * 1.5e4 * s2 - 0.5 * np.pi * 2.7e7 * lam ** 3 * s2 ** 2 + np.arcsin(0.1))
q = np.abs(C["EMAN2"] + H_scaled(L / (L + 2))).max()
# hide
value(fix=q)
# show
print(f"EMAN2 的 x 軸頻率若改乘 {L}/{L + 2}，全部頻率的最大差降為 {q:.2f}")
# hide
fig, ax = plt.subplots(2, 4, figsize=(10, 5.2))
for i, (k, t) in enumerate([(None, "解析投影")] + [(k, k) for k in P]):
    im = truth if k is None else P[k]; show(ax[0, i], im, t)
    if k is None: ax[1, 0].axis("off"); ax[1, 0].text(.5, .5, "下排：與解析投影的差\n（最大值的 %）", ha="center", va="center", transform=ax[1, 0].transAxes)
    else: show(ax[1, i], 100 * (im - truth) / truth.max(), cmap="RdBu_r", vmin=-1.5, vmax=1.5)
fig.colorbar(ax[1, 3].images[0], ax=ax[1, :], shrink=.8, pad=.01)
save(fig, "packages")
