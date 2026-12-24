"""同一批影像交給 RELION 做二維分類"""
import re, subprocess, tempfile, time
from pathlib import Path
import mrcfile
import numpy as np
from sklearn.metrics import homogeneity_completeness_v_measure as hcv
from _lab import value
from _align import data, em2d, small_re2dc, L
from _knn import knn_sup, merge

sizes = [200] * 4 + [25] * 8; K = len(sizes)
ver = subprocess.run(["relion_refine", "--version"], capture_output=True, text=True).stdout
print("RELION", re.search(r"\d+\.\d+\.\d+", ver).group(), "，K =", K, "，25 輪，CPU")

def relion(Y, folder):
    """寫出 .mrcs 與 .star，執行 relion_refine 的二維分類，讀回類別。"""
    d = Path(folder); X = Y - Y.mean(); X = (X / X.std()).astype(np.float32)
    with mrcfile.new(d / "p.mrcs") as f: f.set_data(X); f.set_image_stack(); f.voxel_size = 4.0
    head = "data_optics\n\nloop_\n_rlnOpticsGroup #1\n_rlnOpticsGroupName #2\n_rlnVoltage #3\n_rlnSphericalAberration #4\n_rlnAmplitudeContrast #5\n_rlnImagePixelSize #6\n_rlnImageSize #7\n_rlnImageDimensionality #8\n1 g1 300 2.7 0.1 4.0 %d 2\n\ndata_particles\n\nloop_\n_rlnImageName #1\n_rlnOpticsGroup #2\n" % L
    (d / "p.star").write_text(head + "".join(f"{i + 1:06d}@p.mrcs 1\n" for i in range(len(Y))))
    cmd = f"relion_refine --i p.star --o ./run --iter 25 --K {K} --particle_diameter 112 --tau2_fudge 2 --psi_step 12 --offset_range 1 --offset_step 2 --oversampling 1 --norm --scale --pad 2 --j 2 --random_seed 1 --dont_combine_weights_via_disc --pool 30"
    r = subprocess.run(cmd.split(), cwd=d, capture_output=True, text=True); assert r.returncode == 0, r.stderr[-800:]
    txt = (d / "run_it025_data.star").read_text().split("data_particles")[1]; col = {m[0]: int(m[1]) - 1 for m in re.findall(r"(_rln\w+) #(\d+)", txt)}
    rows = [l.split() for l in txt.splitlines() if "@" in l]; lab = np.zeros(len(Y), int)
    for q in rows: lab[int(q[col["_rlnImageName"]].split("@")[0]) - 1] = int(q[col["_rlnClassNumber"]]) - 1
    return lab

Y, _, z, sig = data(sizes, 1.0, seed=0); t = time.perf_counter()
with tempfile.TemporaryDirectory() as d: lab = relion(Y, d)
sec = time.perf_counter() - t
res = {"RELION": lab, "k-means 式": em2d(Y, K, sig, soft=False, starts=3)[0], "ML2D 式": em2d(Y, K, sig, soft=True, starts=3)[0], "RE2DC 式": small_re2dc(Y, sig, lambda F, tau: merge(knn_sup(F, tau)))[0]}
print("方法           同質性  完整性  V-measure  群數")
for (n, lab), key in zip(res.items(), ("rel", "k", "m", "r")):
    v = hcv(z, lab); print(f"{n:<12}{v[0]:8.2f}{v[1]:8.2f}{v[2]:10.2f}{len(np.unique(lab[lab >= 0])):8d}"); value(**{key: v[2]})
print(f"RELION 用了 {sec:.0f} 秒"); value(sec=sec, K=len(np.unique(res["RELION"])))
