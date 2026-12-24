"""把影像堆疊交給 relion_refine 做二維分類。"""
import re, subprocess, tempfile
from pathlib import Path
import mrcfile
import numpy as np

def relion2d(Y, K, iters=25, apix=3.0, diameter=100, seed=1):
    """寫成 RELION 的 STAR 與 MRC 檔，執行 relion_refine --K，再把結果讀回來。"""
    with tempfile.TemporaryDirectory() as d:
        Path(f"{d}/out").mkdir(); L = Y.shape[-1]; mrcfile.write(f"{d}/p.mrcs", Y.astype(np.float32), voxel_size=apix)
        head = ("data_optics\n\nloop_\n_rlnOpticsGroup #1\n_rlnOpticsGroupName #2\n_rlnImagePixelSize #3\n_rlnImageSize #4\n_rlnImageDimensionality #5\n"
                "_rlnVoltage #6\n_rlnSphericalAberration #7\n_rlnAmplitudeContrast #8\n"
                f"1 og1 {apix} {L} 2 300 2.7 0.1\n\ndata_particles\n\nloop_\n_rlnImageName #1\n_rlnMicrographName #2\n_rlnOpticsGroup #3\n")
        Path(f"{d}/p.star").write_text(head + "".join(f"{i+1:06d}@p.mrcs mic1 1\n" for i in range(len(Y))))
        cmd = ["relion_refine", "--i", "p.star", "--o", "out/run", "--K", str(K), "--iter", str(iters), "--tau2_fudge", "2",
               "--particle_diameter", str(diameter), "--zero_mask", "--flatten_solvent", "--psi_step", "10", "--offset_range", "3",
               "--offset_step", "2", "--oversampling", "1", "--norm", "--scale", "--dont_combine_weights_via_disc",
               "--pool", "30", "--j", "2", "--random_seed", str(seed)]
        log = subprocess.run(cmd, cwd=d, capture_output=True, text=True)
        if log.returncode: raise RuntimeError(log.stderr[-1500:])
        out = f"{d}/out/run_it{iters:03d}"; txt = Path(out + "_data.star").read_text().split("data_particles")[1]
        col = {m[0]: int(m[1]) - 1 for m in re.findall(r"_(rln\w+) #(\d+)", txt)}
        row = [l.split() for l in txt.splitlines() if "@" in l]; row.sort(key=lambda r: int(r[col["rlnImageName"]].split("@")[0]))
        cls = np.array([int(r[col["rlnClassNumber"]]) for r in row]) - 1; pmax = np.array([float(r[col["rlnMaxValueProbDistribution"]]) for r in row])
        return cls, pmax, mrcfile.read(out + "_classes.mrcs").copy()
