"""把影像寫成 RELION 的檔案，呼叫 relion_refine 做二維分類，再讀回結果。"""
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
import mrcfile
import numpy as np

RELION = os.environ.get("RELION_BIN") or os.path.dirname(shutil.which("relion_refine") or "")


def write_stack(path, a, pixel):
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.asarray(a, np.float32)); m.set_image_stack(); m.voxel_size = pixel


def read_star(path, block):
    cols, rows, on = [], [], False
    for ln in Path(path).read_text().splitlines():
        t = ln.split()
        if ln.startswith("data_"): on = ln.strip() == f"data_{block}"
        elif on and ln.startswith("_rln") and len(t) > 1 and t[1].startswith("#"): cols.append(t[0][4:])
        elif on and cols and len(t) == len(cols): rows.append(t)
    return {c: np.array(v) for c, v in zip(cols, zip(*rows))}


def class2d(y, ref=None, iters=10, pixel=3.0, diameter=80, T=2, seed=1, zero_mask=True):
    """K = 1 的二維分類。回傳每輪的類別平均、最後一輪每張影像的最大機率、版本。"""
    L = y.shape[-1]; exe = os.path.join(RELION, "relion_refine")
    with tempfile.TemporaryDirectory(prefix="relion-") as t:
        d = Path(t); (d / "out").mkdir(); write_stack(d / "p.mrcs", y, pixel)
        (d / "p.star").write_text("data_optics\n\nloop_\n" + "".join(f"_rln{c} #{i + 1}\n" for i, c in enumerate(["OpticsGroup", "OpticsGroupName", "ImagePixelSize", "ImageSize", "ImageDimensionality", "Voltage", "SphericalAberration", "AmplitudeContrast"]))
                                  + f"1 og1 {pixel} {L} 2 300 2.7 0.1\n\ndata_particles\n\nloop_\n_rlnImageName #1\n_rlnOpticsGroup #2\n" + "".join(f"{i + 1:06d}@p.mrcs 1\n" for i in range(len(y))))
        cmd = [exe, "--i", "p.star", "--o", "out/r", "--K", 1, "--iter", iters, "--tau2_fudge", T, "--particle_diameter", diameter, *(["--zero_mask"] if zero_mask else []), "--flatten_solvent", "--psi_step", 10, "--oversampling", 1,
               "--offset_range", 4, "--offset_step", 2, "--pad", 2, "--pool", 10, "--j", 2, "--random_seed", seed, "--dont_check_norm"]
        if ref is not None:
            write_stack(d / "ref.mrcs", ref[None], pixel); cmd += ["--ref", "ref.mrcs"]
        r = subprocess.run([*map(str, cmd)], cwd=d, capture_output=True, text=True, timeout=280, env={**os.environ, "OMP_NUM_THREADS": "1", "PATH": RELION + os.pathsep + os.environ["PATH"]})
        if r.returncode: raise RuntimeError(r.stdout[-1200:] + r.stderr[-1200:])
        avg = [mrcfile.read(d / f"out/r_it{i:03d}_classes.mrcs").reshape(L, L).astype(float) for i in range(iters + 1)]
        pm = read_star(d / f"out/r_it{iters:03d}_data.star", "particles")["MaxValueProbDistribution"].astype(float)
        v = re.search(r"version:?\s*([\d.]+)", subprocess.run([exe, "--version"], capture_output=True, text=True).stdout).group(1)
    return np.array(avg), pm, v
