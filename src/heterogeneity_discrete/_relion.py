"""把模擬資料寫成 RELION 看得懂的檔案，並呼叫它的程式。"""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
import mrcfile
import numpy as np

RELION = os.environ.get("RELION_BIN") or os.path.dirname(shutil.which("relion_refine") or "")


def euler(R):
    """R = [Rz(rot) Ry(tilt) Rz(psi)]ᵀ 的三個角（度）；RELION 的影像座標是 R r。"""
    tilt = np.arccos(np.clip(R[:, 2, 2], -1, 1))
    return np.degrees(np.stack([np.arctan2(R[:, 2, 1], R[:, 2, 0]), tilt, np.arctan2(R[:, 1, 2], -R[:, 0, 2])], 1))


def matrix(a):
    """euler 的反函數。"""
    a = np.radians(a); c, s = np.cos(a).T, np.sin(a).T
    z = lambda i: np.stack([np.stack([c[i], s[i], 0 * c[i]], -1), np.stack([-s[i], c[i], 0 * c[i]], -1), np.stack([0 * c[i], 0 * c[i], 0 * c[i] + 1], -1)], 1)
    y = np.stack([np.stack([c[1], 0 * c[1], -s[1]], -1), np.stack([0 * c[1], 0 * c[1] + 1, 0 * c[1]], -1), np.stack([s[1], 0 * c[1], c[1]], -1)], 1)
    return z(2) @ y @ z(0)


def write_mrc(path, a, pixel):
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.asarray(a, np.float32)); m.voxel_size = pixel


def read_mrc(path):
    with mrcfile.open(path, permissive=True) as m:
        return m.data.astype(float)


def write_star(d, y, R=None, defocus_um=None, pixel=3.0, half=None):
    """寫 particles.mrcs 與 particles.star（RELION 3.1 之後的兩段格式）。"""
    L = y.shape[-1]
    with mrcfile.new(d / "particles.mrcs", overwrite=True) as m:
        m.set_data(np.asarray(y, np.float32)); m.set_image_stack(); m.voxel_size = pixel
    cols, rows = ["ImageName", "OpticsGroup"], [[f"{i + 1:06d}@particles.mrcs", "1"] for i in range(len(y))]
    def add(names, vals):
        cols.extend(names)
        for r, v in zip(rows, np.atleast_2d(np.asarray(vals).T).T): r.extend(f"{x:.5f}" for x in v)
    if R is not None: add(["AngleRot", "AngleTilt", "AnglePsi", "OriginXAngst", "OriginYAngst"], np.c_[euler(R), np.zeros((len(y), 2))])
    if defocus_um is not None: add(["DefocusU", "DefocusV", "DefocusAngle", "CtfBfactor"], np.c_[defocus_um * 1e4, defocus_um * 1e4, 0 * defocus_um, 0 * defocus_um + 60])
    if half is not None:
        cols.append("RandomSubset"); [r.append(str(h)) for r, h in zip(rows, half)]
    block = lambda name, c, rr: f"\ndata_{name}\n\nloop_\n" + "".join(f"_rln{x} #{i + 1}\n" for i, x in enumerate(c)) + "\n".join(" ".join(r) for r in rr) + "\n"
    opt = ["OpticsGroup", "OpticsGroupName", "ImagePixelSize", "ImageSize", "ImageDimensionality", "Voltage", "SphericalAberration", "AmplitudeContrast"]
    (d / "particles.star").write_text(block("optics", opt, [["1", "og1", str(pixel), str(L), "2", "300", "2.7", "0.1"]]) + block("particles", cols, rows))


def read_star(path, block="particles"):
    """讀一個 loop_ 區塊，回傳 {欄名: 字串陣列}。"""
    cols, rows, on = [], [], False
    for ln in Path(path).read_text().splitlines():
        t = ln.split()
        if ln.startswith("data_"): on = ln.strip() == f"data_{block}"
        elif on and ln.startswith("_rln"): cols.append(t[0][4:])
        elif on and len(t) == len(cols) > 1: rows.append(t)
    return {c: np.array(v) for c, v in zip(cols, zip(*rows))}


def relion(d, prog, *args, mpi=0):
    """在資料夾 d 執行 RELION 的程式；失敗就把訊息丟出來。"""
    exe = os.path.join(RELION, prog)
    cmd = ([os.path.join(RELION, "mpirun"), "--oversubscribe", "-n", str(mpi)] if mpi else []) + [exe, *map(str, args)]
    env = {**os.environ, "PATH": RELION + os.pathsep + os.environ["PATH"], "OMP_NUM_THREADS": "1"}
    r = subprocess.run(cmd, cwd=d, env=env, capture_output=True, text=True, timeout=280)
    if r.returncode: raise RuntimeError(r.stdout[-1500:] + r.stderr[-1500:])
    return r.stdout


def workdir():
    return tempfile.TemporaryDirectory(prefix="relion-")
