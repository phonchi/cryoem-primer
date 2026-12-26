"""把粒子寫成 RELION 的檔案並呼叫 relion_reconstruct。"""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
import mrcfile
import numpy as np

RELION = os.environ.get("RELION_BIN") or os.path.dirname(shutil.which("relion_reconstruct") or "")

def euler(R):
    """R = [Rz(rot) Ry(tilt) Rz(psi)]ᵀ 的三個角（度）。"""
    return np.degrees(np.stack([np.arctan2(R[:, 2, 1], R[:, 2, 0]), np.arccos(np.clip(R[:, 2, 2], -1, 1)), np.arctan2(R[:, 1, 2], -R[:, 0, 2])], 1))

def half_maps(y, R, pixel=3.0):
    """奇數張與偶數張各重建一張密度圖（姿態已知、沒有 CTF）。"""
    run = lambda *a, cwd=None: subprocess.run([os.path.join(RELION, a[0]), *a[1:]], cwd=cwd, check=True, capture_output=True, text=True).stdout
    with tempfile.TemporaryDirectory() as t:
        d = Path(t); n, L, _ = y.shape
        with mrcfile.new(d / "p.mrcs") as m:
            m.set_data(y.astype(np.float32)); m.set_image_stack(); m.voxel_size = pixel
        tab = lambda name, cols, rows: f"\ndata_{name}\n\nloop_\n" + "".join(f"_rln{c} #{i+1}\n" for i, c in enumerate(cols)) + "\n".join(rows) + "\n"
        opt = tab("optics", ["OpticsGroup", "OpticsGroupName", "ImagePixelSize", "ImageSize", "ImageDimensionality", "Voltage", "SphericalAberration", "AmplitudeContrast"], [f"1 og1 {pixel} {L} 2 300 2.7 0.1"])
        par = tab("particles", ["ImageName", "OpticsGroup", "AngleRot", "AngleTilt", "AnglePsi", "OriginXAngst", "OriginYAngst", "RandomSubset"],
                  [f"{i+1:06d}@p.mrcs 1 {a:.5f} {b:.5f} {c:.5f} 0 0 {i % 2 + 1}" for i, (a, b, c) in enumerate(euler(R))])
        (d / "p.star").write_text(opt + par); out = []
        for h in ("1", "2"):
            run("relion_reconstruct", "--i", "p.star", "--o", f"h{h}.mrc", "--subset", h, cwd=d)
            with mrcfile.open(d / f"h{h}.mrc", permissive=True) as m: out.append(m.data.astype(float))
        return out, run("relion_reconstruct", "--version").split("version:")[-1].split()[0].strip(",")
