"""把同一組角度與位移交給 RELION、EMAN2、ASPIRE，看它們各自怎麼解讀。"""
import logging
logging.disable(logging.WARNING)
import subprocess
import tempfile
import numpy as np
import mrcfile
from aspire.utils import Rotation as AspireRotation
from aspire.volume import Volume
from _lab import value
from _spa import project, volume
from scipy.spatial.transform import Rotation

L, (rot, tilt, psi), off = 48, (30.0, 65.0, -40.0), np.array([3.0, -2.0])        # 角度（度）與 xoff、yoff（像素）
A = Rotation.from_euler("ZYZ", (rot, tilt, psi), degrees=True).as_matrix().T      # 結構座標 → 影像座標
corr = lambda a, b: np.corrcoef(a.ravel(), b.ravel())[0, 1]
mine = lambda s: project(A[None], L, shifts=s[None])[0]
with tempfile.TemporaryDirectory() as d:
    def run(*args): return subprocess.run([str(a) for a in args], cwd=d, check=True, capture_output=True, text=True, timeout=90).stdout
    with mrcfile.new(f"{d}/v.mrc") as m: m.set_data(volume(L).astype(np.float32)); m.voxel_size = 3.0
    version = run("relion_project", "--version").split()[2]
    run("relion_project", "--i", "v.mrc", "--o", "p.mrc", "--angpix", 3, "--rot", rot, "--tilt", tilt, "--psi", psi, "--xoff", off[0], "--yoff", off[1])
    run("e2project3d.py", "v.mrc", "--outfile=q.mrc", f"--orientgen=single:az={rot + 90}:alt={tilt}:phi={psi - 90}", "--projector=standard", "--compressbits=0")
    run("e2project3d.py", "v.mrc", "--outfile=w.mrc", f"--orientgen=single:az={rot}:alt={tilt}:phi={psi}", "--projector=standard", "--compressbits=0")
    p, q, w = (mrcfile.read(f"{d}/{f}.mrc").squeeze() for f in "pqw")
zero = np.zeros(2); Ra = AspireRotation.from_euler(np.radians([(rot, tilt, psi)])).matrices
a = Volume(volume(L)).project(Ra).shift(off[None]).asnumpy()[0]
print(f"RELION {version}：位移取 -offset，相關 {corr(p, mine(-off)):.4f}；取 +offset，相關 {corr(p, mine(off)):.4f}")
print(f"EMAN2：az, alt, phi = rot+90, tilt, psi-90，相關 {corr(q, mine(zero)):.4f}；直接填 rot, tilt, psi，相關 {corr(w, mine(zero)):.4f}")
print(f"ASPIRE：矩陣與 Aᵀ 最大差 {np.abs(Ra[0] - A.T).max():.0e}；shift(offset) 之後取 -offset，相關 {corr(a, mine(-off)):.4f}")
# hide
value(relion=corr(p, mine(-off)), bad=corr(p, mine(off)), eman=corr(q, mine(zero)), ebad=corr(w, mine(zero)))
