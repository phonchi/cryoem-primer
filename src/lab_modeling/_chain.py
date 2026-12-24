"""lab_modeling 共用：理想螺旋主鏈、電子散射密度圖與候選機率圖。"""
import gemmi
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

# 理想 alpha 螺旋（每殘基 100 度、上升 1.5 Å）的柱座標：半徑、相位（度）、高度
ATOMS = {"N": ("N", 1.55, -27.0, -0.90), "CA": ("C", 2.29, 0.0, 0.0), "C": ("C", 1.67, 26.5, 1.12)}


def helix(n, origin=(0, 0, 0), tilt=0.0, phase=0.0):
    """回傳 {原子名: (n,3) 座標}。"""
    out, c, s = {}, np.cos(tilt), np.sin(tilt)
    Rt = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    k = np.arange(n) - (n - 1) / 2
    for nm, (_, r, a, z) in ATOMS.items():
        t = np.deg2rad(100 * k + a + phase)
        out[nm] = np.stack([r * np.cos(t), r * np.sin(t), 1.5 * k + z], 1) @ Rt.T + origin
    return out


def two_helices(n=16, size=48.0):
    c = size / 2
    A, B = helix(n, (c - 5, c, c), .15), helix(n, (c + 5, c + 1, c), -.2, 40)
    return {k: np.concatenate([A[k], B[k]]) for k in A}


def gemmi_map(atoms, size, step, B):
    """gemmi 的電子散射因子密度圖，B 因子控制模糊程度。"""
    m = gemmi.Model("1"); ch = gemmi.Chain("A")
    for i in range(len(next(iter(atoms.values())))):
        r = gemmi.Residue(); r.name, r.seqid = "GLY", gemmi.SeqId(i + 1, " ")
        for nm, xyz in atoms.items():
            a = gemmi.Atom(); a.name, a.element = nm, gemmi.Element(ATOMS[nm][0])
            a.pos, a.b_iso, a.occ = gemmi.Position(*map(float, xyz[i])), float(B), 1.0
            r.add_atom(a)
        ch.add_residue(r)
    m.add_chain(ch)
    d = gemmi.DensityCalculatorE()
    n = int(round(size / step))
    d.grid.set_size(n, n, n); d.grid.set_unit_cell(gemmi.UnitCell(size, size, size, 90, 90, 90))
    d.grid.spacegroup = gemmi.SpaceGroup("P 1")
    d.add_model_density_to_grid(m)
    return np.array(d.grid, copy=True)                          # 索引順序 [x, y, z]


def gauss_map(xyz, size, step, sigma, amp=1.0):
    """每個原子一顆高斯球。"""
    g = np.arange(int(round(size / step))) * step
    V = np.zeros((g.size,) * 3)
    for p in xyz:
        e = [np.exp(-(g - q) ** 2 / (2 * sigma ** 2)) for q in p]
        V += amp * e[0][:, None, None] * e[1][None, :, None] * e[2][None, None, :]
    return V


def sample(V, xyz, step):
    return map_coordinates(V, (np.asarray(xyz) / step).reshape(-1, 3).T, order=1)
