"""四元數與旋轉向量：雙重覆蓋、合成順序、角距離。"""
import numpy as np
from scipy.spatial.transform import Rotation

def quat_to_matrix(q):
    """q = (w, x, y, z)，單位長度；回傳主動旋轉矩陣。"""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def quat_mul(a, b):
    (w, x, y, z), (W, X, Y, Z) = a, b
    return np.array([w * W - x * X - y * Y - z * Z, w * X + x * W + y * Z - z * Y,
                     w * Y - x * Z + y * W + z * X, w * Z + x * Y - y * X + z * W])

rng = np.random.default_rng(0)
a, b = (u / np.linalg.norm(u) for u in rng.normal(size=(2, 4)))
Ma, Mb = quat_to_matrix(a), quat_to_matrix(b)
print(f"q 與 -q 的矩陣差：{np.abs(Ma - quat_to_matrix(-a)).max():.0e}")
print(f"矩陣乘積 對應 四元數乘積：{np.abs(Ma @ Mb - quat_to_matrix(quat_mul(a, b))).max():.0e}")
print(f"scipy 的順序是 (x, y, z, w)：{np.abs(Ma - Rotation.from_quat([*a[1:], a[0]]).as_matrix()).max():.0e}")
trace = np.degrees(np.arccos((np.trace(Ma.T @ Mb) - 1) / 2)); quat = np.degrees(2 * np.arccos(abs(a @ b)))
print(f"兩個旋轉的夾角：由矩陣的跡 {trace:.4f}°，由四元數內積 {quat:.4f}°")
v = Rotation.from_matrix(Ma).as_rotvec(); t = np.linalg.norm(v); n = v / t
K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
print(f"Rodrigues 公式：{np.abs(np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K - Ma).max():.0e}")
