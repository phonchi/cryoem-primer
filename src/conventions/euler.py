"""Euler 角 ZYZ 與旋轉矩陣：三種寫法是同一個矩陣。"""
import numpy as np
from scipy.spatial.transform import Rotation
from _lab import plt, save, value

def Rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])     # 主動：物體繞 z 逆時針
def Ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])

def relion_matrix(rot, tilt, psi):
    """RELION 的 Euler_angles2matrix：參考座標 → 影像座標。角度為弧度。"""
    ca, cb, cg, sa, sb, sg = np.cos(rot), np.cos(tilt), np.cos(psi), np.sin(rot), np.sin(tilt), np.sin(psi)
    return np.array([[cg * cb * ca - sg * sa, cg * cb * sa + sg * ca, -cg * sb],
                     [-sg * cb * ca - cg * sa, -sg * cb * sa + cg * ca, sg * sb],
                     [sb * ca, sb * sa, cb]])

def matrix_to_euler(A):
    """上式的反函數；tilt 為 0 或 180 度時只有 rot ± psi 有定義，令 rot = 0。"""
    tilt = np.arctan2(np.hypot(A[2, 0], A[2, 1]), A[2, 2])
    if np.sin(tilt) < 1e-8: return 0.0, tilt, np.arctan2(-A[1, 0] * np.sign(A[2, 2]) , A[1, 1])
    return np.arctan2(A[2, 1], A[2, 0]), tilt, np.arctan2(A[1, 2], -A[0, 2])

a = np.radians([30.0, 65.0, -40.0]); A = relion_matrix(*a)
print(np.round(A, 4))
print("(Rz(rot) Ry(tilt) Rz(psi))ᵀ：最大差", f"{np.abs(A - (Rz(a[0]) @ Ry(a[1]) @ Rz(a[2])).T).max():.0e}")
print("scipy 'ZYZ'（大寫，內旋）轉置：最大差", f"{np.abs(A - Rotation.from_euler('ZYZ', a).as_matrix().T).max():.0e}")
print("scipy 'zyz'（小寫，外旋）轉置：最大差", f"{np.abs(A - Rotation.from_euler('zyz', a).as_matrix().T).max():.2f}")
print("觀看方向 = 第三列：", np.round(A[2], 4), "=", np.round([np.sin(a[1]) * np.cos(a[0]), np.sin(a[1]) * np.sin(a[0]), np.cos(a[1])], 4))
print("還原的角度：", np.round(np.degrees(matrix_to_euler(A)), 6))
for t in (0.0, np.pi):
    B = relion_matrix(0.5, t, 0.9); print(f"tilt = {np.degrees(t):.0f}°：還原角度 {np.round(np.degrees(matrix_to_euler(B)), 2)}，矩陣差 {np.abs(relion_matrix(*matrix_to_euler(B)) - B).max():.0e}")
