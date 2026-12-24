"""對面看過去的投影，是原投影的鏡像。"""
import numpy as np
from scipy.spatial.transform import Rotation
from _spa import project

L = 49
A = lambda rot, tilt, psi: Rotation.from_euler("ZYZ", [rot, tilt, psi], degrees=True).as_matrix().T[None]
p = project(A(30, 65, -40), L)[0]; q = project(A(30 + 180, 180 - 65, 40), L)[0]
flip = {"左右翻轉": p[:, ::-1], "上下翻轉": p[::-1], "轉 180 度": p[::-1, ::-1]}
for k, v in flip.items(): print(f"(180+rot, 180-tilt, -psi) 的投影 與 原投影{k}：最大差 {np.abs(q - v).max():.1e}")
