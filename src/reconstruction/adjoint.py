"""檢查算子：投影對不對、伴隨對不對、A*A 是不是卷積。"""
import numpy as np
from _spa import random_rotations, volume
from _ops import A, At, apply, disc, ft2, images, molecule, toeplitz
from _lab import value

rng = np.random.default_rng(0)
L = 32; mol = molecule(); V = volume(L, *mol); R = random_rotations(40, rng); m = disc(L)

AV = A(V, R)                                              # 由離散密度圖切片
Y = ft2(images(R, L, mol))                                # 由閉式投影做二維 FFT
e1 = np.linalg.norm((AV - Y) * m) / np.linalg.norm(Y * m)

U = rng.normal(size=V.shape); Z = rng.normal(size=Y.shape) + 1j * rng.normal(size=Y.shape)
lhs, rhs = np.vdot(Z, A(U, R)).real, np.vdot(At(Z, R), U)  # <Z, A U> 與 <A* Z, U>

W = np.repeat(m[None], len(R), 0)
direct = At(W * A(U, R), R)
conv = apply(toeplitz(W, R), U)
e3 = np.linalg.norm(direct - conv) / np.linalg.norm(direct)
print(f"切片定理：A V 與投影影像的相對差　　　　　{e1:.1e}")
print(f"伴隨：|<Z,AU> - <A*Z,U>| / |<Z,AU>|　　　{abs(lhs - rhs) / abs(lhs):.1e}")
print(f"Toeplitz：A*WA U 與「補零 FFT 卷積」的差　{e3:.1e}")
value(slice=e1, adj=abs(lhs - rhs) / abs(lhs), toep=e3)
