"""投影與反投影是一對伴隨算子：內積檢查。"""
import numpy as np
from scipy.sparse import csr_matrix
from _lab import plt, save, show, value
from _spa import ctf, random_rotations, volume

L = 24; h = L // 2; g = np.arange(L) - h
Z, Y, X = np.meshgrid(g, g, g, indexing="ij"); pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()])

def projection_matrix(R):
    """稀疏矩陣 P (L² × L³)：每個體素沿光束落到影像上，雙線性分給四個像素。"""
    u, v = (R @ pts)[:2] + h
    iu, iv = np.floor(u).astype(int), np.floor(v).astype(int); a, b = u - iu, v - iv
    rows, cols, vals = [], [], []
    for du, dv, w in [(0, 0, (1 - a) * (1 - b)), (1, 0, a * (1 - b)), (0, 1, (1 - a) * b), (1, 1, a * b)]:
        ok = (iu + du >= 0) & (iu + du < L) & (iv + dv >= 0) & (iv + dv < L)
        rows.append(((iv + dv) * L + iu + du)[ok]); cols.append(np.flatnonzero(ok)); vals.append(w[ok])
    return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(L ** 2, L ** 3))

def shift_ctf(img, t, H, adjoint=False):
    """H T_t 或它的伴隨：在 Fourier 空間乘上對角元素，伴隨時取共軛。"""
    f = np.fft.fftfreq(L); D = H * np.exp(-2j * np.pi * (f[None] * t[0] + f[:, None] * t[1]))
    D[h, :] = D[:, h] = 0                                     # Nyquist 列與行不成對，略去以保持影像為實數
    return np.real(np.fft.ifft2(np.fft.fft2(img.reshape(L, L)) * (D.conj() if adjoint else D))).ravel()

rng = np.random.default_rng(1)
R, t, H = random_rotations(1, rng)[0], np.array([1.3, -0.7]), ctf(L, 1.5)
P = projection_matrix(R)
A = lambda v: shift_ctf(P @ v, t, H)                          # A = H T P
At = lambda y: P.T @ shift_ctf(y, t, H, adjoint=True)         # Aᵀ = Pᵀ Tᵀ H
v, y = rng.normal(size=L ** 3), rng.normal(size=L ** 2)
lhs, rhs = A(v) @ y, v @ At(y)
wrong = v @ (P.T @ shift_ctf(y, t, H))                        # 忘了把位移反過來
print(f"P 的非零元素比例 {P.nnz / np.prod(P.shape):.1e}")
print(f"<Av, y> = {lhs:.10f}\n<v, Aᵀy> = {rhs:.10f}\n位移方向忘了反過來：{wrong:.4f}")
# hide
value(nz=P.nnz / np.prod(P.shape), gap=abs(lhs - rhs) / abs(lhs), nnzrow=P.nnz / L ** 3)
V = volume(L, centers=__import__("_spa").CENTERS * .7, widths=__import__("_spa").WIDTHS * .7); p = P @ V.ravel()
one = (P.T @ p).reshape(L, L, L); many = np.zeros(L ** 3)
for Ri in random_rotations(300, rng): Pi = projection_matrix(Ri); many += Pi.T @ (Pi @ V.ravel())
fig, ax = plt.subplots(1, 4, figsize=(9.6, 2.7))
show(ax[0], V[h], "密度圖剖面 $z=0$"); show(ax[1], p.reshape(L, L), "一張投影 $PV$"); show(ax[2], one[h], "一張的反投影 $P^{\\sf T} PV$"); show(ax[3], many.reshape(L, L, L)[h], "300 張反投影相加")
save(fig, "adjoint")
