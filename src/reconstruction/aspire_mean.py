"""同一批模擬影像：ASPIRE 的 MeanEstimator 與本章的 CG。"""
from _asp import VERSION
import os
import tempfile
import numpy as np
from aspire.noise import WhiteNoiseAdder
from aspire.operators import RadialCTFFilter
from aspire.reconstruction import MeanEstimator
from aspire.source import Simulation
from aspire.volume import Volume
from _spa import ctf, volume
from _ops import fsc, ft2, molecule, shell_filter, solve
from _lab import value

L, n = 32, 500; V = volume(L, *molecule()); defocus = np.linspace(.8, 2.2, 8)
ctfs = [RadialCTFFilter(voltage=300, defocus=d * 1e4, Cs=2.7, alpha=0.1, B=0.15) for d in defocus]     # B 的單位是 nm²，且沒有除以 4
src = Simulation(L=L, n=n, vols=Volume(V, pixel_size=3.0), unique_filters=ctfs, offsets=0, amplitudes=1,
                 dtype=np.float64, seed=1, noise_adder=WhiteNoiseAdder(var=2e-4))

# 套件：Toeplitz 核、循環預條件、CG 都包在裡面
lam = 3e-5
est = MeanEstimator(src, preconditioner="circulant", checkpoint_iterations=None, checkpoint_prefix=os.path.join(tempfile.gettempdir(), "aspire_mean"), maxiter=60)
U1 = est.estimate(tol=1e-8, regularizer=lam).asnumpy()[0]

# 自己寫的版本：讀出影像、角度與離焦，換成本章的慣例
Y = ft2(src.images[:].asnumpy()) * L                       # ASPIRE 的投影多除了一個 L
R = src.rotations.transpose(0, 2, 1)                       # ASPIRE 的 R 是本章的 Rᵀ
H = np.stack([np.fft.fftshift(ctf(L, d)) for d in defocus])[src.filter_indices]
U2 = solve(Y, R, H, lam * n * L ** 2, iters=60)              # 正則化參數換算：ASPIRE 的正規方程式除了 nL²

T = shell_filter(V, np.ones(16)); U1 = shell_filter(U1, np.ones(16)); err = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
f1, f2, f12 = fsc(U1, V), fsc(U2, V), fsc(U1, U2)
print("ASPIRE", VERSION, f"　影像 SNR {src.projections[:].asnumpy().var() / 2e-4:.2f}")
print(f"相對誤差　ASPIRE {err(U1, T):.3f}　自寫 {err(U2, T):.3f}　兩者之差 {err(U1, U2):.3f}")
print("FSC（殼 4, 8, 12, 14）", *(np.round(f[[4, 8, 12, 14]], 3).tolist() for f in (f1, f2, f12)))
value(version=VERSION, e1=err(U1, T), e2=err(U2, T), d=err(U1, U2), f12=f12[14])
