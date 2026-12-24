"""用 ASPIRE 的 Simulation 產生已對齊的多類別粒子影像。"""
import logging
import numpy as np
logging.disable(logging.CRITICAL)
from aspire.noise import WhiteNoiseAdder
from aspire.operators import RadialCTFFilter
from aspire.source import Simulation
from aspire.utils import Rotation
from aspire.volume import AsymmetricVolume


def views(K, sizes, snr, L=48, seed=0, turn=None):
    """K 個方向，第 k 類有 sizes[k] 張。turn：每張額外的平面內旋轉（弧度）。回傳影像、類別、雜訊標準差。"""
    vol = AsymmetricVolume(L=L, C=1, K=24, seed=seed, dtype=np.float32).generate()
    ang = Rotation.generate_random_rotations(K, seed=seed, dtype=np.float32).angles
    z = np.repeat(np.arange(K), sizes); a = ang[z].copy()
    if turn is not None:
        a[:, 2] += turn.astype(np.float32)
    kw = dict(n=len(z), vols=vol, angles=a, offsets=0, amplitudes=1, pixel_size=4.0, states=np.ones(len(z), int), seed=seed,
              unique_filters=[RadialCTFFilter(voltage=300, defocus=20000, Cs=2.0, alpha=0.07)], dtype=np.float32)
    clean = Simulation(**kw).images[:].asnumpy()
    var = clean.var() / snr
    noisy = Simulation(noise_adder=WhiteNoiseAdder(var=var, seed=seed), **kw).images[:].asnumpy()
    return noisy, clean, z, np.sqrt(var)


def mpca_scores(Y, p0, r, iters=8):
    """先做 p0×p0 的 MPCA，再用 PCA 降到 r 維；回傳係數。"""
    X = Y - Y.mean(0); B = np.linalg.eigh(np.einsum("nij,nik->jk", X, X))[1][:, -p0:]
    for _ in range(iters):
        XB = X @ B; A = np.linalg.eigh(np.einsum("nij,nkj->ik", XB, XB))[1][:, -p0:]
        AX = A.T @ X; B = np.linalg.eigh(np.einsum("nij,nik->jk", AX, AX))[1][:, -p0:]
    U, s, _ = np.linalg.svd((A.T @ X @ B).reshape(len(X), -1), full_matrices=False)
    return U[:, :r] * s[:r]
