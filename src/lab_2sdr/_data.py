"""用 ASPIRE 產生分群測試用的粒子影像。"""
import logging; logging.disable()
import numpy as np
from aspire.noise import WhiteNoiseAdder
from aspire.operators import RadialCTFFilter
from aspire.source import Simulation
from aspire.volume import AsymmetricVolume

def particles(n=1000, L=64, views=30, snr=0.06, seed=0, use_ctf=True, spin=False):
    """views 個觀看方向各重複多次，乘上 CTF 再加白雜訊。回傳 含雜訊影像、乾淨影像、方向標籤（單位取 σ = 1）。"""
    rng = np.random.default_rng(seed)
    vol = AsymmetricVolume(L=L, C=1, K=64, seed=7, pixel_size=4.0, dtype=np.float32).generate()
    ang = np.stack([rng.uniform(0, 2 * np.pi, views), np.arccos(rng.uniform(-1, 1, views)), rng.uniform(0, 2 * np.pi, views)], 1)
    lab = rng.integers(0, views, n); angles = ang[lab].astype(np.float32)
    if spin: angles[:, 2] += rng.uniform(0, 2 * np.pi, n)
    filt = [RadialCTFFilter(voltage=300, defocus=d, Cs=2.0, alpha=0.07) for d in np.linspace(2.1e4, 3.5e4, 7)] if use_ctf else None
    kw = dict(n=n, vols=vol, offsets=0, amplitudes=1, angles=angles, unique_filters=filt, seed=seed, dtype=np.float32)
    clean = Simulation(**kw).clean_images[:].asnumpy()
    s2 = float(clean.var() / snr)
    noisy = Simulation(**kw, noise_adder=WhiteNoiseAdder(var=s2, seed=seed)).images[:].asnumpy()
    return noisy.astype(float) / s2 ** .5, clean.astype(float) / s2 ** .5, lab
