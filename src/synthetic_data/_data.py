"""用 ASPIRE 產生整批合成資料：兩種構形、空框、聚集體、CTF、位移、有色雜訊。"""
from _asp import VERSION                                                    # 安靜地載入 ASPIRE
import numpy as np
from aspire.noise import CustomNoiseAdder
from aspire.operators import FunctionFilter, RadialCTFFilter
from aspire.source import Simulation
from aspire.volume import Volume
from scipy.spatial.transform import Rotation
from _ops import molecule
from _spa import ctf, volume

L, PIX = 40, 3.5
DEFOCUS = np.linspace(1.0, 2.6, 8)                                          # µm

def noise_power(k, L=L):
    """有色雜訊的功率：低頻高、高頻平。k 以殼層編號為單位。"""
    return 0.35 + 3.0 / (1 + (k / 4.0) ** 2)

def structures(L=L):
    """構形 A、B 只差一條手臂的角度；另外兩個是空框與聚集體。"""
    c, w, a = molecule(48, 1.0, 9.5); u = np.linspace(0, 1, 16); arm = np.stack([6 + 10 * u, 1.6 * np.cos(9 * u), 3 + 1.6 * np.sin(9 * u)], 1)
    hinge = np.array([6.0, 0, 3]); bent = Rotation.from_euler("y", 50, degrees=True).apply(arm - hinge) + hinge
    vol = lambda m: volume(L, np.vstack([c, m]), np.full(64, 1.0), np.r_[a, np.ones(16)])
    r = np.random.default_rng(1); blob = volume(L, r.normal(size=(5, 3)) * [7, 7, 7], r.uniform(3, 5, 5), np.full(5, .08))
    return np.stack([vol(arm), vol(bent), np.zeros((L,) * 3), blob])

def make(n=1500, snr=0.3, seed=0, mix=(.52, .33, .08, .07), shift=1.5, color=True, vols=None):
    """回傳影像 y 與全部真值。姿態與 CTF 都換成本站的慣例。"""
    rng = np.random.default_rng(seed); V = structures() if vols is None else vols; z = rng.choice(len(mix), n, p=mix); f = rng.integers(0, len(DEFOCUS), n)
    off = rng.normal(scale=shift, size=(n, 2)).round(2)
    filt = [RadialCTFFilter(voltage=300, defocus=d * 1e4, Cs=2.7, alpha=0.1, B=0.15) for d in DEFOCUS]
    kw = dict(L=L, n=n, vols=Volume(V.astype(np.float32), pixel_size=PIX), states=z + 1, unique_filters=filt, filter_indices=f, offsets=off, amplitudes=1.0, seed=seed, dtype=np.float32)
    clean = Simulation(**kw).images[:].asnumpy(); s0 = clean[z < 2].var() / snr     # 只用真正的粒子定義訊雜比
    p = lambda k: noise_power(k) if color else np.ones_like(k); K = np.fft.fftfreq(L) * L; kk = np.hypot(*np.meshgrid(K, K)); c = s0 / p(kk).mean()
    src = Simulation(**kw, noise_adder=CustomNoiseAdder(FunctionFilter(lambda x, y: c * p(np.hypot(x, y) * L / (2 * np.pi))), seed=seed + 99))
    H = np.stack([np.fft.fftshift(ctf(L, d, pixel=PIX)) for d in DEFOCUS])[f]
    sc = 1 / np.sqrt(s0); return dict(y=src.images[:].asnumpy() * sc, clean=clean * sc, V=V * sc / L, z=z, R=src.rotations.transpose(0, 2, 1).astype(float), t=-off, df=DEFOCUS[f], H=H, psd=lambda k: p(k) / p(kk).mean(), src=src, version=VERSION)
