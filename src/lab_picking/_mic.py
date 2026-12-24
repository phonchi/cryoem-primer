"""lab_picking 共用：用 ASPIRE 產生小型顯微照片與粒子遮罩。"""
import logging
import numpy as np
from aspire.noise import WhiteNoiseAdder
from aspire.source import MicrographSimulation
from aspire.utils import Rotation
from aspire.volume import Volume
from _spa import volume

logging.getLogger("aspire").setLevel(logging.ERROR)
logging.disable(logging.INFO)
L, SIZE, PIX = 32, 256, 8.0


def micrographs(n, snr, seed, per=16, dist=26):
    """回傳 (含雜訊, 乾淨, 中心 row/col, 每顆粒子的乾淨投影)。snr 以粒子小圖的變異數定義。"""
    vol = Volume(volume(L).astype(np.float32), pixel_size=PIX)
    s2 = float(np.var(vol.project(Rotation.generate_random_rotations(50, seed=1)).asnumpy())) / snr
    src = MicrographSimulation(vol, micrograph_size=SIZE, micrograph_count=n, particles_per_micrograph=per,
                               interparticle_distance=dist, seed=seed, noise_adder=WhiteNoiseAdder(var=s2, seed=seed),
                               particle_amplitudes=np.ones(n * per, np.float32))
    clean = src.clean_images[:].asnumpy()
    noisy = src.images[:].asnumpy()
    cen = np.array(src.centers).reshape(n, per, 2)
    return noisy, clean, cen, src
