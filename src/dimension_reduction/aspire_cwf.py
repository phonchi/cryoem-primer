"""用 ASPIRE 做 steerable PCA 加共變異數 Wiener 濾波。"""
import logging
import numpy as np
logging.disable(logging.WARNING)
import aspire
from aspire.basis import FFBBasis2D
from aspire.covariance import BatchedRotCov2D
from aspire.noise import WhiteNoiseAdder
from aspire.operators import RadialCTFFilter
from aspire.source import Simulation
from aspire.volume import Volume
from _lab import plt, save, show, value
from _spa import volume

L, n = 32, 2000
vol = Volume(volume(L).astype(np.float32), pixel_size=5.0)
ctfs = [RadialCTFFilter(voltage=200, defocus=u, Cs=2.0, alpha=0.1) for u in np.linspace(1.5e4, 2.5e4, 7)]
make = lambda noise: Simulation(L=L, n=n, vols=vol, unique_filters=ctfs, offsets=0.0, amplitudes=1.0,
                                noise_adder=noise, seed=0, dtype=np.float32)
probe = make(None)
s2 = float(np.var(probe.images[:200].asnumpy())) / 0.2                      # 加入 CTF 之後 SNR = 0.2
src = make(WhiteNoiseAdder(var=s2))
clean = src.projections[:].asnumpy()                                        # 沒有 CTF、沒有雜訊的真值

basis = FFBBasis2D((L, L), dtype=np.float32)                                # 繞圓轉的 Fourier–Bessel 基底
cov = BatchedRotCov2D(src, basis, batch_size=500)
mean = cov.get_mean()
coef = basis.evaluate_t(src.images[:])
ctf_idx, ctf_basis = src.filter_indices, [basis.filter_to_basis_mat(f, pixel_size=5.0) for f in src.unique_filters]
X0 = clean - clean.mean(0)
est = {}
for name, opt in (("不收縮", {"shrinker": None}), ("Frobenius 收縮", {"shrinker": "frobenius_norm"})):
    C = cov.get_covar(noise_var=s2, mean_coef=mean, covar_est_opt=opt)       # 共軛梯度解每個角頻率區塊
    x = cov.get_cwf_coefs(coef, ctf_basis, ctf_idx, mean_coef=mean, covar_coef=C, noise_var=s2)
    est[name] = basis.evaluate(x).asnumpy()
    print(f"{name}：相對誤差 {np.mean((est[name] - clean) ** 2) / np.mean(X0 ** 2):.3f}")
    value(**{("raw", "shr")[len(est) - 1]: np.mean((est[name] - clean) ** 2) / np.mean(X0 ** 2)})
sizes = [b.shape[0] for b in C]
print(f"ASPIRE {aspire.__version__}：{basis.count} 個基底係數拆成 {len(sizes)} 塊，最大一塊 {max(sizes)} × {max(sizes)}")
value(count=basis.count, blocks=len(sizes), big=max(sizes))
# hide
fig, ax = plt.subplots(3, 4, figsize=(7.6, 5.6)); raw = src.images[:3].asnumpy()
for r in range(3):
    for a, (t, im) in zip(ax[r], [("乾淨影像", clean), ("觀測（含 CTF）", raw)] + list(est.items())):
        show(a, im[r], t if r == 0 else "")
save(fig, "aspire_cwf")
