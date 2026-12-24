"""教學用的小模型：投影影像 → PCA 特徵 → 兩層感知器。"""
import warnings
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
from _spa import project, CENTERS, WIDTHS
from _rep import quat_to_R, random_quat

C24, W24 = CENTERS * .8, WIDTHS * .8                             # 縮進 24×24 的影像


def data(n, snr, rng, sigma=None):
    q = random_quat(n, rng); R = quat_to_R(q)
    x = project(R, 24, centers=C24, widths=W24)
    sigma = sigma or np.sqrt(x.var() / snr)
    return q, R, (x + rng.normal(scale=sigma, size=x.shape)).reshape(n, -1), sigma


def features(X, k=40):
    pca = PCA(k, svd_solver="randomized", random_state=0).fit(X)
    s = pca.transform(X[:2000]).std()
    return lambda Y: pca.transform(Y) / s


def fit(F, Y, seed=0, epochs=20):
    m, s = Y.mean(0), Y.std()
    net = MLPRegressor(hidden_layer_sizes=(256, 256), batch_size=256, max_iter=epochs, learning_rate_init=2e-3, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                          # 固定跑 20 輪，不等收斂
        net.fit(F.astype("f4"), ((Y - m) / s).astype("f4"))
    return lambda G: net.predict(G.astype("f4")) * s + m
