"""用 ASPIRE 產生三種狀態的小密度圖與投影。"""
import logging; logging.disable()
import numpy as np
from aspire.utils import Rotation
from aspire.volume import AsymmetricVolume, Volume

def states(D):
    """主體相同；狀態 1 多一個小塊，狀態 2 多兩個，模仿配體的有無。"""
    body = AsymmetricVolume(L=D, C=1, K=24, seed=4, dtype=np.float64).generate().asnumpy()[0]
    g = (np.arange(D) - (D - 1) / 2) / (D / 2); Z, Y, X = np.meshgrid(g, g, g, indexing="ij")
    blob = lambda c, w: np.exp(-((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) / (2 * w ** 2))
    body = body / body.max(); a, b = blob((.38, .2, -.25), .16), blob((-.3, -.38, .2), .16)
    return np.stack([body, body + .7 * a, body + .7 * a + .7 * b]) * (X ** 2 + Y ** 2 + Z ** 2 <= 1)

def projector(D, V, seed=0):
    """把 ASPIRE 的投影寫成矩陣：逐一投影每個體素的單位脈衝。回傳 (V, D², D³)。"""
    rots = Rotation.generate_random_rotations(V, seed=seed, dtype=np.float32).matrices
    g = (np.arange(D) - (D - 1) / 2) / (D / 2); ball = np.flatnonzero(sum(np.meshgrid(g ** 2, g ** 2, g ** 2)).ravel() <= 1)
    A = np.zeros((V, D * D, D ** 3), np.float32); E = np.eye(D ** 3, dtype=np.float32)[ball].reshape(-1, D, D, D)
    for v in range(V):                                                 # 球外的體素不用
        A[v][:, ball] = Volume(E).project(np.repeat(rots[v][None], len(E), 0)).asnumpy().reshape(len(E), -1).T
    return A
