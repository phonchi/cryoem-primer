"""三種估計子空間的作法：MPCA、(2D)²PCA、向量化 PCA。"""
import numpy as np

def top(S, k):
    return np.linalg.eigh(S)[1][:, ::-1][:, :k]

def two_d_pca(X, p0, q0):
    """(2D)²PCA：列、行各做一次特徵分解，不迭代。"""
    n, p, q = X.shape
    R = X.transpose(1, 0, 2).reshape(p, -1); C = X.reshape(-1, q)
    return top(R @ R.T / n, p0), top(C.T @ C / n, q0)

def mpca(X, p0, q0, iters=100, tol=1e-10):
    """由 (2D)²PCA 出發，交替更新到子空間不動為止。"""
    n, p, q = X.shape
    A, B = two_d_pca(X, p0, q0)
    for _ in range(iters):
        XB = (X @ B).transpose(1, 0, 2).reshape(p, -1); A = top(XB @ XB.T / n, p0)
        AX = (A.T @ X).reshape(-1, q); Bn = top(AX.T @ AX / n, q0)
        done = np.linalg.norm(Bn @ Bn.T - B @ B.T) < tol
        B = Bn
        if done: break
    return A, B
