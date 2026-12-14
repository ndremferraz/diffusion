import numpy as np


def matrix_sqrt(A):
    """Matrix square root of a symmetric PSD matrix."""
    eigenvalues, eigenvectors = np.linalg.eigh(A)

    eigenvalues = np.clip(eigenvalues, 0, None)

    return (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T


def calculate_fid(X_r, X_g):

    mu_r = np.mean(X_r, axis=0)
    mu_g = np.mean(X_g, axis=0)

    cov_r = np.cov(X_r, rowvar=False)
    cov_g = np.cov(X_g, rowvar=False)

    mean_term = np.sum((mu_r - mu_g) ** 2)

    sqrt_r = matrix_sqrt(cov_r)

    A = sqrt_r @ cov_g @ sqrt_r
    A = (A + A.T) / 2  

    cov_term = np.trace(
        cov_r + cov_g - 2 * matrix_sqrt(A)
    )

    return max(0.0, mean_term + cov_term)
