"""
Cellular Sheaf Signal Processing (SFT), Bandlimited Sampling & Pade (1,1) Rational Norm.

Proprietary and confidential (Blake Jones). Technical notes are kept privately.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SheafFourierSpectrum:
    """Spectral decomposition of a cellular sheaf 0-cochain x in C^0(G; F)."""

    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    spectral_coeffs: np.ndarray
    low_freq_energy_ratio: float
    dirichlet_energy: float
    paley_wiener_bandwidth: float


def sheaf_fourier_transform(
    sheaf_laplacian: np.ndarray,
    x: np.ndarray,
    low_freq_cutoff: int = 3,
) -> SheafFourierSpectrum:
    """
    Compute the Sheaf Fourier Transform (SFT) x_hat = V^T x on C^0(G; F).

    Projects multi-stalk states onto the harmonic and non-harmonic eigenbasis of L_F.
    """
    l_mat = np.asarray(sheaf_laplacian, dtype=np.float64)
    sig = np.asarray(x, dtype=np.float64).ravel()
    if l_mat.shape[0] != l_mat.shape[1] or l_mat.shape[0] != sig.shape[0]:
        raise ValueError("sheaf_laplacian and x dimensions must match")
    vals, vecs = np.linalg.eigh(0.5 * (l_mat + l_mat.T))
    vals = np.maximum(vals, 0.0)
    for k in range(vecs.shape[1]):
        idx = int(np.argmax(np.abs(vecs[:, k])))
        if vecs[idx, k] < 0.0:
            vecs[:, k] = -vecs[:, k]
    coeffs = vecs.T @ sig
    tot_e = float(np.sum(coeffs * coeffs))
    cut = max(1, min(int(low_freq_cutoff), len(vals)))
    low_e = float(np.sum(coeffs[:cut] * coeffs[:cut]))
    dirichlet = float(0.5 * np.sum(vals * (coeffs * coeffs)))
    active = np.where(np.abs(coeffs) > 1e-6 * max(np.max(np.abs(coeffs)), 1e-12))[0]
    bw = float(vals[active[-1]]) if len(active) > 0 else 0.0
    return SheafFourierSpectrum(
        eigenvalues=vals,
        eigenvectors=vecs,
        spectral_coeffs=coeffs,
        low_freq_energy_ratio=(low_e / tot_e if tot_e > 1e-15 else 1.0),
        dirichlet_energy=dirichlet,
        paley_wiener_bandwidth=bw,
    )


def polynomial_sheaf_filter(
    sheaf_laplacian: np.ndarray,
    x: np.ndarray,
    poly_coeffs: np.ndarray | list[float],
) -> np.ndarray:
    """
    Evaluate a shift-invariant polynomial sheaf filter H(L_F) x = sum_k h_k L_F^k x.

    Executes purely via local 1-hop sheaf diffusion steps without eigendecomposition.
    """
    l_mat = np.asarray(sheaf_laplacian, dtype=np.float64)
    sig = np.asarray(x, dtype=np.float64).ravel()
    h = np.asarray(poly_coeffs, dtype=np.float64).ravel()
    if len(h) == 0:
        return np.zeros_like(sig)
    out = h[0] * sig
    curr = sig.copy()
    for k in range(1, len(h)):
        curr = l_mat @ curr
        out = out + h[k] * curr
    return out


def greedy_sheaf_sampling_set(
    sheaf_laplacian: np.ndarray,
    bandwidth_k: int,
    budget: int | None = None,
) -> tuple[np.ndarray, float]:
    """
    Select optimal sampling coordinates S subseteq V for PW_omega(F) bandlimited signals.

    Maximizes the smallest singular value sigma_min(Psi_S U_K) via greedy column/row pivoting.
    """
    l_mat = np.asarray(sheaf_laplacian, dtype=np.float64)
    n = l_mat.shape[0]
    k_dim = max(1, min(int(bandwidth_k), n))
    m_budget = max(k_dim, min(int(budget) if budget is not None else k_dim, n))
    _, vecs = np.linalg.eigh(0.5 * (l_mat + l_mat.T))
    u_k = vecs[:, :k_dim]
    selected: list[int] = []
    remaining = set(range(n))
    proj = u_k.copy()
    for _ in range(m_budget):
        row_norms = np.sum(proj * proj, axis=1)
        for idx in selected:
            row_norms[idx] = -1.0
        best = int(np.argmax(row_norms))
        selected.append(best)
        remaining.discard(best)
        v_row = proj[best, :].copy()
        nrm = float(np.linalg.norm(v_row))
        if nrm > 1e-12:
            v_unit = v_row / nrm
            proj = proj - np.outer(proj @ v_unit, v_unit)
    sel_arr = np.asarray(selected, dtype=np.int64)
    sub_mat = u_k[sel_arr, :]
    svals = np.linalg.svd(sub_mat, compute_uv=False)
    sigma_min = float(svals[-1]) if len(svals) > 0 else 0.0
    return sel_arr, sigma_min


def recover_bandlimited_sheaf_signal(
    sheaf_laplacian: np.ndarray,
    sample_indices: np.ndarray,
    observed_values: np.ndarray,
    bandwidth_k: int,
    ridge: float = 1e-9,
) -> np.ndarray:
    """
    Reconstruct global 0-cochain x in PW_omega(F) from sparse stalk observations on S.

    Uses pseudo-inverse projection x_rec = U_K (Psi_S U_K)^+ y_S.
    """
    l_mat = np.asarray(sheaf_laplacian, dtype=np.float64)
    idx = np.asarray(sample_indices, dtype=np.int64).ravel()
    y_obs = np.asarray(observed_values, dtype=np.float64).ravel()
    if len(idx) != len(y_obs):
        raise ValueError("sample_indices and observed_values must have equal length")
    k_dim = max(1, min(int(bandwidth_k), l_mat.shape[0]))
    _, vecs = np.linalg.eigh(0.5 * (l_mat + l_mat.T))
    u_k = vecs[:, :k_dim]
    u_s = u_k[idx, :]
    gram = u_s.T @ u_s + float(ridge) * np.eye(k_dim, dtype=np.float64)
    c_hat = np.linalg.solve(gram, u_s.T @ y_obs)
    return u_k @ c_hat


def pade_rms_norm(
    x: np.ndarray,
    f_rms: float = 1.0,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Hardware-independent Pade (1,1) rational RMS linearizer (LayerNorm-free).

    Computes inv_rms_Pade(y) = (3 + y) / (f_rms * (1 + 3*y)) where y = mean(x^2) / f_rms^2.
    """
    arr = np.asarray(x, dtype=np.float64)
    f_val = max(float(f_rms), eps)
    mean_sq = np.mean(arr * arr, axis=-1, keepdims=True)
    y = np.clip(mean_sq / (f_val * f_val), eps, 1e6)
    inv_rms = (3.0 + y) / (f_val * (1.0 + 3.0 * y))
    return arr * inv_rms, np.squeeze(inv_rms, axis=-1) if arr.ndim > 1 else inv_rms


def spectral_sheaf_rational_step(
    sheaf_laplacian: np.ndarray,
    x: np.ndarray,
    step_eta: float = 0.15,
    f_rms: float = 1.0,
) -> np.ndarray:
    """
    Single deterministic LayerNorm-free Spectral-Sheaf diffusion + Pade (1,1) rational step.
    """
    l_mat = np.asarray(sheaf_laplacian, dtype=np.float64)
    sig = np.asarray(x, dtype=np.float64).ravel()
    diffused = sig - float(step_eta) * (l_mat @ sig)
    normed, _ = pade_rms_norm(diffused, f_rms=f_rms)
    return normed


def build_sheaf_laplacian(
    num_nodes: int,
    edges: list[tuple[int, int]],
    restrictions: dict[tuple[int, int], tuple[float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Construct the cellular sheaf coboundary delta_0 and Laplacian L_F = delta_0^T delta_0.
    """
    if num_nodes <= 0:
        raise ValueError("num_nodes must be positive")
    m = len(edges)
    d0 = np.zeros((m, num_nodes), dtype=np.float64)
    for e_idx, (u, v) in enumerate(edges):
        fu, fv = (1.0, 1.0) if restrictions is None else restrictions.get((u, v), (1.0, 1.0))
        d0[e_idx, int(u)] = float(fu)
        d0[e_idx, int(v)] = -float(fv)
    return d0, d0.T @ d0
