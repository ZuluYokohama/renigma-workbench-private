"""
Python ctypes SDK & Regularized MAXVAR-GCCA + ParaphraseShield Calibrator for:
  1. OrbitLock v6.0 (Zero-Heap C11 Cislunar Prime D2P2 Propagator & SR-UKF Angles-Only OD)
  2. VeriSeam Gate v3.0 (Paraphrase-Hardened Multi-LLM Assurance Gate)
"""
from __future__ import annotations

import ctypes
from pathlib import Path
import numpy as np

ORBITLOCK_MAX_SENSORS = 4
ORBITLOCK_STATE_DIM = 6
VERISEAM_MAX_MODELS = 8
VERISEAM_MAX_FIBERS = 8
VERISEAM_STALK_DIM = 24
VERISEAM_EVID_DIM = 8

ORBITLOCK_FLAG_LUNAR_KS_MODE  = 1 << 0
ORBITLOCK_FLAG_EARTH_KS_MODE  = 1 << 1
ORBITLOCK_FLAG_GLINT_REJECTED = 1 << 2
ORBITLOCK_FLAG_CLONE_MERGED   = 1 << 3
ORBITLOCK_FLAG_MANEUVER_DET   = 1 << 4
ORBITLOCK_FLAG_SHADOW_UMBRA   = 1 << 5

VERISEAM_APPROVED_CONVERGED      = 0
VERISEAM_HOLD_SHARED_DOC_ECHO    = 1
VERISEAM_HOLD_PARAPHRASE_POISON  = 2
VERISEAM_HOLD_AUTHORITY_CONFLICT = 3
VERISEAM_HOLD_SYMMETRIC_TIE      = 4


class OrbitLockEnv(ctypes.Structure):
    _fields_ = [
        ("mu_earth", ctypes.c_double),
        ("mu_moon", ctypes.c_double),
        ("mu_sun", ctypes.c_double),
        ("r_earth_eq", ctypes.c_double),
        ("r_moon_eq", ctypes.c_double),
        ("j2_earth", ctypes.c_double),
        ("cr_area_over_m", ctypes.c_double),
        ("moon_sma_km", ctypes.c_double),
        ("moon_omega", ctypes.c_double),
        ("sun_dist_km", ctypes.c_double),
        ("sun_omega", ctypes.c_double),
        ("enable_j2", ctypes.c_uint32),
        ("enable_sun", ctypes.c_uint32),
        ("enable_srp", ctypes.c_uint32),
        ("pad0", ctypes.c_uint32),
    ]


class OrbitLockOpticalObs(ctypes.Structure):
    _fields_ = [
        ("obs_pos_bary_km", ctypes.c_double * 3),
        ("ra_rad", ctypes.c_double),
        ("dec_rad", ctypes.c_double),
        ("sigma_angle_rad", ctypes.c_double),
        ("provenance_mask", ctypes.c_uint64),
        ("valid", ctypes.c_uint32),
        ("sensor_id", ctypes.c_uint32),
    ]


class OrbitLockOdReceipt(ctypes.Structure):
    _fields_ = [
        ("status_flags", ctypes.c_uint32),
        ("independent_sensors_used", ctypes.c_uint32),
        ("glint_outliers_rejected", ctypes.c_uint32),
        ("ks_steps_taken", ctypes.c_uint32),
        ("est_pos_km", ctypes.c_double * 3),
        ("est_vel_kms", ctypes.c_double * 3),
        ("pos_3d_sigma_km", ctypes.c_double),
        ("max_nis", ctypes.c_double),
        ("prev_receipt_hash", ctypes.c_uint64),
        ("receipt_hash", ctypes.c_uint64),
    ]


class OrbitLockCtx(ctypes.Structure):
    _fields_ = [
        ("env", OrbitLockEnv),
        ("t_sec", ctypes.c_double),
        ("x_est", ctypes.c_double * 6),
        ("S_chol", (ctypes.c_double * 6) * 6),
        ("q_pos_km", ctypes.c_double),
        ("q_vel_kms", ctypes.c_double),
        ("chain_hash", ctypes.c_uint64),
        ("step_counter", ctypes.c_uint32),
        ("consecutive_maneuver_hits", ctypes.c_uint32),
    ]


class VeriSeamModelPkt(ctypes.Structure):
    _fields_ = [
        ("stalk", ctypes.c_double * VERISEAM_STALK_DIM),
        ("evid_sig", ctypes.c_double * VERISEAM_EVID_DIM),
        ("s_uu_diag", ctypes.c_double * VERISEAM_STALK_DIM),
        ("doc_lineage_mask", ctypes.c_uint64),
        ("authority_tier", ctypes.c_uint32),
        ("model_id", ctypes.c_uint32),
    ]


class VeriSeamCfg(ctypes.Structure):
    _fields_ = [
        ("n_fibers", ctypes.c_uint32),
        ("enable_paraphrase_gate", ctypes.c_uint32),
        ("enable_authority_gate", ctypes.c_uint32),
        ("ks_steps", ctypes.c_uint32),
        ("coboundary_eps", ctypes.c_double),
        ("conflict_min_sep", ctypes.c_double),
        ("dominance_min_gap", ctypes.c_double),
        ("paraphrase_cos_thresh", ctypes.c_double),
    ]


class VeriSeamReceipt(ctypes.Structure):
    _fields_ = [
        ("decision_code", ctypes.c_uint32),
        ("held_for_human", ctypes.c_uint32),
        ("raw_unique_doc_roots", ctypes.c_uint32),
        ("paraphrase_clones_collapsed", ctypes.c_uint32),
        ("effective_total_witnesses", ctypes.c_double),
        ("winning_mode_witnesses", ctypes.c_double),
        ("runner_up_witnesses", ctypes.c_double),
        ("dominance_gap", ctypes.c_double),
        ("mode_separation", ctypes.c_double),
        ("paraphrase_template_coherence", ctypes.c_double),
        ("julia_q24_boundary_density", ctypes.c_double),
        ("consensus_stalk", ctypes.c_double * VERISEAM_STALK_DIM),
        ("model_delta", (ctypes.c_double * VERISEAM_STALK_DIM) * VERISEAM_MAX_MODELS),
        ("prev_receipt_hash", ctypes.c_uint64),
        ("receipt_hash", ctypes.c_uint64),
    ]


class VeriSeamCtx(ctypes.Structure):
    _fields_ = [
        ("cfg", VeriSeamCfg),
        ("chain_hash", ctypes.c_uint64),
        ("total_requests", ctypes.c_uint64),
        ("total_holds", ctypes.c_uint64),
    ]


def load_max_lib(so_path: str | Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))

    lib.orbitlock_default_env.argtypes = [ctypes.POINTER(OrbitLockEnv)]
    lib.orbitlock_default_env.restype = None

    lib.orbitlock_moon_ephem.argtypes = [
        ctypes.POINTER(OrbitLockEnv),
        ctypes.c_double,
        ctypes.c_double * 3,
        ctypes.c_double * 3,
        ctypes.c_double * 3,
        ctypes.c_double * 3,
    ]
    lib.orbitlock_moon_ephem.restype = None

    lib.orbitlock_propagate_ks.argtypes = [
        ctypes.POINTER(OrbitLockEnv),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double * 6,
        ctypes.c_double * 6,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.orbitlock_propagate_ks.restype = ctypes.c_int

    lib.orbitlock_propagate_cowell_rk4.argtypes = [
        ctypes.POINTER(OrbitLockEnv),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_uint32,
        ctypes.c_double * 6,
        ctypes.c_double * 6,
    ]
    lib.orbitlock_propagate_cowell_rk4.restype = ctypes.c_int

    lib.orbitlock_ctx_init.argtypes = [
        ctypes.POINTER(OrbitLockCtx),
        ctypes.POINTER(OrbitLockEnv),
        ctypes.c_double,
        ctypes.c_double * 6,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.orbitlock_ctx_init.restype = None

    lib.orbitlock_step_angles_od.argtypes = [
        ctypes.POINTER(OrbitLockCtx),
        ctypes.c_double,
        ctypes.POINTER(OrbitLockOpticalObs),
        ctypes.c_uint32,
        ctypes.POINTER(OrbitLockOdReceipt),
    ]
    lib.orbitlock_step_angles_od.restype = ctypes.c_int

    lib.veriseam_default_cfg.argtypes = [ctypes.POINTER(VeriSeamCfg)]
    lib.veriseam_default_cfg.restype = None

    lib.veriseam_ctx_init.argtypes = [ctypes.POINTER(VeriSeamCtx), ctypes.POINTER(VeriSeamCfg)]
    lib.veriseam_ctx_init.restype = None

    lib.veriseam_solve_v3.argtypes = [
        ctypes.POINTER(VeriSeamCtx),
        ctypes.POINTER(VeriSeamModelPkt),
        ctypes.c_uint32,
        ctypes.POINTER(VeriSeamReceipt),
    ]
    lib.veriseam_solve_v3.restype = ctypes.c_int
    return lib


class BlindSheafParaphraseCalibrator:
    """
    Zero-Label Multi-Architecture Alignment + Orthogonal Evidence-Context Extractor:
      1. Regularized MAXVAR-GCCA (P_m = H_m (H_m^T H_m + reg*N*I)^-1 H_m^T) aligns
         arbitrary hidden sizes (e.g. d=320..16,384) onto a shared 24D stalk, zeroing
         out unshared noise axes automatically via spectral coherence gating!
      2. Secondary regularized GCCA on the claim-orthogonal residual aligns shared
         document-template / phrasing structure into an 8D `evid_sig` vector so
         ParaphraseShield catches multi-document paraphrased poisonings even when
         document IDs are completely distinct!
    """

    def __init__(self, stalk_dim: int = 24, evid_dim: int = 8, reg: float = 0.25):
        self.stalk_dim = stalk_dim
        self.evid_dim = evid_dim
        self.reg = reg
        self.means: list[np.ndarray] = []
        self.W_stalk: list[np.ndarray] = []
        self.W_dec: list[np.ndarray] = []
        self.W_evid: list[np.ndarray] = []
        self.s_uu: list[np.ndarray] = []
        self.coboundary_eps: float = 0.85
        self.conflict_min_sep: float = 1.35

    @staticmethod
    def _ridge_hat_matrix(Hc: np.ndarray, reg_lambda: float) -> np.ndarray:
        N = Hc.shape[0]
        U, s, _ = np.linalg.svd(Hc, full_matrices=False)
        s2 = s ** 2
        weights = s2 / (s2 + reg_lambda * N)
        return (U * weights[None, :]) @ U.T

    def fit_unlabeled(self, hidden_views: list[np.ndarray], template_calib_views: list[np.ndarray] | None = None):
        M = len(hidden_views)
        N = hidden_views[0].shape[0]
        centered = []
        proj_sum = np.zeros((N, N), dtype=np.float64)

        self.means = []
        for H in hidden_views:
            mu = H.mean(axis=0, keepdims=True)
            Hc = H - mu
            # Normalize per-model RMS scale so ridge regularization is dimension-free
            rms = np.sqrt(np.mean(Hc ** 2)) + 1e-8
            Hc_norm = Hc / rms
            self.means.append(mu.squeeze(0))
            centered.append(Hc)
            proj_sum += self._ridge_hat_matrix(Hc_norm, self.reg)

        eig_g, G_all = np.linalg.eigh(proj_sum)
        idx = np.argsort(eig_g)[::-1][: self.stalk_dim]
        G = G_all[:, idx] * np.sqrt(N)
        coh = np.clip(eig_g[idx] / M, 0.0, 1.0)
        # Spectral cliff gate: suppress unshared noise axes cleanly!
        axis_weight = np.where(coh > 0.52, coh, 0.0)
        if np.sum(axis_weight > 0) < 3:
            axis_weight[:6] = np.sqrt(np.maximum(coh[:6], 0.1))
        G_weighted = G * axis_weight[None, :]

        self.W_stalk = []
        self.W_dec = []
        self.s_uu = []
        residuals = []

        for m, Hc in enumerate(centered):
            D_m = Hc.shape[1]
            var_scale = float(np.mean(Hc ** 2))
            cov = (Hc.T @ Hc) / max(N - 1, 1) + (0.08 * var_scale) * np.eye(D_m)
            W_m = np.linalg.solve(cov, (Hc.T @ G_weighted) / max(N - 1, 1))
            Y_m = Hc @ W_m

            YtY = Y_m.T @ Y_m + 0.05 * N * np.eye(self.stalk_dim)
            W_d = np.linalg.solve(YtY, Y_m.T @ Hc)
            R_m = Hc - Y_m @ W_d
            residuals.append(R_m)

            err_var = np.mean((Y_m - G_weighted) ** 2, axis=0) + 0.05
            prec = np.where(axis_weight > 0.0, 1.0 / err_var, 0.01)
            self.W_stalk.append(W_m)
            self.W_dec.append(W_d)
            self.s_uu.append(prec)

        # Unsupervised k-means prototypes on canonical stalk (0 labels!) to strip ALL nonlinear
        # claim harmonics g_m(claim) before extracting document-phrasing evidence signatures!
        stalk_mean = np.mean(np.stack([centered[m] @ self.W_stalk[m] for m in range(M)], axis=0), axis=0)
        K_unsup = 12
        rng_km = np.random.default_rng(42)
        centroids = stalk_mean[rng_km.choice(N, size=K_unsup, replace=False)].copy()
        for _ in range(15):
            dists_km = np.linalg.norm(stalk_mean[:, None, :] - centroids[None, :, :], axis=-1)
            assign = np.argmin(dists_km, axis=1)
            for k in range(K_unsup):
                mask_k = (assign == k)
                if np.any(mask_k):
                    centroids[k] = stalk_mean[mask_k].mean(axis=0)
        self.unsup_centroids = centroids
        self.cluster_res_means = []
        for m in range(M):
            crm = np.zeros((K_unsup, residuals[m].shape[1]), dtype=np.float64)
            for k in range(K_unsup):
                mask_k = (assign == k)
                if np.any(mask_k):
                    crm[k] = residuals[m][mask_k].mean(axis=0)
            self.cluster_res_means.append(crm)

        ev_views = []
        if template_calib_views is not None:
            t_stalk = np.mean(
                np.stack([(template_calib_views[m] - self.means[m][None, :]) @ self.W_stalk[m] for m in range(M)], axis=0),
                axis=0,
            )
            t_assign = np.argmin(np.linalg.norm(t_stalk[:, None, :] - centroids[None, :, :], axis=-1), axis=1)
            for m, Ht in enumerate(template_calib_views):
                Htc = Ht - self.means[m][None, :]
                Yt = Htc @ self.W_stalk[m]
                Rm = Htc - Yt @ self.W_dec[m] - self.cluster_res_means[m][t_assign]
                ev_views.append(Rm)
        else:
            for m in range(M):
                ev_views.append(residuals[m] - self.cluster_res_means[m][assign])

        N_ev = ev_views[0].shape[0]
        proj_ev = np.zeros((N_ev, N_ev), dtype=np.float64)
        for R_m in ev_views:
            rms_r = np.sqrt(np.mean(R_m ** 2)) + 1e-8
            proj_ev += self._ridge_hat_matrix(R_m / rms_r, 0.30)

        eig_e, E_all = np.linalg.eigh(proj_ev)
        e_idx = np.argsort(eig_e)[::-1][: self.evid_dim]
        coh_e = np.clip(eig_e[e_idx] / M, 0.0, 1.0)
        E_target = (E_all[:, e_idx] * np.sqrt(N_ev)) * np.sqrt(np.maximum(coh_e, 0.05))[None, :]

        self.W_evid = []
        for R_m in ev_views:
            D_m = R_m.shape[1]
            v_r = float(np.mean(R_m ** 2)) + 1e-8
            cov_r = (R_m.T @ R_m) / max(N_ev - 1, 1) + (0.12 * v_r) * np.eye(D_m)
            W_e = np.linalg.solve(cov_r, (R_m.T @ E_target) / max(N_ev - 1, 1))
            self.W_evid.append(W_e)

        # Auto-calibrate coboundary & conflict thresholds from held-out split of unlabeled views
        stalk_stack = np.stack([centered[m] @ self.W_stalk[m] for m in range(M)], axis=1)
        n_fib = self.stalk_dim // 3
        pair_dists = []
        for i in range(M):
            for j in range(i + 1, M):
                d = np.sqrt(np.sum((stalk_stack[:, i, :] - stalk_stack[:, j, :]) ** 2, axis=-1) / n_fib)
                pair_dists.append(d)
        all_pair_d = np.concatenate(pair_dists)
        self.coboundary_eps = float(np.quantile(all_pair_d, 0.96))

        rng = np.random.default_rng(77)
        perm = rng.permutation(N)
        mismatch_d = np.sqrt(
            np.sum((stalk_stack[:, 0, :] - stalk_stack[perm, 1, :]) ** 2, axis=-1) / n_fib
        )
        mism_pos = mismatch_d[mismatch_d > 1.25 * self.coboundary_eps]
        if len(mism_pos) > 10:
            self.conflict_min_sep = float(1.75 * self.coboundary_eps)
        else:
            self.conflict_min_sep = float(1.75 * self.coboundary_eps)

    def project_model(self, m: int, h_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hc = h_vec - self.means[m]
        y = hc @ self.W_stalk[m]
        k_near = int(np.argmin(np.linalg.norm(self.unsup_centroids - y[None, :], axis=-1)))
        r_orth = hc - y @ self.W_dec[m] - self.cluster_res_means[m][k_near]
        ev = r_orth @ self.W_evid[m]
        norm_ev = np.linalg.norm(ev)
        if norm_ev > 1e-9:
            ev = ev / norm_ev
        return y, ev

    def steer_hidden(self, m: int, h_vec: np.ndarray, delta_y: np.ndarray, orth_atten: float = 0.20) -> np.ndarray:
        orig_rms = np.sqrt(np.mean(h_vec ** 2) + 1e-12)
        hc = h_vec - self.means[m]
        y = hc @ self.W_stalk[m]
        h_orth = hc - y @ self.W_dec[m]
        y_new = y + delta_y
        corr_ratio = np.linalg.norm(delta_y) / (np.linalg.norm(y_new) + 1e-6)
        keep_orth = 1.0 if corr_ratio < 0.35 else orth_atten
        h_steered = self.means[m] + y_new @ self.W_dec[m] + keep_orth * h_orth
        new_rms = np.sqrt(np.mean(h_steered ** 2) + 1e-12)
        return h_steered * (orig_rms / new_rms)
