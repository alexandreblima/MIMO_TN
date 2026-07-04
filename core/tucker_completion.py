#!/usr/bin/env python3
"""
core/tucker_completion.py
Tucker completion with Riemannian optimization and Vandermonde priors.

Implemented components:
  1) RiemannianTuckerCompletion
  2) VandermondeStructuredTucker
  3) riemannian_vandermonde_tucker_completion (two-stage pipeline)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

from .tensor_ops import hosvd, mode_n_product, unfold


def _as_complex128(x: np.ndarray) -> np.ndarray:
    """Convert input to np.complex128."""
    arr = np.asarray(x)
    if arr.dtype != np.complex128:
        arr = arr.astype(np.complex128)
    return arr


def _as_bool_mask(mask: np.ndarray) -> np.ndarray:
    """Convert mask to bool."""
    return np.asarray(mask).astype(bool)


def _sym_hermitian(a: np.ndarray) -> np.ndarray:
    """Hermitian symmetrization: sym(A) = (A + A^H)/2."""
    return 0.5 * (a + a.conj().T)


def _qr_retraction(u: np.ndarray, tangent_step: np.ndarray) -> np.ndarray:
    r"""
    Stiefel retraction via QR:
        Retr_U(V) = qf(U + V)
    """
    q, r = np.linalg.qr(u + tangent_step)

    # Fix QR phase/sign ambiguity for better numerical stability.
    diag_r = np.diag(r)
    phase = np.ones_like(diag_r)
    nz = np.abs(diag_r) > 1e-14
    phase[nz] = diag_r[nz] / np.abs(diag_r[nz])
    q = q @ np.diag(np.conj(phase))
    return q


def _project_tangent(u: np.ndarray, g_e: np.ndarray) -> np.ndarray:
    r"""
    Riemannian gradient on complex Stiefel:
        grad_R = grad_E - U * sym(U^H grad_E)
    """
    return g_e - u @ _sym_hermitian(u.conj().T @ g_e)


def _tucker_reconstruct(g: np.ndarray, ur: np.ndarray, ut: np.ndarray, uf: np.ndarray) -> np.ndarray:
    """Reconstruct X = G x_1 Ur x_2 Ut x_3 Uf."""
    x = g
    x = mode_n_product(x, ur, 0)
    x = mode_n_product(x, ut, 1)
    x = mode_n_product(x, uf, 2)
    return x


def _orthonormalize_factors_with_core(
    g: np.ndarray,
    ur: np.ndarray,
    ut: np.ndarray,
    uf: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""
    Orthonormalize factors with QR and absorb R into the core.

    If U = Q R then:
        G x_n U = G x_n (Q R) = (G x_n R) x_n Q
    """
    qr, rr = np.linalg.qr(ur)
    qt, rt = np.linalg.qr(ut)
    qf, rf = np.linalg.qr(uf)

    g_new = mode_n_product(g, rr, 0)
    g_new = mode_n_product(g_new, rt, 1)
    g_new = mode_n_product(g_new, rf, 2)
    return g_new, qr, qt, qf


class RiemannianTuckerCompletion:
    r"""
    Fixed-rank Tucker completion via Riemannian gradient descent.

    Model:
        X = G x_1 U_r x_2 U_t x_3 U_f
        U_r in St(N_r, R_r), U_t in St(N_t, R_t), U_f in St(N_f, R_f)

    Loss:
        L(X) = || P_Omega(X) - Y_Omega ||_F^2

    Euclidean gradient on reconstructed tensor:
        grad_X L = 2 * (P_Omega(X) - Y_Omega)

    Mode-wise Euclidean gradients:
        X_(1) = U_r B_r, B_r = G_(1) (U_f kron U_t)^T
        X_(2) = U_t B_t, B_t = G_(2) (U_f kron U_r)^T
        X_(3) = U_f B_f, B_f = G_(3) (U_t kron U_r)^T

        grad_{U_r} L = (grad_X L)_(1) B_r^H
        grad_{U_t} L = (grad_X L)_(2) B_t^H
        grad_{U_f} L = (grad_X L)_(3) B_f^H

    Core gradient:
        grad_G L = grad_X L x_1 U_r^H x_2 U_t^H x_3 U_f^H

    Riemannian projection on Stiefel:
        grad_R(U) = grad_E(U) - U sym(U^H grad_E(U))

    Retraction:
        Retr_U(V) = qf(U + V)
    """

    def __init__(
        self,
        ranks: Tuple[int, int, int],
        lr: float = 1e-3,
        max_iter: int = 200,
        tol: float = 1e-6,
        line_search: bool = False,
        *,
        armijo_c: float = 1e-4,
        armijo_beta: float = 0.5,
        min_step: float = 1e-8,
        base_seed: int = 42,
        init_factors: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    ):
        self.ranks = tuple(int(r) for r in ranks)
        self.lr = float(lr)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.line_search = bool(line_search)
        self.armijo_c = float(armijo_c)
        self.armijo_beta = float(armijo_beta)
        self.min_step = float(min_step)
        self.base_seed = int(base_seed)
        self.init_factors = init_factors

        self.loss_history_: List[float] = []
        self.grad_norm_history_: List[float] = []
        self.step_history_: List[float] = []
        self.n_iter_: int = 0
        self.core_: Optional[np.ndarray] = None
        self.factors_: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None

    def _init_point(
        self,
        y_obs: np.ndarray,
        init_factors: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Initialize (G, Ur, Ut, Uf) from HOSVD or warm start."""
        r_r, r_t, r_f = self.ranks
        n_r, n_t, n_f = y_obs.shape

        if init_factors is None:
            decomp = hosvd(y_obs, ranks=self.ranks)
            g = _as_complex128(decomp.core)
            ur = _as_complex128(decomp.factors[0])
            ut = _as_complex128(decomp.factors[1])
            uf = _as_complex128(decomp.factors[2])
        else:
            if len(init_factors) != 4:
                raise ValueError("init_factors must be (Ur, Ut, Uf, G)")
            ur, ut, uf, g = init_factors
            ur = _as_complex128(ur)
            ut = _as_complex128(ut)
            uf = _as_complex128(uf)
            g = _as_complex128(g)

        if ur.shape != (n_r, r_r):
            raise ValueError(f"Invalid Ur shape: {ur.shape}, expected {(n_r, r_r)}")
        if ut.shape != (n_t, r_t):
            raise ValueError(f"Invalid Ut shape: {ut.shape}, expected {(n_t, r_t)}")
        if uf.shape != (n_f, r_f):
            raise ValueError(f"Invalid Uf shape: {uf.shape}, expected {(n_f, r_f)}")
        if g.shape != (r_r, r_t, r_f):
            raise ValueError(f"Invalid G shape: {g.shape}, expected {(r_r, r_t, r_f)}")

        g, ur, ut, uf = _orthonormalize_factors_with_core(g, ur, ut, uf)
        return g, ur, ut, uf

    @staticmethod
    def _loss(y_obs: np.ndarray, mask: np.ndarray, g: np.ndarray, ur: np.ndarray, ut: np.ndarray, uf: np.ndarray) -> float:
        """Loss ||mask*(X-Y)||_F^2."""
        x = _tucker_reconstruct(g, ur, ut, uf)
        residual = mask * (x - y_obs)
        return float(np.real(np.vdot(residual, residual)))

    def loss_and_riemannian_gradients(
        self,
        y_obs: np.ndarray,
        mask: np.ndarray,
        g: np.ndarray,
        ur: np.ndarray,
        ut: np.ndarray,
        uf: np.ndarray,
    ) -> Tuple[float, Dict[str, np.ndarray], float]:
        r"""
        Compute loss and gradients.

        Returns:
            loss,
            grads = {'G','Ur','Ut','Uf'} where factor gradients are Riemannian,
            grad_norm = aggregate Frobenius norm.
        """
        x = _tucker_reconstruct(g, ur, ut, uf)
        residual = mask * (x - y_obs)
        loss = float(np.real(np.vdot(residual, residual)))

        grad_x = 2.0 * residual

        g0 = unfold(g, 0)
        g1 = unfold(g, 1)
        g2 = unfold(g, 2)

        # Kronecker order must match the project's unfold() convention.
        # mode-0: X_(1) = U_r * G_(1) * (U_t kron U_f)^T
        # mode-1: X_(2) = U_t * G_(2) * (U_r kron U_f)^T
        # mode-2: X_(3) = U_f * G_(3) * (U_r kron U_t)^T
        kr_rt = np.kron(ut, uf)
        kr_tr = np.kron(ur, uf)
        kr_fr = np.kron(ur, ut)

        b0 = g0 @ kr_rt.T
        b1 = g1 @ kr_tr.T
        b2 = g2 @ kr_fr.T

        grad_x0 = unfold(grad_x, 0)
        grad_x1 = unfold(grad_x, 1)
        grad_x2 = unfold(grad_x, 2)

        grad_ur_e = grad_x0 @ b0.conj().T
        grad_ut_e = grad_x1 @ b1.conj().T
        grad_uf_e = grad_x2 @ b2.conj().T

        grad_g = grad_x
        grad_g = mode_n_product(grad_g, ur.conj().T, 0)
        grad_g = mode_n_product(grad_g, ut.conj().T, 1)
        grad_g = mode_n_product(grad_g, uf.conj().T, 2)

        grad_ur = _project_tangent(ur, grad_ur_e)
        grad_ut = _project_tangent(ut, grad_ut_e)
        grad_uf = _project_tangent(uf, grad_uf_e)

        grad_norm = math.sqrt(
            float(np.linalg.norm(grad_g) ** 2)
            + float(np.linalg.norm(grad_ur) ** 2)
            + float(np.linalg.norm(grad_ut) ** 2)
            + float(np.linalg.norm(grad_uf) ** 2)
        )

        grads = {
            "G": grad_g,
            "Ur": grad_ur,
            "Ut": grad_ut,
            "Uf": grad_uf,
        }
        return loss, grads, grad_norm

    def _apply_step(
        self,
        g: np.ndarray,
        ur: np.ndarray,
        ut: np.ndarray,
        uf: np.ndarray,
        grads: Dict[str, np.ndarray],
        step: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Apply one descent step plus QR retraction on factors."""
        g_new = g - step * grads["G"]
        ur_new = _qr_retraction(ur, -step * grads["Ur"])
        ut_new = _qr_retraction(ut, -step * grads["Ut"])
        uf_new = _qr_retraction(uf, -step * grads["Uf"])
        return g_new, ur_new, ut_new, uf_new

    def _armijo_backtracking(
        self,
        y_obs: np.ndarray,
        mask: np.ndarray,
        g: np.ndarray,
        ur: np.ndarray,
        ut: np.ndarray,
        uf: np.ndarray,
        loss: float,
        grads: Dict[str, np.ndarray],
        grad_norm: float,
    ) -> Tuple[float, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float]:
        """Backtracking line search with Armijo condition."""
        step = self.lr
        grad_sq = grad_norm * grad_norm

        best_tuple: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None
        best_loss = float("inf")

        while step >= self.min_step:
            trial = self._apply_step(g, ur, ut, uf, grads, step)
            trial_loss = self._loss(y_obs, mask, *trial)
            if trial_loss <= loss - self.armijo_c * step * grad_sq:
                return step, trial, trial_loss

            if trial_loss < best_loss:
                best_loss = trial_loss
                best_tuple = trial
            step *= self.armijo_beta

        if best_tuple is None:
            best_tuple = self._apply_step(g, ur, ut, uf, grads, self.min_step)
            best_loss = self._loss(y_obs, mask, *best_tuple)
        return self.min_step, best_tuple, best_loss

    def fit(
        self,
        y_obs: np.ndarray,
        mask: np.ndarray,
        init_factors: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, List[float]]:
        """
        Run Riemannian Tucker completion.

        Args:
            y_obs: observed tensor with zeros on missing entries
            mask: binary observation mask
            init_factors: optional warm start (Ur, Ut, Uf, G)

        Returns:
            x_completed, history(loss)
        """
        y_obs = _as_complex128(y_obs)
        mask = _as_bool_mask(mask)

        g, ur, ut, uf = self._init_point(y_obs, init_factors or self.init_factors)

        self.loss_history_ = []
        self.grad_norm_history_ = []
        self.step_history_ = []

        for it in range(self.max_iter):
            loss, grads, grad_norm = self.loss_and_riemannian_gradients(y_obs, mask, g, ur, ut, uf)
            self.loss_history_.append(loss)
            self.grad_norm_history_.append(grad_norm)

            if grad_norm < self.tol:
                self.n_iter_ = it
                break

            if self.line_search:
                step, trial, _ = self._armijo_backtracking(
                    y_obs,
                    mask,
                    g,
                    ur,
                    ut,
                    uf,
                    loss,
                    grads,
                    grad_norm,
                )
                g, ur, ut, uf = trial
            else:
                step = self.lr
                g, ur, ut, uf = self._apply_step(g, ur, ut, uf, grads, step)

            self.step_history_.append(step)
            self.n_iter_ = it + 1

        self.core_ = g
        self.factors_ = (ur, ut, uf)

        x_completed = _tucker_reconstruct(g, ur, ut, uf)
        x_completed[mask] = y_obs[mask]
        return x_completed, list(self.loss_history_)


class VandermondeStructuredTucker:
    r"""
    Tucker completion with physically-structured Vandermonde factors.

    Parameterization:
        U_r = A_r(u_r, v_r) C_r
        U_t = A_t(u_t, v_t) C_t
        U_f = A_f(tau_f) C_f

    with:
        [A_r]_{(n_x,n_y),l} = (1/sqrt(N_rx*N_ry)) * exp(j*pi*(n_x*u_l + n_y*v_l))
        [A_t]_{(m_x,m_y),l} = (1/sqrt(N_tx*N_ty)) * exp(j*pi*(m_x*u_l + m_y*v_l))
        [A_f]_{k,l} = exp(-j*2*pi*k*tau_l)

    Trainable parameters:
        u_r, v_r, u_t, v_t, tau_f, C_r, C_t, C_f, G

    Total loss:
        L = ||P_Omega(X)-Y_Omega||_F^2
            + lambda * (||C_r||_F^2 + ||C_t||_F^2 + ||C_f||_F^2)

    Reparameterization constraints:
        u = tanh(raw_u) in [-1, 1]
        v = tanh(raw_v) in [-1, 1]
        tau   = sigmoid(raw_tau) in [0, 1)

    Notes:
      - If antenna shapes are not provided, fallback is ULA-compatible (N x 1).
      - For DeepMIMO UPA arrays, pass (Nx, Ny, Nz) via rx_antenna_shape/tx_antenna_shape.
    """

    def __init__(
        self,
        Nr: int,
        Nt: int,
        Nf: int,
        ranks: Tuple[int, int, int],
        lambda_reg: float = 1e-4,
        lr: float = 1e-3,
        max_iter: int = 500,
        tol: float = 1e-6,
        *,
        rx_antenna_shape: Optional[Tuple[int, ...]] = None,
        tx_antenna_shape: Optional[Tuple[int, ...]] = None,
        base_seed: int = 42,
        device: Optional["torch.device"] = None,
    ):
        if torch is None:
            raise ImportError("VandermondeStructuredTucker requires PyTorch.")

        self.Nr = int(Nr)
        self.Nt = int(Nt)
        self.Nf = int(Nf)
        self.ranks = tuple(int(r) for r in ranks)
        self.lambda_reg = float(lambda_reg)
        self.lr = float(lr)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.base_seed = int(base_seed)
        self.device = device or torch.device("cpu")
        self.rx_nx, self.rx_ny = self._resolve_planar_shape(self.Nr, rx_antenna_shape)
        self.tx_nx, self.tx_ny = self._resolve_planar_shape(self.Nt, tx_antenna_shape)

        self.loss_history_: List[float] = []
        self.grad_norm_history_: List[float] = []
        self.n_iter_: int = 0

        self.theta_r_: Optional[Dict[str, np.ndarray]] = None
        self.phi_t_: Optional[Dict[str, np.ndarray]] = None
        self.tau_f_: Optional[np.ndarray] = None

        self._factors: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None

    @staticmethod
    def _resolve_planar_shape(total_dim: int, antenna_shape: Optional[Tuple[int, ...]]) -> Tuple[int, int]:
        """
        Resolve (Nx, Ny) from optional antenna shape.

        Default keeps ULA behavior: (N, 1).
        """
        if antenna_shape is None:
            return int(total_dim), 1

        vals = [int(v) for v in antenna_shape if int(v) > 0]
        if len(vals) == 0:
            return int(total_dim), 1
        if len(vals) == 1:
            nx, ny = vals[0], 1
        else:
            nx, ny = vals[0], vals[1]

        if nx * ny != int(total_dim):
            if len(vals) >= 3 and vals[0] * vals[1] * vals[2] == int(total_dim):
                nx, ny = vals[0], vals[1] * vals[2]
            elif nx == int(total_dim) or ny == int(total_dim):
                nx, ny = int(total_dim), 1
            else:
                raise ValueError(
                    f"Antenna shape {tuple(antenna_shape)} incompatible with total_dim={total_dim}"
                )
        return int(nx), int(ny)

    def _to_torch_complex(self, x: np.ndarray) -> "torch.Tensor":
        return torch.as_tensor(x, dtype=torch.complex128, device=self.device)

    def _to_torch_real(self, x: np.ndarray) -> "torch.Tensor":
        return torch.as_tensor(x, dtype=torch.float64, device=self.device)

    def _u_r(self) -> "torch.Tensor":
        return torch.tanh(self.raw_u_r)

    def _v_r(self) -> "torch.Tensor":
        return torch.tanh(self.raw_v_r)

    def _u_t(self) -> "torch.Tensor":
        return torch.tanh(self.raw_u_t)

    def _v_t(self) -> "torch.Tensor":
        return torch.tanh(self.raw_v_t)

    def _tau(self) -> "torch.Tensor":
        return torch.sigmoid(self.raw_tau_f) * (1.0 - 1e-6)

    def _steering_upa(self, nx: int, ny: int, u: "torch.Tensor", v: "torch.Tensor") -> "torch.Tensor":
        """
        UPA steering with directional cosines (u, v).
        Returns matrix with shape (nx*ny, R).
        """
        ix = torch.arange(nx, dtype=torch.float64, device=self.device).view(nx, 1, 1)
        iy = torch.arange(ny, dtype=torch.float64, device=self.device).view(1, ny, 1)
        phase = 1j * math.pi * (ix * u.view(1, 1, -1) + iy * v.view(1, 1, -1))
        return (torch.exp(phase) / math.sqrt(float(nx * ny))).reshape(nx * ny, -1)

    def _steering_freq(self, tau: "torch.Tensor") -> "torch.Tensor":
        k = torch.arange(self.Nf, dtype=torch.float64, device=self.device).unsqueeze(1)
        phase = -1j * 2.0 * math.pi * k * tau.unsqueeze(0)
        return torch.exp(phase)

    def _estimate_grid_1d(self, u: np.ndarray, n_dim: int, kind: str) -> np.ndarray:
        """Estimate 1D parameters by dictionary-grid correlation."""
        if kind == "delay":
            grid = np.linspace(0.0, 1.0, max(512, 8 * n_dim), endpoint=False)
            k = np.arange(n_dim, dtype=np.float64)[:, None]
            dic = np.exp(-1j * 2.0 * np.pi * k * grid[None, :])
        else:
            raise ValueError(f"Invalid 1D kind: {kind}")

        params = np.zeros(u.shape[1], dtype=np.float64)
        for col in range(u.shape[1]):
            score = np.abs(dic.conj().T @ u[:, col])
            idx = int(np.argmax(score))
            params[col] = float(grid[idx])
        return params

    def _estimate_planar_grid(self, u: np.ndarray, nx: int, ny: int, grid_size: int = 25) -> Tuple[np.ndarray, np.ndarray]:
        """
        Estimate (u, v) by 2D grid matching.
        """
        grid = np.linspace(-1.0, 1.0, int(grid_size), endpoint=True)
        gu, gv = np.meshgrid(grid, grid, indexing="ij")
        ix = np.arange(nx, dtype=np.float64).reshape(nx, 1, 1, 1)
        iy = np.arange(ny, dtype=np.float64).reshape(1, ny, 1, 1)

        phase = 1j * np.pi * (ix * gu.reshape(1, 1, *gu.shape) + iy * gv.reshape(1, 1, *gv.shape))
        dic = (np.exp(phase) / np.sqrt(float(nx * ny))).reshape(nx * ny, -1)
        u_flat = gu.reshape(-1)
        v_flat = gv.reshape(-1)

        params_u = np.zeros(u.shape[1], dtype=np.float64)
        params_v = np.zeros(u.shape[1], dtype=np.float64)
        for col in range(u.shape[1]):
            score = np.abs(dic.conj().T @ u[:, col])
            idx = int(np.argmax(score))
            params_u[col] = float(u_flat[idx])
            params_v[col] = float(v_flat[idx])
        return params_u, params_v

    def _inv_tanh_unit(self, x_in: np.ndarray) -> np.ndarray:
        x = np.clip(x_in, -0.999999, 0.999999)
        return np.arctanh(x)

    def _inv_sigmoid(self, tau: np.ndarray) -> np.ndarray:
        p = np.clip(tau, 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p))

    def _init_parameters(self, y_obs: np.ndarray) -> None:
        """Initialize parameters with HOSVD + physical grid fitting."""
        decomp = hosvd(y_obs, ranks=self.ranks)

        ur0 = _as_complex128(decomp.factors[0])
        ut0 = _as_complex128(decomp.factors[1])
        uf0 = _as_complex128(decomp.factors[2])
        g0 = _as_complex128(decomp.core)

        ur_u0, ur_v0 = self._estimate_planar_grid(ur0, self.rx_nx, self.rx_ny)
        ut_u0, ut_v0 = self._estimate_planar_grid(ut0, self.tx_nx, self.tx_ny)
        tau0 = self._estimate_grid_1d(uf0, self.Nf, kind="delay")

        ix_r = np.arange(self.rx_nx, dtype=np.float64).reshape(self.rx_nx, 1, 1)
        iy_r = np.arange(self.rx_ny, dtype=np.float64).reshape(1, self.rx_ny, 1)
        ix_t = np.arange(self.tx_nx, dtype=np.float64).reshape(self.tx_nx, 1, 1)
        iy_t = np.arange(self.tx_ny, dtype=np.float64).reshape(1, self.tx_ny, 1)
        k_f = np.arange(self.Nf, dtype=np.float64)[:, None]

        ar0 = (
            np.exp(
                1j
                * np.pi
                * (ix_r * ur_u0.reshape(1, 1, -1) + iy_r * ur_v0.reshape(1, 1, -1))
            )
            / np.sqrt(float(self.rx_nx * self.rx_ny))
        ).reshape(self.Nr, -1)
        at0 = (
            np.exp(
                1j
                * np.pi
                * (ix_t * ut_u0.reshape(1, 1, -1) + iy_t * ut_v0.reshape(1, 1, -1))
            )
            / np.sqrt(float(self.tx_nx * self.tx_ny))
        ).reshape(self.Nt, -1)
        af0 = np.exp(-1j * 2.0 * np.pi * k_f * tau0[None, :])

        cr0 = np.linalg.pinv(ar0) @ ur0
        ct0 = np.linalg.pinv(at0) @ ut0
        cf0 = np.linalg.pinv(af0) @ uf0

        torch.manual_seed(self.base_seed)

        self.raw_u_r = torch.nn.Parameter(self._to_torch_real(self._inv_tanh_unit(ur_u0)))
        self.raw_v_r = torch.nn.Parameter(self._to_torch_real(self._inv_tanh_unit(ur_v0)))
        self.raw_u_t = torch.nn.Parameter(self._to_torch_real(self._inv_tanh_unit(ut_u0)))
        self.raw_v_t = torch.nn.Parameter(self._to_torch_real(self._inv_tanh_unit(ut_v0)))
        self.raw_tau_f = torch.nn.Parameter(self._to_torch_real(self._inv_sigmoid(tau0)))

        self.Cr = torch.nn.Parameter(self._to_torch_complex(cr0))
        self.Ct = torch.nn.Parameter(self._to_torch_complex(ct0))
        self.Cf = torch.nn.Parameter(self._to_torch_complex(cf0))
        self.G = torch.nn.Parameter(self._to_torch_complex(g0))

    def _forward(self) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        u_r = self._u_r()
        v_r = self._v_r()
        u_t = self._u_t()
        v_t = self._v_t()
        tau = self._tau()

        ar = self._steering_upa(self.rx_nx, self.rx_ny, u_r, v_r)
        at = self._steering_upa(self.tx_nx, self.tx_ny, u_t, v_t)
        af = self._steering_freq(tau)

        ur = ar @ self.Cr
        ut = at @ self.Ct
        uf = af @ self.Cf

        x = torch.einsum("abc,ia,jb,kc->ijk", self.G, ur, ut, uf)
        return x, ur, ut, uf

    def fit(
        self, y_obs: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray]:
        """
        Fit Vandermonde-structured Tucker completion.

        Args:
            y_obs: observed tensor with zeros on missing entries
            mask: binary observation mask

        Returns:
            x_completed, theta_r, phi_t, tau_f
            where theta_r/phi_t are dictionaries with keys:
            - "u": directional cosine along axis x
            - "v": directional cosine along axis y
            - "shape": array [Nx, Ny]
        """
        y_obs = _as_complex128(y_obs)
        mask = _as_bool_mask(mask)

        if y_obs.shape != (self.Nr, self.Nt, self.Nf):
            raise ValueError(
                f"y_obs shape {y_obs.shape} incompatible with {(self.Nr, self.Nt, self.Nf)}"
            )

        self._init_parameters(y_obs)

        y_t = self._to_torch_complex(y_obs)
        mask_t = torch.as_tensor(mask, dtype=torch.float64, device=self.device)

        params = [
            self.raw_u_r,
            self.raw_v_r,
            self.raw_u_t,
            self.raw_v_t,
            self.raw_tau_f,
            self.Cr,
            self.Ct,
            self.Cf,
            self.G,
        ]
        opt = torch.optim.Adam(params, lr=self.lr)

        self.loss_history_ = []
        self.grad_norm_history_ = []

        for it in range(self.max_iter):
            opt.zero_grad(set_to_none=True)

            x, ur, ut, uf = self._forward()
            residual = mask_t * (x - y_t)
            loss_data = torch.sum(torch.abs(residual) ** 2)
            reg = self.lambda_reg * (
                torch.sum(torch.abs(self.Cr) ** 2)
                + torch.sum(torch.abs(self.Ct) ** 2)
                + torch.sum(torch.abs(self.Cf) ** 2)
            )
            loss = loss_data + reg
            loss.backward()

            grad_sq = 0.0
            for p in params:
                if p.grad is None:
                    continue
                grad_sq += float(torch.sum(torch.abs(p.grad) ** 2).item())
            grad_norm = math.sqrt(grad_sq)

            self.loss_history_.append(float(loss.detach().cpu().item()))
            self.grad_norm_history_.append(grad_norm)

            opt.step()
            self.n_iter_ = it + 1

            if grad_norm < self.tol:
                break

        with torch.no_grad():
            x, ur, ut, uf = self._forward()
            x = x.clone()
            x[mask_t.bool()] = y_t[mask_t.bool()]

            u_r = self._u_r().detach().cpu().numpy().astype(np.float64)
            v_r = self._v_r().detach().cpu().numpy().astype(np.float64)
            u_t = self._u_t().detach().cpu().numpy().astype(np.float64)
            v_t = self._v_t().detach().cpu().numpy().astype(np.float64)
            tau = self._tau().detach().cpu().numpy().astype(np.float64)

            self.theta_r_ = {
                "u": u_r,
                "v": v_r,
                "shape": np.array([self.rx_nx, self.rx_ny], dtype=np.int64),
            }
            self.phi_t_ = {
                "u": u_t,
                "v": v_t,
                "shape": np.array([self.tx_nx, self.tx_ny], dtype=np.int64),
            }
            self.tau_f_ = tau

            self._factors = (
                ur.detach().cpu().numpy().astype(np.complex128),
                ut.detach().cpu().numpy().astype(np.complex128),
                uf.detach().cpu().numpy().astype(np.complex128),
                self.G.detach().cpu().numpy().astype(np.complex128),
            )

            x_np = x.detach().cpu().numpy().astype(np.complex128)

        return x_np, self.theta_r_, self.phi_t_, self.tau_f_

    def get_factors(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (Ur, Ut, Uf, G) after fit."""
        if self._factors is None:
            raise RuntimeError("fit() must run before get_factors().")
        return self._factors


def riemannian_vandermonde_tucker_completion(
    y_obs: np.ndarray,
    mask: np.ndarray,
    Nr: int,
    Nt: int,
    Nf: int,
    ranks: Tuple[int, int, int],
    stage1_iters: int = 300,
    stage2_iters: int = 200,
    lr_stage1: float = 1e-3,
    lr_stage2: float = 1e-4,
    lambda_reg: float = 1e-4,
    tol: float = 1e-6,
    *,
    rx_antenna_shape: Optional[Tuple[int, ...]] = None,
    tx_antenna_shape: Optional[Tuple[int, ...]] = None,
    base_seed: int = 42,
    stage2_line_search: bool = True,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Two-stage pipeline:
      Stage 1: VandermondeStructuredTucker warm start.
      Stage 2: RiemannianTuckerCompletion refinement.

    Returns:
        x_completed, diagnostics
    """
    y_obs = _as_complex128(y_obs)
    mask = _as_bool_mask(mask)

    stage1 = VandermondeStructuredTucker(
        Nr=Nr,
        Nt=Nt,
        Nf=Nf,
        ranks=ranks,
        lambda_reg=lambda_reg,
        lr=lr_stage1,
        max_iter=stage1_iters,
        tol=tol,
        rx_antenna_shape=rx_antenna_shape,
        tx_antenna_shape=tx_antenna_shape,
        base_seed=base_seed,
    )
    _, theta_r, phi_t, tau_f = stage1.fit(y_obs, mask)
    ur0, ut0, uf0, g0 = stage1.get_factors()

    stage2 = RiemannianTuckerCompletion(
        ranks=ranks,
        lr=lr_stage2,
        max_iter=stage2_iters,
        tol=tol,
        line_search=stage2_line_search,
        base_seed=base_seed,
        init_factors=(ur0, ut0, uf0, g0),
    )
    x_stage2, history_stage2 = stage2.fit(y_obs, mask)

    diagnostics: Dict[str, object] = {
        "stage1_loss_history": list(stage1.loss_history_),
        "stage1_grad_norm_history": list(stage1.grad_norm_history_),
        "stage1_iters_done": int(stage1.n_iter_),
        "stage2_loss_history": list(history_stage2),
        "stage2_grad_norm_history": list(stage2.grad_norm_history_),
        "stage2_step_history": list(stage2.step_history_),
        "stage2_iters_done": int(stage2.n_iter_),
        "theta_r": theta_r,
        "phi_t": phi_t,
        "tau_f": tau_f,
    }
    return x_stage2, diagnostics
