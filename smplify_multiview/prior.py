"""
SMPL pose priors.

Hierarchy:
    MaxMixturePrior: full GMM (Bogo et al., SMPLify 2016)
                      Requires: smpl_prior/gmm_08.pkl  (sklearn GMM object)
    L2PosePrior:    zero-mean isotropic Gaussian (no external files)

Use build_prior() factory to select at runtime.

GMM file:
    Download from the official SMPLify release:
    https://smplify.is.tue.mpg.de/  → "Pose prior" (gmm_08.pkl, ~5 MB)
    Place at:  smplify_multiview/smpl_prior/gmm_08.pkl
    or pass an explicit path to MaxMixturePrior(prior_path=...).
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

_DEFAULT_GMM_PATH = Path(__file__).parent / "smpl_prior" / "gmm_08.pkl"


# ─────────────────────────────────────────────────────────────────────────────
# L2 prior  (always available)
# ─────────────────────────────────────────────────────────────────────────────

class L2PosePrior(nn.Module):
    """
    Isotropic zero-mean Gaussian pose prior.

        E(θ) = weight · ‖θ‖²

    No external files required.  Less accurate than GMM for extreme poses but
    completely portable.
    """

    def __init__(self, weight: float = 1.0, dtype=torch.float32):
        super().__init__()
        self.weight = weight

    def forward(self, body_pose: torch.Tensor) -> torch.Tensor:
        """
        Args:
            body_pose: (..., 69)  axis-angle body pose parameters
        Returns:
            Scalar loss.
        """
        return self.weight * body_pose.reshape(-1).pow(2).mean()


# ─────────────────────────────────────────────────────────────────────────────
# GMM  (Max-Mixture-of-Gaussians, SMPLify 2016)
# ─────────────────────────────────────────────────────────────────────────────

class MaxMixturePrior(nn.Module):
    """
    Max-Mixture Gaussian prior on the SMPL body pose parameters.

    This is the negative log-likelihood of the best-matching Gaussian component:

        E(θ) = min_k { 0.5 · (θ − μ_k)ᵀ Σ_k⁻¹ (θ − μ_k) − log π_k }

    The per-component Mahalanobis distance is differentiable, which allows
    autograd to compute the gradient through the argmin selection.

    Reference:
        Bogo et al., "Keep It SMPL", ECCV 2016.
        https://smplify.is.tue.mpg.de/

    Usage::

        prior = MaxMixturePrior(prior_path="smpl_prior/gmm_08.pkl")
        loss  = prior(body_pose)   # body_pose: (..., 69)
    """

    def __init__(
        self,
        prior_path: Optional[str] = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.dtype = dtype
        self._loaded = False

        if prior_path is None:
            prior_path = str(_DEFAULT_GMM_PATH)

        if Path(prior_path).exists():
            self._load(prior_path)
        else:
            logger.warning(
                f"[MaxMixturePrior] GMM file not found: {prior_path}. "
                "Falling back to L2 prior (set prior_type='l2' to suppress this warning)."
            )

    def _load(self, path: str) -> None:
        with open(path, "rb") as fh:
            gmm = pickle.load(fh, encoding="latin1")

        # sklearn GMM attributes
        means      = torch.tensor(np.array(gmm.means_),       dtype=self.dtype)  # (K, 69)
        covars     = torch.tensor(np.array(gmm.covariances_),  dtype=self.dtype)  # (K, 69, 69)
        weights    = torch.tensor(np.array(gmm.weights_),      dtype=self.dtype)  # (K,)

        log_weights = torch.log(weights.clamp(min=1e-8))  # (K,)

        # Precompute precision matrices  Σ⁻¹  for Mahalanobis distance
        precisions = torch.linalg.inv(covars)              # (K, 69, 69)

        self.register_buffer("means",       means)
        self.register_buffer("precisions",  precisions)
        self.register_buffer("log_weights", log_weights)
        self._loaded = True
        self._n_mix  = means.shape[0]
        logger.info(f"[MaxMixturePrior] Loaded {self._n_mix}-component GMM from {path}")

    def forward(self, body_pose: torch.Tensor) -> torch.Tensor:
        """
        Args:
            body_pose: (..., 69)  axis-angle body pose parameters
        Returns:
            Scalar negative log-likelihood.
        """
        if not self._loaded:
            # Graceful fallback; weight applied externally by config.w_pose_prior
            return body_pose.reshape(-1).pow(2).mean()

        flat = body_pose.reshape(-1, 69)   # (B, 69)

        # (B, K, 69) = flat[:, None, :] − means[None, :, :]
        diff = flat.unsqueeze(1) - self.means.unsqueeze(0)

        # Mahalanobis: (θ−μ)ᵀ Σ⁻¹ (θ−μ)  →  (B, K)
        # einsum "bki,kij,bkj->bk" computes this for all (b,k) simultaneously
        maha = torch.einsum("bki,kij,bkj->bk", diff, self.precisions, diff)

        # Per-component log-likelihood (up to constant):  -0.5·maha + log π_k
        log_prob = -0.5 * maha + self.log_weights.unsqueeze(0)   # (B, K)

        # Max-mixture NLL: take the best-fitting component's log-prob
        best_log_prob = log_prob.max(dim=1).values  # (B,)
        nll = -best_log_prob                         # (B,)

        return nll.mean()

    def extra_repr(self) -> str:
        return f"n_mix={self._n_mix}" if self._loaded else "not_loaded"


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def build_prior(
    prior_type: str = "l2",
    prior_path: Optional[str] = None,
    **kwargs,
) -> nn.Module:
    """
    Build a pose prior by name.

    Args:
        prior_type : "l2"  selects L2PosePrior   (no files required)
                     "gmm" selects MaxMixturePrior (requires gmm_08.pkl)
        prior_path : explicit path to the GMM pkl; uses default location if None
        **kwargs   : forwarded to the prior constructor (e.g. weight=)

    Returns:
        nn.Module with a forward(body_pose) → scalar interface.
    """
    if prior_type == "gmm":
        return MaxMixturePrior(prior_path=prior_path, **kwargs)
    elif prior_type == "l2":
        return L2PosePrior(**kwargs)
    else:
        raise ValueError(f"Unknown prior_type={prior_type!r}. Choose 'l2' or 'gmm'.")
