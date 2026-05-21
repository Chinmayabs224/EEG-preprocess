"""
Feature Augmentor: Inject spectral-like and statistical features
into the spike-rate / filterbank feature vectors.

Derives additional biomarkers from the feature vectors:

    - Band-like groupings (5 equal groups across the feature dim)
    - Statistical moments (mean, variance, skewness, kurtosis)
    - Line-length (sum of absolute first differences)
    - Hjorth parameters (activity, mobility, complexity)

This increases the feature dimension by 11 (e.g., 552 → 563).
"""

import numpy as np
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class FeatureAugmentor:
    """
    Augments feature vectors with 11 derived biomarkers.

    Adapts automatically to any input dimension (64, 552, etc.).
    Must be fit on training data before transforming any data.
    The z-score normalization is fitted on training data only.

    Usage::

        aug = FeatureAugmentor()
        aug.fit(X_train)           # fit normalization on training set
        X_train_aug = aug.transform(X_train)  # (N, input_dim + 11)
        X_val_aug   = aug.transform(X_val)    # uses training stats
    """

    N_DERIVED = 11  # number of derived features

    def __init__(self):
        self.fitted = False
        self.mean_ = None
        self.std_ = None
        self.input_dim_ = None
        self.band_slices_ = None

    def _compute_band_slices(self, dim: int):
        """Split the feature dimension into 5 approximately-equal groups."""
        n_bands = 5
        boundaries = np.linspace(0, dim, n_bands + 1, dtype=int)
        return [slice(boundaries[i], boundaries[i + 1]) for i in range(n_bands)]

    def _extract_derived(self, X: np.ndarray) -> np.ndarray:
        """
        Extract 11 derived features from each row of X (shape N × D).

        Features (per sample):
            [0-4]  Band-energy proxies (sum-of-squares in each of 5 groups)
            [5]    Line-length (sum of |x[i+1] - x[i]|)
            [6]    Hjorth Activity (variance)
            [7]    Hjorth Mobility (std of first diff / std of signal)
            [8]    Hjorth Complexity (mobility of first diff / mobility of signal)
            [9]    Skewness
            [10]   Kurtosis

        Returns shape (N, 11).
        """
        N = X.shape[0]
        derived = np.empty((N, self.N_DERIVED), dtype=np.float32)

        for i, sl in enumerate(self.band_slices_):
            band = X[:, sl]
            derived[:, i] = np.sum(band ** 2, axis=1)  # band energy

        # Line-length
        diffs = np.diff(X, axis=1)  # (N, D-1)
        derived[:, 5] = np.sum(np.abs(diffs), axis=1)

        # Hjorth Activity = variance of signal
        activity = np.var(X, axis=1) + 1e-10
        derived[:, 6] = activity

        # Hjorth Mobility = std(first_diff) / std(signal)
        diff_std = np.std(diffs, axis=1) + 1e-10
        sig_std = np.sqrt(activity)
        mobility = diff_std / sig_std
        derived[:, 7] = mobility

        # Hjorth Complexity = mobility(first_diff) / mobility(signal)
        diff2 = np.diff(diffs, axis=1)  # (N, D-2)
        diff2_std = np.std(diff2, axis=1) + 1e-10
        mobility_diff = diff2_std / diff_std
        complexity = mobility_diff / (mobility + 1e-10)
        derived[:, 8] = complexity

        # Skewness
        mean = np.mean(X, axis=1, keepdims=True)
        centered = X - mean
        m3 = np.mean(centered ** 3, axis=1)
        m2 = np.mean(centered ** 2, axis=1)
        derived[:, 9] = m3 / (m2 ** 1.5 + 1e-10)

        # Kurtosis
        m4 = np.mean(centered ** 4, axis=1)
        derived[:, 10] = m4 / (m2 ** 2 + 1e-10) - 3.0

        return derived

    def fit(self, X_train: np.ndarray) -> "FeatureAugmentor":
        """
        Fit the normalization statistics on training features.

        Parameters
        ----------
        X_train : np.ndarray, shape (N, D)  — any feature dimension D
        """
        self.input_dim_ = X_train.shape[1]
        self.band_slices_ = self._compute_band_slices(self.input_dim_)

        derived = self._extract_derived(X_train)
        self.mean_ = derived.mean(axis=0)
        self.std_ = derived.std(axis=0) + 1e-8
        self.fitted = True
        logger.info(
            f"FeatureAugmentor fitted: {X_train.shape[0]} samples, "
            f"input dim={self.input_dim_}, derived dim={self.N_DERIVED}, "
            f"total output dim={self.output_dim}"
        )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform features: concatenate D original + 11 z-scored derived.

        Parameters
        ----------
        X : np.ndarray, shape (N, D)

        Returns
        -------
        np.ndarray, shape (N, D + 11)
        """
        if not self.fitted:
            raise RuntimeError("FeatureAugmentor must be fit() before transform()")

        derived = self._extract_derived(X)
        # Z-score normalize using training statistics
        derived = (derived - self.mean_) / self.std_

        return np.concatenate([X, derived], axis=1).astype(np.float32)

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        """Fit on X_train and return augmented features."""
        self.fit(X_train)
        return self.transform(X_train)

    @property
    def output_dim(self) -> int:
        """Total output feature dimension."""
        if self.input_dim_ is None:
            return 0
        return self.input_dim_ + self.N_DERIVED

