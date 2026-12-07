import numpy as np
import torch
import torch.nn.functional as F
from sklearn.base import BaseEstimator, ClassNamePrefixFeaturesOutMixin, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from dataclasses import dataclass


@dataclass
class Rocket2D(ClassNamePrefixFeaturesOutMixin, TransformerMixin, BaseEstimator):
    """ROCKET style random 3x3 convolutions x dilations -> PPV features.

    Parameters
    ----------
    num_features : int
        Output dimension. Must be divisible by ``len(dilations)``; the number of
        kernels is ``num_features // len(dilations)`` (1002 -> 334 kernels x 3 dilations).
    dilations : tuple of int
        Dilations each kernel is applied with ("same" zero padding).
    channels_last : bool
        Input layout: True for (N, H, W, C), False for (N, C, H, W).
    batch_size : int
        Images per GPU batch in ``transform``.
    device : str or None
        Torch device; defaults to CUDA when available.
    random_state : int or None
        Seed for kernels, channel subsets and bias sampling.
    """

    num_features: int = 1002
    dilations: tuple[int, ...] = (1, 2, 4)
    channels_last: bool = True
    batch_size: int = 128
    device: str | None = None
    random_state: int | None = None

    def _device(self):
        return torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def _to_nchw(self, X):
        X = np.asarray(X)
        if X.ndim != 4:
            raise ValueError(f"Expected 4D image array, got shape {X.shape}")
        if self.channels_last:
            X = X.transpose(0, 3, 1, 2)
        return X

    def fit(self, X, y=None):
        n_dil = len(self.dilations)
        if self.num_features % n_dil:
            raise ValueError(f"num_features={self.num_features} must be divisible by len(dilations)={n_dil}")
        X = self._to_nchw(X)
        n, c = X.shape[:2]
        k = self.num_features // n_dil
        rng = np.random.default_rng(self.random_state)

        W = rng.standard_normal((k, c, 3, 3)).astype(np.float32)
        for i in range(k):  # random channel mix
            chans = rng.choice(c, size=rng.integers(1, c + 1), replace=False)
            mask = np.zeros(c, dtype=bool)
            mask[chans] = True
            W[i, ~mask] = 0
            W[i, mask] -= W[i, mask].mean()

        Wt = torch.from_numpy(W).to(self._device())
        self.weights_ = W
        self.biases_ = np.stack([self._random_biases(X, Wt, d, rng) for d in self.dilations])  # (n_dil, k)
        self.n_features_in_ = c
        self._n_features_out = self.num_features
        return self

    @torch.inference_mode()
    def _random_biases(self, X, Wt, d, rng):
        """Bias i = kernel i's output at a random pixel of a random training image."""
        k, c = Wt.shape[:2]
        xs = torch.as_tensor(X[rng.integers(len(X), size=k)], dtype=torch.float32, device=Wt.device)  # (k, c, H, W)
        # Grouped conv applies kernel i to image i only.
        out = F.conv2d(xs.reshape(1, k * c, *xs.shape[2:]), Wt, padding=d, dilation=d, groups=k).reshape(k, -1)
        pix = torch.as_tensor(rng.integers(out.shape[1], size=k), device=Wt.device)
        return out[torch.arange(k, device=Wt.device), pix].cpu().numpy()

    def transform(self, X):
        check_is_fitted(self, "weights_")
        X = self._to_nchw(X)
        dev = self._device()
        Wt = torch.from_numpy(self.weights_).to(dev)
        Bt = torch.from_numpy(self.biases_).to(dev)[:, None, :, None, None]  # (n_dil, 1, k, 1, 1)
        out = np.empty((X.shape[0], self.num_features), dtype=np.float32)
        with torch.inference_mode():
            for s in range(0, X.shape[0], self.batch_size):
                xb = torch.as_tensor(X[s : s + self.batch_size], dtype=torch.float32, device=dev)
                feats = [(F.conv2d(xb, Wt, padding=d, dilation=d) > Bt[j]).float().mean(dim=(2, 3)) for j, d in enumerate(self.dilations)]
                out[s : s + xb.shape[0]] = torch.cat(feats, dim=1).cpu().numpy()
        return out
