"""Adaptive Information Regularizer (AIR) -- Section 4.3 of the paper.

Lemma 2 approximates the probabilistic process of Eq.(1) by an adaptively conditioned
information bottleneck Lagrangian

    min  I(X_{0:t}; M_{t:t+dt}, E_m) - I(X_{0:t}; E_m) - gamma * I(M_{t:t+dt}; Y_{t+dt})
         |________________ (a) ______||____ (b) ____|   |________ (c) ________|

whose tractable objective is

    L_AIR = zeta_1 * E[ KL( p(M|X_{0:t}, E_m) || p(M|E_m) ) ]      <- upper bound of (a)-(b)
          + zeta_2 * E[ ||X_{0:t} - X_hat_{0:t}||^2 ]              <- lower bound of (b)
          - zeta_3 * E[ log p(Y_{t+dt} | M_{t:t+dt}) ]             <- lower bound of (c)

Implementation follows the paper exactly:

*``(a)-(b)`` equals the conditional mutual information ``I(X; M | E_m)``. Both the
  posterior and the prior are assumed Gaussian, so the closed-form analytical KL is used.
  The posterior is conditioned on the raw series **and** on ``E_m``, whereas the prior only
  sees ``E_m``; the divergence therefore measures the information about the gate that is
  not already carried by the compressed representation.
* ``(b)`` is a masked autoencoder MSE: the series is split into patches along the time
  axis, most of them are masked (Appendix C uses a 75% masking ratio), and ``E_m`` computed
  from the masked input must reconstruct the *whole* series.
* ``(c)`` is a negative log-likelihood, which is equivalent to binary cross-entropy.
"""

import logging as log

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-8


class GaussianConditional(nn.Module):
    """The Gaussian posterior ``p(M|X, E_m)`` and prior ``p(M|E_m)`` of the (a)-(b) term."""

    def __init__(self, feature_dim, series_dim, hidden_dim=64):
        super().__init__()
        self.posterior = nn.Sequential(
            nn.Linear(feature_dim + series_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 2))
        self.prior = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 2))

    @staticmethod
    def _split(params):
        mu = params[..., 0]
        logvar = params[..., 1].clamp(-8.0, 8.0)
        return mu, logvar

    def forward(self, features, series):
        """features: [B, K, d] (``E_m``); series: [B, K, T] (the raw mediator series)."""
        mu_q, logvar_q = self._split(self.posterior(torch.cat([features, series], dim=-1)))
        mu_p, logvar_p = self._split(self.prior(features))
        return (mu_q, logvar_q), (mu_p, logvar_p)

    @staticmethod
    def kl_divergence(posterior, prior):
        """Closed-form KL between two diagonal Gaussians, averaged over the batch."""
        mu_q, logvar_q = posterior
        mu_p, logvar_p = prior
        kl = 0.5 * (logvar_p - logvar_q
                    + (logvar_q - logvar_p).exp()
                    + (mu_q - mu_p).pow(2) / logvar_p.exp().clamp_min(EPS)
                    - 1.0)
        return kl.sum(dim=-1).mean()

    @staticmethod
    def standard_kl(posterior):
        """KL against a fixed ``N(0, 1)`` prior, i.e. the standard (non-adaptive) bottleneck."""
        mu_q, logvar_q = posterior
        kl = 0.5 * (mu_q.pow(2) + logvar_q.exp() - logvar_q - 1.0)
        return kl.sum(dim=-1).mean()


class MaskedSeriesAutoencoder(nn.Module):
    """The masked autoencoder behind the compressive term ``(b)``.

    The series of every event is divided into patches along the time axis; a fraction
    ``mask_ratio`` of the patches is replaced by a learnable mask token, and the encoded
    representation has to reconstruct the complete series.
    """

    def __init__(self, series_length, feature_dim, patch_size=8, mask_ratio=0.75,
                 hidden_dim=64):
        super().__init__()
        self.series_length = series_length
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.num_patches = (series_length + patch_size - 1) // patch_size
        if self.num_patches < 2:
            log.warning('patch_size=%d leaves only %d patch for a series of length %d, so '
                        'masking would remove the entire input. Reduce --patch_size or '
                        'increase the observation window.',
                        patch_size, self.num_patches, series_length)
        self.padded_length = self.num_patches * patch_size
        self.mask_token = nn.Parameter(torch.zeros(patch_size))
        self.decoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, series_length))

    def mask(self, series, generator=None):
        """Return the series with a random subset of its patches replaced."""
        batch, nodes, length = series.shape
        if length != self.series_length:
            raise ValueError('Expected series length {}, got {}'.format(
                self.series_length, length))
        pad = self.padded_length - length
        padded = F.pad(series, (0, pad)) if pad else series
        patches = padded.reshape(batch, nodes, self.num_patches, self.patch_size)

        num_masked = max(1, int(round(self.num_patches * self.mask_ratio)))
        noise = torch.rand(batch, nodes, self.num_patches, device=series.device,
                           generator=generator)
        threshold = noise.topk(num_masked, dim=-1, largest=False).values[..., -1:]
        keep = (noise > threshold).to(series.dtype).unsqueeze(-1)

        masked = patches * keep + self.mask_token.view(1, 1, 1, -1) * (1.0 - keep)
        masked = masked.reshape(batch, nodes, self.padded_length)
        return masked[..., :length]

    def reconstruction_loss(self, features, target):
        """MSE between the decoded series and the original (unmasked) series."""
        return F.mse_loss(self.decoder(features), target)


class AdaptiveInformationRegularizer(nn.Module):
    """Eq.(12): assemble the three terms of ``L_AIR``.

    Args:
        mode: ``'air'`` for the full adaptive regulariser, ``'ib'`` for a standard
            information bottleneck (fixed ``N(0, 1)`` prior, no conditioning) and
            ``'bce'`` for a plain binary cross-entropy objective. The latter two
            correspond to the "Standard IB loss" and "Standard BCE loss" ablations.
        pos_weight: optional positive-class weight. The paper argues against static
            re-balancing, so it defaults to ``None``; it is kept only to allow an explicit
            comparison against that practice.
    """

    def __init__(self, feature_dim, series_length, patch_size=8, mask_ratio=0.75,
                 hidden_dim=64, zeta1=1e-2, zeta2=1.0, zeta3=1.0, mode='air',
                 pos_weight=None):
        super().__init__()
        self.zeta1, self.zeta2, self.zeta3 = zeta1, zeta2, zeta3
        self.mode = mode
        self.conditional = GaussianConditional(feature_dim, series_length, hidden_dim)
        self.autoencoder = MaskedSeriesAutoencoder(series_length, feature_dim,
                                                   patch_size, mask_ratio, hidden_dim)
        if pos_weight is None:
            self.register_buffer('pos_weight', None, persistent=False)
        else:
            self.register_buffer('pos_weight', torch.as_tensor(float(pos_weight)),
                                 persistent=False)

    def prediction_loss(self, logits, target):
        """The ``(c)`` term: negative log-likelihood, i.e. binary cross-entropy."""
        return F.binary_cross_entropy_with_logits(
            logits, target.to(logits.dtype), pos_weight=self.pos_weight)

    def forward(self, logits, target, features=None, series=None, masked_features=None):
        """Compute ``L_AIR`` and its individual terms.

        Args:
            logits: [B, |R|] predictions of the rare events.
            target: [B, |R|] binary labels.
            features: [B, K, d] ``E_m`` obtained from the unmasked input.
            series: [B, K, T] raw series of the precursor events.
            masked_features: [B, K, d] ``E_m`` obtained from the masked input, used by the
                compressive term. Falls back to ``features`` when not provided.
        """
        prediction = self.prediction_loss(logits, target)
        terms = {'prediction': prediction.detach()}
        total = self.zeta3 * prediction

        if self.mode == 'bce' or features is None or series is None:
            terms['kl'] = torch.zeros((), device=logits.device)
            terms['reconstruction'] = torch.zeros((), device=logits.device)
            return total, terms

        posterior, prior = self.conditional(features, series)
        if self.mode == 'ib':
            kl = self.conditional.standard_kl(posterior)
        else:
            kl = self.conditional.kl_divergence(posterior, prior)

        source = masked_features if masked_features is not None else features
        reconstruction = self.autoencoder.reconstruction_loss(source, series)

        total = total + self.zeta1 * kl + self.zeta2 * reconstruction
        terms['kl'] = kl.detach()
        terms['reconstruction'] = reconstruction.detach()
        return total, terms
