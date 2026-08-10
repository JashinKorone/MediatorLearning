"""Sanity checks for the Mediator Learning implementation.

No real data is required: a synthetic event vocabulary is built from the CAMEO taxonomy
and random occurrence series. The checks cover

  - Eq.(4)   node embedding shapes and the completeness of the Fourier basis
  - Eq.(2)   the three transition views, including the values quoted in Appendix D
  - Eq.(3)   Soft-Dijkstra visitation marginals stay in [0, 1] and M and R = {}
  - Eq.(11)  L_PER produces gradients for the learnable semantic function f_Theta
  - Eq.(5-10) forward pass of CHG, gate range, and per-rare-event logits
  - Eq.(12)  all three AIR terms are finite and differentiable
  - Table 3  everyablation variant runs with finite gradients

Usage:
    cd src && python -m tests.test_mediator
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from air import GaussianConditional
from cameo import build_taxonomy, fetch_codebook, load_taxonomy, save_taxonomy
from mediator import ABLATIONS, MediatorLearning
from nbeats import NodeEmbedding, SeasonalityBlock
from per import EventTransitionMatrix, PrecursorEventRouter, cameo_shortest_path

WINDOW = 64
TAXONOMY_DIR = os.environ.get('CAMEO_DIR', os.path.join('..', 'data'))


def _taxonomy():
    """Load the taxonomy, building it from the codebook on first use."""
    try:
        return load_taxonomy(TAXONOMY_DIR)
    except FileNotFoundError:
        codebook = fetch_codebook(TAXONOMY_DIR)
        save_taxonomy(TAXONOMY_DIR, *build_taxonomy(codebook))
        return load_taxonomy(TAXONOMY_DIR)


def _synthetic_setup(seed=0, total_days=400):
    roots, bases, leaves, parent_of, descriptions = _taxonomy()
    codes = roots + bases + leaves
    rng = np.random.default_rng(seed)
    # Occurrence rates spanning the R1/R2/R3 bands and the precursor pool (lambda > 10%).
    rates = rng.choice([0.005, 0.03, 0.07, 0.4], size=len(codes), p=[.2, .2, .2, .4])
    series = (rng.random((len(codes), total_days)) < rates[:, None]).astype(np.float32)
    occurrence = series.mean(axis=1)
    rare_index = np.flatnonzero(occurrence <= 0.10)
    candidate_index = np.flatnonzero(occurrence > 0.10)
    return codes, parent_of, descriptions, series, rare_index, candidate_index


def test_seasonality_basis_is_complete():
    """The Fourier basis must contain both cosine and sine harmonics."""
    block = SeasonalityBlock(WINDOW, num_harmonics=4, hidden_dim=8)
    basis = block.basis
    assert basis.shape == (8, WINDOW)
    cos_part, sin_part = basis[:4], basis[4:]
    assert not torch.allclose(cos_part, sin_part), 'cosine family duplicated'
    # sin(0) is identically zero while cos(0) is identically one.
    assert torch.allclose(sin_part[0], torch.zeros(WINDOW))
    assert torch.allclose(cos_part[0], torch.ones(WINDOW))
    print('[Eq.4] Fourier basis contains both cos and sin harmonics')


def test_node_embedding_shape():
    module = NodeEmbedding(WINDOW, out_dim=64)
    x = torch.randn(3, 17, WINDOW)
    assert module(x).shape == (3, 17, 64)
    assert module(x[0]).shape == (17, 64)
    print('[Eq.4] NodeEmbedding output shape OK')


def test_structural_score_matches_appendix_d():
    """Appendix D: dist("17.2", "17.2.3") = 1, while the distance to "02.4" is larger."""
    roots, bases, leaves, parent_of, _ = _taxonomy()
    codes = roots + bases + leaves
    index = {c: i for i, c in enumerate(codes)}
    dist = cameo_shortest_path(codes, parent_of)
    near = dist[index['172'], index['1723']]
    far = dist[index['172'], index['024']]
    assert near == 1.0, near
    assert far > near, (far, near)
    assert np.allclose(dist, dist.T) and np.all(np.diag(dist) == 0)
    print('[Eq.2] structural score: dist(17.2, 17.2.3)={:.0f}, dist(17.2, 02.4)={:.0f}'
          .format(near, far))


def test_router_and_per_loss():
    codes, parent_of, descriptions, series, rare_index, candidate_index = _synthetic_setup()
    transition = EventTransitionMatrix(codes, parent_of, descriptions, series,
                                       cache_path=None)
    scores = transition.scores()
    assert scores.shape == (len(codes), len(codes), 3)
    assert torch.isfinite(transition()).all()

    candidate_mask = torch.zeros(len(codes), dtype=torch.bool)
    candidate_mask[torch.as_tensor(candidate_index)] = True
    target_mask = torch.zeros(len(codes), dtype=torch.bool)
    target_mask[torch.as_tensor(rare_index)] = True

    router = PrecursorEventRouter(transition, candidate_mask, target_mask,
                                 num_mediators=32)
    mediator_index, weight, per_loss, info = router()
    assert mediator_index.numel() == 32
    assert not bool(target_mask[mediator_index].any()), 'M and R must be disjoint'
    importance = info['importance']
    assert float(importance.min()) >= 0.0 and float(importance.max()) <= 1.0

    per_loss.backward()
    grad = transition.semantic_fn.proj.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.norm() > 0, \
        'L_PER must produce gradients for the learnable f_Theta'
    print('[Eq.3/11] router: visit in [{:.3f}, {:.3f}], L_PER={:.4f}, '
          'f_Theta grad norm={:.3e}'.format(float(importance.min()),
                                            float(importance.max()),
                                            per_loss.item(), grad.norm().item()))


def test_gaussian_kl_is_zero_for_identical_distributions():
    mu = torch.randn(2, 5)
    logvar = torch.randn(2, 5).clamp(-2, 2)
    kl = GaussianConditional.kl_divergence((mu, logvar), (mu.clone(), logvar.clone()))
    assert torch.allclose(kl, torch.zeros(()), atol=1e-6), kl
    print('[Eq.12] closed-form Gaussian KL vanishes for identical distributions')


def _build_model(ablation='none', num_mediators=24):
    codes, parent_of, descriptions, series, rare_index, candidate_index = _synthetic_setup()
    model = MediatorLearning(
        event_codes=codes, parent_of=parent_of, descriptions=descriptions, series=series,
        rare_index=rare_index, candidate_index=candidate_index, window=WINDOW,
        node_dim=32, hidden_dim=32, id_dim=16, num_mediators=num_mediators,
        num_harmonics=4, generic_dim=8, patch_size=8, ablation=ablation)
    x = torch.rand(2, len(codes), WINDOW).round()
    y = torch.randint(0, 2, (2, len(rare_index))).float()
    return model, x, y


def test_forward_backward(ablation='none'):
    torch.manual_seed(0)
    model, x, y = _build_model(ablation)
    model.train()
    out = model(x)
    assert out['logits'].shape == (2, model.num_rare), out['logits'].shape
    assert torch.isfinite(out['logits']).all()
    if out['gate'] is not None and ablation != 'non_hierarchical':
        gate = out['gate'].detach()
        assert float(gate.min()) >= 0.0 and float(gate.max()) <= 1.0, 'gate out of (0, 1)'

    total, terms = model.loss(out, y)
    assert torch.isfinite(total), total
    total.backward()
    for name, param in model.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), 'non-finite grad in {}'.format(name)

    print('[{:<16}] loss={:.4f} (pred={:.4f} kl={:.4f} recon={:.4f} per={:.4f})'.format(
        ablation, total.item(), terms['prediction'].item(), terms['kl'].item(),
        terms['reconstruction'].item(), terms['per'].item()))


def test_masking_ratio():
    torch.manual_seed(0)
    model, x, _ = _build_model()
    masked = model.air.autoencoder.mask(x)
    changed = (masked != x).any(dim=-1).float().mean().item()
    assert masked.shape == x.shape
    print('[Eq.12] masked autoencoder: {:.0%} of the series rows altered '
          '(mask ratio {:.0%} of patches)'.format(changed, model.air.autoencoder.mask_ratio))


def test_eval_mode_is_deterministic():
    torch.manual_seed(0)
    model, x, _ = _build_model()
    model.eval()
    with torch.no_grad():
        first, second = model(x)['logits'], model(x)['logits']
    assert torch.allclose(first, second), 'evaluation must not depend on gate sampling'
    print('[Eq.8] evaluation uses the mean gate and is deterministic')


if __name__ == '__main__':
    torch.manual_seed(0)
    test_seasonality_basis_is_complete()
    test_node_embedding_shape()
    test_structural_score_matches_appendix_d()
    test_gaussian_kl_is_zero_for_identical_distributions()
    test_router_and_per_loss()
    test_masking_ratio()
    test_eval_mode_is_deterministic()
    print()
    for name in ABLATIONS:
        test_forward_backward(name)
    print('\nOK')
