"""Precursor Event Router (PER) -- Section 4.1 of the paper.

The router identifies a subset of precursor events (mediators) ``M`` from the observed
event stream ``E``. It consists of three blocks:

    4.1.1 Event Transition Matrix Generation   -> EventTransitionMatrix
    4.1.2 Multi-view Entropy Path Routing      -> SoftDijkstraRouter
    4.1.3 Graph Generator                      -> see ``graphs.py``

Correspondence with the paper:

    Eq.(2)  T_h = dist(e_i, e_j), T_s = f_Theta(v_i, v_j), T_o = H(I, J)
            T_ij = ([T_h, T_o, T_s] + eps)^-1 in R^3,  T in R^{|E| x |E| x 3}
    Eq.(3)  log P(Pi) = sum_{(i,j) in Pi} log(T_ij)
    Eq.(11) L_PER = w_trans * sum log(T_ij) + w_len * Length(Pi)

Two notes on howambiguities in the paper are resolved, both configurable:

* Eq.(2) applies a single inverse to ``[T_h, T_o, T_s]``, so all three quantities must be
  "lower is more likely to transform". ``T_h`` is a distance and ``T_o`` a joint entropy,
  which already satisfy this, but Section 4.1.1 describes ``T_s`` as a *similarity*
  ("a higher similarity indicates a higher likelihood of transformation"). The semantic
  score is therefore implemented as a semantic **distance** ``1 - cos``, which keeps the
  stated intent while remaining consistent with the form of Eq.(2).
* Eq.(11) is introduced as a path quality *score* that is maximised, yet Eq.(12) adds it
  to the loss. It is implemented here as a quantity to minimise: the accumulated
  transition cost (equal to ``-sum log T_ij``) plus a penalty on the path length.
"""

import logging as log
import math
import os
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF = -1e9
VIEW_NAMES = ('structural', 'co_occurrence', 'semantic')


# ----------------------------------------------------------------------------------
# 4.1.1 Event Transition Matrix Generation
# ----------------------------------------------------------------------------------
def cameo_shortest_path(event_codes, parent_of):
    """Structural score ``T_h``: shortest path distance in the CAMEO hierarchy.

    Appendix D treats the taxonomy as an undirected graph in which every code node is
    connected to its parent and children, e.g. dist("17.2", "17.2.3") = 1 while the
    distance to "02.4" is substantially larger.

    Args:
        event_codes: ordered list of event codes (the node order of the matrices).
        parent_of: {code: parent_code} for every non-root code.
    Returns:
        float32 array [N, N] of hop distances. Unreachable pairs fall back to the
        diameter plus one so that the matrix stays finite.
    """
    index = {code: i for i, code in enumerate(event_codes)}
    n = len(event_codes)
    adjacency = [[] for _ in range(n)]
    for child, parent in parent_of.items():
        if child in index and parent in index:
            i, j = index[child], index[parent]
            adjacency[i].append(j)
            adjacency[j].append(i)

    dist = np.full((n, n), -1, dtype=np.int32)
    for src in range(n):
        dist[src, src] = 0
        queue = deque([src])
        while queue:
            cur = queue.popleft()
            for nxt in adjacency[cur]:
                if dist[src, nxt] < 0:
                    dist[src, nxt] = dist[src, cur] + 1
                    queue.append(nxt)
    finite = dist[dist >= 0]
    fallback = (finite.max() + 1) if finite.size else 1
    dist[dist < 0] = fallback
    return dist.astype(np.float32)


def joint_entropy_score(series, window=7, eps=1e-8):
    """Co-occurrence score ``T_o``: joint entropy ``H(I, J)`` of two occurrence variables.

    ``I`` and ``J`` indicate whether events ``e_i`` and ``e_j`` occur inside a sliding
    window. Appendix C sets the window size to 7 days.

    Args:
        series: [N, T] occurrence counts of every event over time.
        window: window size in days used to binarise occurrences.
    Returns:
        float32 array [N, N] of joint entropies in nats.
    """
    counts = np.asarray(series, dtype=np.float32)
    if counts.ndim != 2:
        raise ValueError('series must be [N, T], got {}'.format(counts.shape))
    n, total = counts.shape
    if window > 1:
        kernel = np.ones(window, dtype=np.float32)
        rolled = np.stack([np.convolve(counts[i], kernel, mode='valid') for i in range(n)])
    else:
        rolled = counts
    occ = (rolled > 0).astype(np.float32)          # [N, W]
    w = occ.shape[1]
    if w == 0:
        raise ValueError('Time series shorter than the co-occurrence window')

    p1 = occ.mean(axis=1, keepdims=True)           # P(I = 1)
    p11 = (occ @ occ.T) / w                        # P(I = 1, J = 1)
    p10 = p1 - p11
    p01 = p1.T - p11
    p00 = 1.0 - p11 - p10 - p01

    entropy = np.zeros((n, n), dtype=np.float32)
    for joint in (p11, p10, p01, p00):
        joint = np.clip(joint, eps, 1.0)
        entropy -= joint * np.log(joint)
    return entropy.astype(np.float32)


def load_semantic_embeddings(event_codes, descriptions, cache_path=None,
                             model_name='all-MiniLM-L6-v2'):
    """Return the description embeddings ``v`` of Eq.(2) as a float32 array [N, d].

    Appendix C specifies a pre-trained Sentence-BERT model (``all-MiniLM-L6-v2``). When
    ``sentence-transformers`` is unavailable the function falls back to a deterministic
    character n-gram TF-IDF representation so that the pipeline still runs; a warning is
    emitted because the fallback does not reproduce the reported numbers.
    """
    texts = [descriptions.get(code, code) for code in event_codes]

    if cache_path and os.path.exists(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        if list(cached['codes']) == list(event_codes):
            log.info('Loaded cached semantic embeddings from %s', cache_path)
            return cached['embeddings'].astype(np.float32)

    try:
        from sentence_transformers import SentenceTransformer
        log.info('Encoding %d event descriptions with Sentence-BERT (%s)',
                 len(texts), model_name)
        encoder = SentenceTransformer(model_name)
        embeddings = np.asarray(encoder.encode(texts, show_progress_bar=False),
                                dtype=np.float32)
    except ImportError:
        log.warning('sentence-transformers is not installed. Falling back to a character '
                    'n-gram TF-IDF representation for the semantic score; install '
                    'sentence-transformers to reproduce the paper.')
        embeddings = _char_ngram_embeddings(texts)

    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or '.', exist_ok=True)
        np.savez(cache_path, codes=np.asarray(event_codes, dtype=object),
                 embeddings=embeddings)
    return embeddings.astype(np.float32)


class SemanticSimilarity(nn.Module):
    """The learnable semantic similarity function ``f_Theta`` of Eq.(2).

    The description embeddings are projected by a trainable matrix before the cosine is
    taken, which is what makes ``L_PER`` able to optimise the PER module: without any
    learnable parameter the transition matrix would be a constant and Eq.(11) could not
    influence training. The projection is initialised to the identity so that the initial
    behaviour matches the raw Sentence-BERT cosine.

    The module returns a semantic **distance** ``(1 - cos) / 2 in [0, 1]`` for consistency
    with the single inverse of Eq.(2) (see the module docstring).
    """

    def __init__(self, embeddings, proj_dim=None):
        super().__init__()
        embeddings = torch.as_tensor(embeddings, dtype=torch.float)
        self.register_buffer('embeddings', embeddings, persistent=False)
        dim = embeddings.shape[1]
        proj_dim = proj_dim or dim
        self.proj = nn.Linear(dim, proj_dim, bias=False)
        with torch.no_grad():
            if proj_dim == dim:
                self.proj.weight.copy_(torch.eye(dim))
            else:
                nn.init.orthogonal_(self.proj.weight)

    def forward(self):
        projected = F.normalize(self.proj(self.embeddings), dim=-1, eps=1e-8)
        similarity = (projected @ projected.t()).clamp(-1.0, 1.0)
        return (1.0 - similarity) * 0.5


def _char_ngram_embeddings(texts, n=3):
    vocabulary = {}
    rows = []
    for text in texts:
        text = text.lower()
        grams = [text[i:i + n] for i in range(max(len(text) - n + 1, 1))]
        counter = {}
        for gram in grams:
            idx = vocabulary.setdefault(gram, len(vocabulary))
            counter[idx] = counter.get(idx, 0) + 1
        rows.append(counter)
    matrix = np.zeros((len(texts), len(vocabulary)), dtype=np.float32)
    for i, counter in enumerate(rows):
        for idx, value in counter.items():
            matrix[i, idx] = value
    document_frequency = (matrix > 0).sum(axis=0, keepdims=True)
    idf = np.log((1.0 + len(texts)) / (1.0 + document_frequency)) + 1.0
    return matrix * idf


class EventTransitionMatrix(nn.Module):
    """Eq.(2) event transition matrix ``T in R^{N x N x 3}``.

    The structural and co-occurrence scores are properties of the event vocabulary rather
    than of a training batch, so they are computed once and stored as buffers. The
    semantic score is produced by the learnable ``f_Theta``, which keeps the whole router
    differentiable with respect to the PER parameters.
    """

    def __init__(self, event_codes, parent_of, descriptions, series,
                 window=7, eps=1e-2, cache_path=None, views=VIEW_NAMES,
                 model_name='all-MiniLM-L6-v2', proj_dim=None):
        super().__init__()
        self.event_codes = list(event_codes)
        self.views = tuple(views)
        self.eps = eps
        n = len(self.event_codes)

        structural = cameo_shortest_path(self.event_codes, parent_of)
        co_occurrence = joint_entropy_score(series, window=window)
        for name, matrix in (('structural', structural), ('co_occurrence', co_occurrence)):
            if matrix.shape != (n, n):
                raise ValueError('{} score has shape {}, expected {}'.format(
                    name, matrix.shape, (n, n)))
            # Scale each view to a comparable range so that no single view dominates the
            # inverse in Eq.(2) purely because of its unit.
            tensor = torch.from_numpy(matrix)
            self.register_buffer(name, tensor / tensor.max().clamp_min(1e-6),
                                 persistent=False)

        embeddings = load_semantic_embeddings(self.event_codes, descriptions,
                                              cache_path=cache_path, model_name=model_name)
        self.semantic_fn = SemanticSimilarity(embeddings, proj_dim=proj_dim)

    @property
    def num_events(self):
        return len(self.event_codes)

    def _view(self, name):
        return self.semantic_fn() if name == 'semantic' else getattr(self, name)

    def scores(self, drop_view=None):
        """Return the stacked scores [N, N, V], optionally ablating one view."""
        selected = [name for name in self.views if name != drop_view]
        if not selected:
            raise ValueError('At least one transition view must remain')
        return torch.stack([self._view(name) for name in selected], dim=-1)

    def forward(self, drop_view=None):
        """Eq.(2): T = ([T_h, T_o, T_s] + eps)^-1."""
        return torch.reciprocal(self.scores(drop_view) + self.eps)

    def transition_cost(self, drop_view=None):
        """Per-view edge cost used by the router.

        Eq.(3) maximises ``sum log T_ij``, which is equivalent to minimising
        ``-sum log T_ij = sum log(s_ij + eps)``. That quantity is negative for normalised
        scores, and a negative edge cost would make the shortest path degenerate towards
        longer and longer walks. The cost is therefore shifted by the constant
        ``-log(eps)``:

            c_ij = log(s_ij + eps) - log(eps) = log(1 + s_ij / eps) >= 0

        The shift is identical for every edge, so it preserves the ranking of paths of the
        same length and only adds a per-hop penalty, which is exactly the role of the
        length term in Eq.(11).
        """
        return torch.log1p(self.scores(drop_view) / self.eps)


# ----------------------------------------------------------------------------------
# 4.1.2 Multi-view Entropy Path Routing
# ----------------------------------------------------------------------------------
class SoftDijkstraRouter(nn.Module):
    """Differentiable shortest-path routing with an entropy-smoothed min operator.

    Following Mensch and Blondel [25], the hard ``min`` of the dynamic program is replaced
    by its entropy-regularised counterpart

        min_Omega(x) = -gamma * logsumexp(-x / gamma),

    which makes the search end-to-end differentiable and induces a distribution over
    paths. Instead of relying on nested autograd to recover the optimal path, the node
    visitation marginals are computed in closed form by a forward-backward pass, which is
    numerically stable in log space and differentiable in a single pass.

    Target events (the rare events ``R``) are absorbing states, so paths that reach a
    rare event early are not penalised for the remaining steps.
    """

    def __init__(self, max_steps=4, gamma=0.1):
        super().__init__()
        self.max_steps = max_steps
        self.gamma = gamma

    def forward(self, cost, target_mask, source_weight=None):
        """Route from the observed events towards the rare events.

        Args:
            cost: [N, N] or [N, N, V] non-negative edge costs (``-log T``).
            target_mask: [N] boolean mask of the target rare events ``R``.
            source_weight: optional [N] non-negative weights of the path start nodes.
        Returns:
            dict with
                ``visit``[N] (or [N, V]) node visitation marginals in [0, 1]
                ``path_cost``  scalar soft shortest-path cost (the transition term)
                ``path_len``   scalar expected path length before absorption
        """
        if cost.dim() == 2:
            cost = cost.unsqueeze(-1)
        n, _, views = cost.shape
        device = cost.device

        target = target_mask.to(device).bool()
        if target.all() or not target.any():
            raise ValueError('target_mask must select a strict non-empty subset')

        # log w_ij = -c_ij / gamma, with self-loops removed for non-target nodes and
        # target nodes turned into absorbing states.
        log_w = (-cost / self.gamma).permute(2, 0, 1).contiguous()      # [V, N, N]
        eye = torch.eye(n, dtype=torch.bool, device=device)
        log_w = log_w.masked_fill(eye.unsqueeze(0), NEG_INF)
        absorbing = torch.where(eye, torch.zeros_like(log_w[0]),
                                torch.full_like(log_w[0], NEG_INF))
        log_w = torch.where(target.view(1, n, 1), absorbing.unsqueeze(0), log_w)

        # Backward messages: log b_k(i) is the log weight of reaching R from node i
        # within the remaining steps.
        log_b = [torch.where(target, torch.zeros(n, device=device),
                torch.full((n,), NEG_INF, device=device)).expand(views, n)]
        for _ in range(self.max_steps):
            log_b.append(torch.logsumexp(log_w + log_b[-1].unsqueeze(1), dim=2))
        log_b = log_b[::-1]# index by step

        # Forward messages: log f_k(i) is the log weight of arriving at node i at step k.
        if source_weight is None:
            source_weight = (~target).float()
        source_weight = source_weight.to(device).clamp_min(0)
        if source_weight.sum() <= 0:
            raise ValueError('source_weight must contain a positive entry')
        log_f = [torch.log(source_weight / source_weight.sum() + 1e-12).expand(views, n)]
        for _ in range(self.max_steps):
            log_f.append(torch.logsumexp(log_f[-1].unsqueeze(2) + log_w, dim=1))

        log_z = torch.logsumexp(log_f[0] + log_b[0], dim=1, keepdim=True)   # [V, 1]

        # Node visitation marginals aggregated over the steps of the path.
        visit = torch.zeros(views, n, device=device)
        not_absorbed = []
        for step in range(self.max_steps + 1):
            marginal = torch.exp(log_f[step] + log_b[step] - log_z)
            visit = visit + marginal
            not_absorbed.append((marginal * (~target).float()).sum(dim=1))
        visit = visit.clamp(0.0, 1.0)

        path_cost = (-self.gamma * log_z.squeeze(1))# [V]
        path_len = torch.stack(not_absorbed, dim=0).sum(dim=0)         # [V]
        return {'visit': visit.t().contiguous(),# [N, V]
                'path_cost': path_cost.mean(),
                'path_len': path_len.mean()}


class PrecursorEventRouter(nn.Module):
    """Section 4.1: select the mediator events ``M`` and expose the ``L_PER`` terms.

    A precursor event must satisfy the three criteria of Section 3.1. Criteria (1) and (2)
    are enforced by routing over the transition matrix towards the rare events, while
    criterion (3), ``lambda > 10%``, restricts the candidate pool. Candidates are disjoint
    from the rare events by construction, so ``M and R`` never intersect.
    """

    def __init__(self, transition, candidate_mask, target_mask, num_mediators=64,
                 max_steps=4, gamma=0.1, drop_view=None, random_routing=False,
                 w_trans=1.0, w_len=1e-2):
        super().__init__()
        self.transition = transition
        self.router = SoftDijkstraRouter(max_steps=max_steps, gamma=gamma)
        self.drop_view = drop_view
        self.random_routing = random_routing
        self.w_trans = w_trans
        self.w_len = w_len

        candidate_mask = candidate_mask.bool()
        target_mask = target_mask.bool()
        if bool((candidate_mask & target_mask).any()):
            raise ValueError('Mediator candidates must be disjoint from the rare events')
        self.register_buffer('candidate_mask', candidate_mask, persistent=False)
        self.register_buffer('target_mask', target_mask, persistent=False)

        available = int(candidate_mask.sum().item())
        if available == 0:
            raise ValueError('No mediator candidate satisfies lambda > 10%')
        self.num_mediators = min(num_mediators, available)
        if self.num_mediators < num_mediators:
            log.warning('Only %d mediator candidates available, using all of them',
                        available)

    def forward(self):
        """Returns (mediator_index [K], mediator_weight [K], per_loss, info)."""
        cost = self.transition.transition_cost(self.drop_view)
        routed = self.router(cost, self.target_mask)
        # Aggregate the views: a node is a precursor if any view routes through it.
        importance = routed['visit'].mean(dim=-1)

        candidates = torch.nonzero(self.candidate_mask, as_tuple=False).squeeze(-1)
        candidate_scores = importance[candidates]
        if self.random_routing:
            # Ablation "Random routing": keep the pool but shuffle the ranking.
            candidate_scores = torch.rand_like(candidate_scores)

        topk = torch.topk(candidate_scores, k=self.num_mediators)
        mediator_index = candidates[topk.indices]
        # Straight-through weights keep the router in the computational graph.
        weight = candidate_scores[topk.indices]
        weight = weight / weight.detach().clamp_min(1e-8)

        per_loss = self.w_trans * routed['path_cost'] + self.w_len * routed['path_len']
        info = {'path_cost': routed['path_cost'].detach(),
                'path_len': routed['path_len'].detach(),
                'importance': importance.detach()}
        return mediator_index, weight, per_loss, info
