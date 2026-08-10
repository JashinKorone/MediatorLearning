"""Conditional Hierarchical Graph Network (CHG) -- Section 4.2 of the paper.

The module performs a two-stage, bottom-up conditional information propagation over the
heterogeneous graph that encodes observed events ``E``, precursor events ``M`` and target
rare events ``R``:

    Eq.(5)   A*_ij = ReLU(rho^T . Concat(H*_i, I_i, H*_j, I_j)),  * in {R, M, E}
    Eq.(6)   E_m = f_GCN(H^E, A^E)
    Eq.(7)   (alpha, beta) = Softplus[f_MLP(E_m)],  Beta-Bernoulli distribution
    Eq.(8)   p_i ~ Beta(alpha_i, beta_i),  M_i ~ Bernoulli(p_i)
    Eq.(9)   E_m_hat = M_{t:t+dt} (*) E_m
    Eq.(10)  E_r = f_GCN(E_m_hat, A^M),  y_pred = f_MLP(E_r) in (0, 1)

Two implementation notes, both configurable:

* Eq.(8) is made differentiable exactly as Section 4.2.2 prescribes: the Beta draw is
  replaced by its Kumaraswamy surrogate [20], whose inverse CDF is closed form, and the
  Bernoulli draw by Gumbel-Sigmoid (binary concrete) sampling.
* Eq.(10) propagates over ``A^M`` and therefore yields one vector per precursor event,
  while ``y_pred`` needs one probability per rare event. The readout follows the bottom-up
  structure of the hierarchy: a cross-level adjacency ``A^{M->R}`` is produced by the same
  generator as Eq.(5), which carries the mediator features to the rare-event level, where
  they are combined with ``H^R`` before the MLP classifier. The alternative reading -- that
  ``f_MLP`` maps a flattened mediator matrix directly to``|R|`` logits -- is available
  through ``readout='flat'``.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-8


# ----------------------------------------------------------------------------------
# Eq.(5) adaptive edge generator, and graph convolution
# ----------------------------------------------------------------------------------
class AdaptiveEdgeGenerator(nn.Module):
    """Eq.(5): build a dense adjacency from node embeddings and identity embeddings.

    ``rho`` is a trainable vector applied to ``Concat(H_i, I_i, H_j, I_j)``, and the ReLU
    keeps the adjacency non-negative and sparse.
    """

    def __init__(self, node_dim, id_dim):
        super().__init__()
        self.rho = nn.Linear(2 * (node_dim + id_dim), 1, bias=False)

    def forward(self, h_src, id_src, h_dst=None, id_dst=None):
        """h_*: [B, N, d] or [N, d]; id_*: [N, d_id]. Returns [B, N_src, N_dst]."""
        squeeze = h_src.dim() == 2
        if squeeze:
            h_src = h_src.unsqueeze(0)
        if h_dst is None:
            h_dst, id_dst = h_src, id_src
        elif h_dst.dim() == 2:
            h_dst = h_dst.unsqueeze(0)

        batch = h_src.shape[0]
        n_src, n_dst = h_src.shape[1], h_dst.shape[1]
        src = torch.cat([h_src, id_src.unsqueeze(0).expand(batch, -1, -1)], dim=-1)
        dst = torch.cat([h_dst, id_dst.unsqueeze(0).expand(batch, -1, -1)], dim=-1)

        # Split rho so that the pairwise concatenation never has to be materialised.
        dim = src.shape[-1]
        weight = self.rho.weight.squeeze(0)
        score = src @ weight[:dim]                       # [B, N_src]
        score = score.unsqueeze(2) + (dst @ weight[dim:]).unsqueeze(1)
        adjacency = F.relu(score)
        return adjacency.squeeze(0) if squeeze else adjacency


class GraphConv(nn.Module):
    """Symmetrically normalised dense graph convolution.

    The adjacency produced by Eq.(5) is dense and batch dependent, so a dense
    implementation is both simpler and faster here than a sparse message-passing kernel
    (``|E|`` is a few hundred).
    """

    def __init__(self, in_dim, out_dim, num_layers=2, dropout=0.2, residual=True):
        super().__init__()
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        dim = in_dim
        for _ in range(num_layers):
            self.layers.append(nn.Linear(dim, out_dim))
            self.norms.append(nn.LayerNorm(out_dim))
            dim = out_dim
        self.dropout = nn.Dropout(dropout)
        self.residual = residual
        self.shortcut = nn.Linear(in_dim, out_dim) if (residual and in_dim != out_dim) else None

    @staticmethod
    def normalize(adjacency):
        """D^-1/2 (A + I) D^-1/2 with a batch dimension."""
        if adjacency.dim() == 2:
            adjacency = adjacency.unsqueeze(0)
        n = adjacency.shape[-1]
        eye = torch.eye(n, device=adjacency.device, dtype=adjacency.dtype)
        adjacency = adjacency + eye
        degree = adjacency.sum(dim=-1).clamp_min(EPS).pow(-0.5)
        return adjacency * degree.unsqueeze(-1) * degree.unsqueeze(-2)

    def forward(self, x, adjacency):
        squeeze = x.dim() == 2
        if squeeze:
            x = x.unsqueeze(0)
        norm_adj = self.normalize(adjacency)
        if norm_adj.shape[0] == 1 and x.shape[0] > 1:
            norm_adj = norm_adj.expand(x.shape[0], -1, -1)

        out = x
        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            out = norm(layer(torch.bmm(norm_adj, out)))
            if i + 1 < len(self.layers):
                out = self.dropout(F.relu(out))
        if self.residual:
            skip = self.shortcut(x) if self.shortcut is not None else x
            out = out + skip
        return out.squeeze(0) if squeeze else out


# ----------------------------------------------------------------------------------
# 4.2.1 Beta-Bernoulli estimation and 4.2.2 differentiable sampler
# ----------------------------------------------------------------------------------
class BetaBernoulliHead(nn.Module):
    """Eq.(7): ``(alpha, beta) = Softplus[f_MLP(E_m)]``.

    Mixing the Beta and the Bernoulli distribution yields both the occurrence probability
    ``omega = alpha / (alpha + beta)`` and its confidence (governed by ``alpha + beta``),
    the latter being what makes the estimate useful for optimisation.
    """

    def __init__(self, in_dim, hidden_dim=64, min_concentration=0.1):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(),
                                 nn.Linear(hidden_dim, 2))
        self.min_concentration = min_concentration

    def forward(self, features):
        params = F.softplus(self.mlp(features)) + self.min_concentration
        alpha, beta = params[..., 0], params[..., 1]
        return alpha, beta

    @staticmethod
    def omega(alpha, beta):
        """Marginal Bernoulli probability of the Beta-Bernoulli mixture."""
        return alpha / (alpha + beta).clamp_min(EPS)

    @staticmethod
    def moments(alpha, beta):
        """Mean and variance of ``Beta(alpha, beta)``."""
        total = (alpha + beta).clamp_min(EPS)
        mean = alpha / total
        var = alpha * beta / (total.pow(2) * (total + 1.0).clamp_min(EPS))
        return mean, var


class DifferentiableSampler(nn.Module):
    """Eq.(8) made differentiable with Kumaraswamy and Gumbel-Sigmoid sampling.

    ``Kumaraswamy(a, b)`` closely approximates ``Beta(a, b)`` and has the closed-form
    inverse CDF ``x = (1 - (1 - u)^{1/b})^{1/a}``, so a reparameterised draw is available.
    The Bernoulli step then uses the binary concrete relaxation

        M = sigmoid((logit(p) + g_1 - g_2) / tau),   g ~ Gumbel(0, 1),

    which converges to a Bernoulli sample as ``tau -> 0`` while staying differentiable.
    """

    def __init__(self, temperature=0.5, hard=False):
        super().__init__()
        self.temperature = temperature
        self.hard = hard

    @staticmethod
    def _gumbel_noise(reference):
        """Draw ``g~ Gumbel(0, 1)`` as ``-log(-log(u))`` with ``u ~ U(0, 1)``."""
        u = torch.rand_like(reference).clamp(EPS, 1.0 - EPS)
        return -torch.log((-torch.log(u)).clamp_min(EPS))

    def forward(self, alpha, beta, deterministic=False):
        if deterministic:
            # Evaluation uses the mean gate, which removes sampling noise from the metrics.
            return BetaBernoulliHead.omega(alpha, beta)

        # Kumaraswamy inverse CDF: x = (1 - (1 - u)^{1/b})^{1/a}. The base is clamped away
        # from zero because a fractional exponent of a (numerically) negative base is NaN.
        u = torch.rand_like(alpha).clamp(EPS, 1.0 - EPS)
        base = (1.0 - (1.0 - u).pow(1.0 / beta.clamp_min(EPS))).clamp_min(EPS)
        p = base.pow(1.0 / alpha.clamp_min(EPS)).clamp(EPS, 1.0 - EPS)

        logit = torch.log(p) - torch.log1p(-p)
        gate = torch.sigmoid(
            (logit + self._gumbel_noise(p) - self._gumbel_noise(p)) / self.temperature)

        if self.hard:
            # Straight-through: binary forward pass, relaxed gradient.
            gate = (gate > 0.5).float() - gate.detach() + gate
        return gate


# ----------------------------------------------------------------------------------
# The full CHG module
# ----------------------------------------------------------------------------------
class ConditionalHierarchicalGraph(nn.Module):
    """Section 4.2: two-stage bottom-up propagation with conditional gating.

    Args:
        node_dim: dimension of the node embeddings ``H``.
        hidden_dim: width of the graph convolutions (Appendix C uses 64).
        num_rare: number of rare event types ``|R|``.
        conditional: when False the gate is disabled, which reproduces the
            "Unconditional graph" ablation.
        hierarchical: when False the mediator level is bypassed and a single flat graph is
            used, which reproduces the "Non-hierarchical graph" ablation.
    """

    def __init__(self, node_dim, id_dim, hidden_dim, num_rare, gcn_layers=2,
                 dropout=0.2, temperature=0.5, hard_gate=False, conditional=True,
                 hierarchical=True, readout='cross'):
        super().__init__()
        self.conditional = conditional
        self.hierarchical = hierarchical
        self.readout = readout
        self.num_rare = num_rare

        self.edge_observed = AdaptiveEdgeGenerator(node_dim, id_dim)
        self.edge_mediator = AdaptiveEdgeGenerator(hidden_dim, id_dim)
        self.edge_rare = AdaptiveEdgeGenerator(node_dim, id_dim)
        self.edge_cross = AdaptiveEdgeGenerator(hidden_dim, id_dim)

        self.gcn_bottom = GraphConv(node_dim, hidden_dim, gcn_layers, dropout)
        self.gcn_upper = GraphConv(hidden_dim, hidden_dim, gcn_layers, dropout)
        self.gcn_rare = GraphConv(node_dim, hidden_dim, gcn_layers, dropout)

        self.beta_head = BetaBernoulliHead(hidden_dim, hidden_dim)
        self.sampler = DifferentiableSampler(temperature, hard_gate)

        if not hierarchical:
            # Ablation "Non-hierarchical graph": one flat graph over the observed events,
            # every rare node classified from its own aggregated embedding.
            self.flat_classifier = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1))
        elif readout == 'cross':
            self.classifier = nn.Sequential(
                nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1))
        else:
            self.classifier = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_rare))

    def forward(self, h_observed, h_rare, id_observed, id_mediator, id_rare,
                mediator_index, rare_index, deterministic=False):
        """Run the two propagation stages.

        Args:
            h_observed: [B, |E|, d] node embeddings of the observed events.
            h_rare: [B, |R|, d] node embeddings of the rare events.
            id_*: identity embeddings of each level.
            mediator_index: [K] indices of the precursor events inside the observed set.
            rare_index: [|R|] indices of the rare events inside the observed set.
        Returns:
            dict with ``logits`` [B, |R|], ``e_m`` [B, K, h], ``gate`` [B, K],
            ``alpha`` / ``beta`` [B, K] and the generated adjacency matrices.
        """
        # ---- Stage 1: bottom-level propagation over the observed events, Eq.(5)(6) ----
        adj_observed = self.edge_observed(h_observed, id_observed)
        e_all = self.gcn_bottom(h_observed, adj_observed)
        e_m = e_all.index_select(1, mediator_index)# [B, K, h]

        if not self.hierarchical:
            logits = self.flat_classifier(e_all.index_select(1, rare_index)).squeeze(-1)
            ones = e_m.new_ones(e_m.shape[:2])
            return {'logits': logits, 'e_m': e_m, 'gate': ones,
                    'alpha': ones, 'beta': ones,
                    'adj_observed': adj_observed, 'adj_mediator': None}

        # ---- 4.2.1 / 4.2.2: estimate and sample the conditional gate, Eq.(7)(8) ----
        alpha, beta = self.beta_head(e_m)
        if self.conditional:
            gate = self.sampler(alpha, beta, deterministic=deterministic)
        else:
            gate = torch.ones_like(alpha)

        # ---- 4.2.3: conditional graph convolution, Eq.(9)(10) ----
        e_m_hat = gate.unsqueeze(-1) * e_m                  # Eq.(9)
        adj_mediator = self.edge_mediator(e_m_hat, id_mediator)
        e_r_from_m = self.gcn_upper(e_m_hat, adj_mediator)  # Eq.(10)

        if self.readout == 'cross':
            h_rare_emb = self.gcn_rare(h_rare, self.edge_rare(h_rare, id_rare))
            cross = self.edge_cross(e_r_from_m, id_mediator, h_rare_emb, id_rare)
            weight = cross / cross.sum(dim=1, keepdim=True).clamp_min(EPS)
            aggregated = torch.bmm(weight.transpose(1, 2), e_r_from_m)   # [B, |R|, h]
            logits = self.classifier(torch.cat([aggregated, h_rare_emb], dim=-1)).squeeze(-1)
        else:
            logits = self.classifier(e_r_from_m.mean(dim=1))

        return {'logits': logits, 'e_m': e_m, 'gate': gate, 'alpha': alpha, 'beta': beta,
                'adj_observed': adj_observed, 'adj_mediator': adj_mediator}
