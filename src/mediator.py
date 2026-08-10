"""Mediator Learning -- the full model of the paper.

The model composes the three modules of Figure 2:

    PER  (Section 4.1)  precursor event routing over the event transition matrix
    CHG  (Section 4.2)  conditional hierarchical graph network
    AIR  (Section 4.3)  adaptive information regularizer

and is optimised with Eq.(12):

    L = L_AIR + kappa * L_PER

The rare events ``R`` and the precursor events ``M`` are both subsets of the observed
events ``E``; PER guarantees ``M and R = {}``.
"""

import logging as log

import torch
import torch.nn as nn

from air import AdaptiveInformationRegularizer
from chg import ConditionalHierarchicalGraph
from nbeats import NodeEmbedding
from per import EventTransitionMatrix, PrecursorEventRouter

ABLATIONS = ('none', 'random_routing', 'no_cooccurrence', 'no_structural', 'no_semantic',
             'plain_temporal', 'non_hierarchical', 'unconditional', 'bce', 'ib')

_DROP_VIEW = {'no_structural': 'structural',
              'no_cooccurrence': 'co_occurrence',
              'no_semantic': 'semantic'}


class MediatorLearning(nn.Module):
    """Rare social event prediction via mediator learning.

    Args:
        event_codes: ordered CAMEO codes of all observed events ``E``.
        parent_of: parent map of the CAMEO taxonomy, used by the structural score.
        descriptions: {code: description} used by the semantic score.
        series: [|E|, T_total] historical counts used to precompute the co-occurrence score.
        rare_index: indices of the rare events ``R`` inside ``event_codes``.
        candidate_index: indices of the precursor candidates (occurrence rate > 10%).
        window: length of the input window ``t``.
    """

    def __init__(self, event_codes, parent_of, descriptions, series, rare_index,
                 candidate_index, window, config=None, **overrides):
        super().__init__()
        cfg = dict(
            node_dim=64, hidden_dim=64, id_dim=64, gcn_layers=2, dropout=0.2,
            trend_degree=3, num_harmonics=8, generic_dim=16,
            num_mediators=64, max_steps=4, gamma=0.1, eps=1e-2, cooccurrence_window=7,
            semantic_model='all-MiniLM-L6-v2', semantic_cache=None,
            temperature=0.5, hard_gate=False, readout='cross',
            patch_size=8, mask_ratio=0.75,
            zeta1=1e-2, zeta2=1.0, zeta3=1.0, kappa=1e-2,
            w_trans=1.0, w_len=1e-2, ablation='none', pos_weight=None,
        )
        if config is not None:
            cfg.update({k: getattr(config, k) for k in cfg if hasattr(config, k)})
        cfg.update({k: v for k, v in overrides.items() if v is not None})
        self.cfg = cfg

        ablation = cfg['ablation']
        if ablation not in ABLATIONS:
            raise ValueError('Unknown ablation {!r}, expected one of {}'.format(
                ablation, ABLATIONS))
        self.ablation = ablation

        self.window = window
        self.num_events = len(event_codes)
        self.register_buffer('rare_index', torch.as_tensor(rare_index, dtype=torch.long),
                             persistent=False)
        self.num_rare = self.rare_index.numel()

        # ---- Eq.(4) node embedding ----
        self.node_embedding = NodeEmbedding(
            window, out_dim=cfg['node_dim'], hidden_dim=cfg['hidden_dim'],
            degree=cfg['trend_degree'], num_harmonics=cfg['num_harmonics'],
            generic_dim=cfg['generic_dim'], dropout=cfg['dropout'])

        # ---- identity embeddings used by Eq.(5) ----
        self.id_embedding = nn.Embedding(self.num_events, cfg['id_dim'])
        nn.init.xavier_uniform_(self.id_embedding.weight)

        # ---- Section 4.1: PER ----
        candidate_mask = torch.zeros(self.num_events, dtype=torch.bool)
        candidate_mask[torch.as_tensor(candidate_index, dtype=torch.long)] = True
        target_mask = torch.zeros(self.num_events, dtype=torch.bool)
        target_mask[self.rare_index] = True
        candidate_mask &= ~target_mask          # enforce M and R = {}

        transition = EventTransitionMatrix(
            event_codes, parent_of, descriptions, series,
            window=cfg['cooccurrence_window'], eps=cfg['eps'],
            cache_path=cfg['semantic_cache'], model_name=cfg['semantic_model'])
        self.per = PrecursorEventRouter(
            transition, candidate_mask, target_mask,
            num_mediators=cfg['num_mediators'], max_steps=cfg['max_steps'],
            gamma=cfg['gamma'], drop_view=_DROP_VIEW.get(ablation),
            random_routing=(ablation == 'random_routing'),
            w_trans=cfg['w_trans'], w_len=cfg['w_len'])

        # ---- Section 4.2: CHG ----
        self.chg = ConditionalHierarchicalGraph(
            node_dim=cfg['node_dim'], id_dim=cfg['id_dim'], hidden_dim=cfg['hidden_dim'],
            num_rare=self.num_rare, gcn_layers=cfg['gcn_layers'], dropout=cfg['dropout'],
            temperature=cfg['temperature'], hard_gate=cfg['hard_gate'],
            conditional=(ablation != 'unconditional'),
            hierarchical=(ablation != 'non_hierarchical'),
            readout=cfg['readout'])

        # ---- Section 4.3: AIR ----
        air_mode = ablation if ablation in ('bce', 'ib') else 'air'
        self.air = AdaptiveInformationRegularizer(
            feature_dim=cfg['hidden_dim'], series_length=window,
            patch_size=cfg['patch_size'], mask_ratio=cfg['mask_ratio'],
            hidden_dim=cfg['hidden_dim'], zeta1=cfg['zeta1'], zeta2=cfg['zeta2'],
            zeta3=cfg['zeta3'], mode=air_mode, pos_weight=cfg['pos_weight'])
        self.kappa = cfg['kappa']

        # ---- "Plain temporal model" ablation: no graph at all ----
        if ablation == 'plain_temporal':
            self.plain_head = nn.Sequential(
                nn.Linear(cfg['node_dim'], cfg['hidden_dim']), nn.ReLU(),
                nn.Dropout(cfg['dropout']), nn.Linear(cfg['hidden_dim'], 1))

        log.info('MediatorLearning: |E|=%d, |R|=%d, mediators=%d, ablation=%s',
                 self.num_events, self.num_rare, self.per.num_mediators, ablation)

    # ------------------------------------------------------------------
    def _bottom_features(self, x, mediator_index):
        """Run Eq.(4)-(6) and read out the precursor rows of ``E_m``."""
        h = self.node_embedding(x)
        adjacency = self.chg.edge_observed(h, self.id_embedding.weight)
        e_all = self.chg.gcn_bottom(h, adjacency)
        return e_all.index_select(1, mediator_index)

    def forward(self, x, deterministic=None):
        """x: [B, |E|, T] occurrence series of every observed event.

        Returns a dict with ``logits`` [B, |R|] and the auxiliary tensors needed by AIR.
        """
        if x.dim() == 2:
            x = x.unsqueeze(0)
        if deterministic is None:
            deterministic = not self.training

        mediator_index, mediator_weight, per_loss, per_info = self.per()

        if self.ablation == 'plain_temporal':
            h = self.node_embedding(x)
            logits = self.plain_head(h.index_select(1, self.rare_index)).squeeze(-1)
            return {'logits': logits, 'per_loss': per_loss, 'e_m': None,
                    'series': None, 'masked_e_m': None, 'gate': None,
                    'mediator_index': mediator_index, 'per_info': per_info}

        h = self.node_embedding(x)
        h_rare = h.index_select(1, self.rare_index)
        id_all = self.id_embedding.weight
        out = self.chg(
            h_observed=h, h_rare=h_rare, id_observed=id_all,
            id_mediator=id_all.index_select(0, mediator_index),
            id_rare=id_all.index_select(0, self.rare_index),
            mediator_index=mediator_index, rare_index=self.rare_index,
            deterministic=deterministic)

        # The router weights are straight-through, so multiplying keeps PER in the graph
        # of the prediction path as well as in L_PER.
        e_m = out['e_m'] * mediator_weight.view(1, -1, 1)

        masked_e_m = None
        if self.training and self.air.mode == 'air' and self.air.zeta2 > 0:
            masked_e_m = self._bottom_features(self.air.autoencoder.mask(x), mediator_index)

        return {'logits': out['logits'], 'per_loss': per_loss, 'e_m': e_m,
                'series': x.index_select(1, mediator_index), 'masked_e_m': masked_e_m,
                'gate': out['gate'], 'mediator_index': mediator_index,
                'per_info': per_info}

    def loss(self, out, target):
        """Eq.(12): ``L = L_AIR + kappa * L_PER``."""
        air_loss, terms = self.air(
            out['logits'], target, features=out['e_m'], series=out['series'],
            masked_features=out['masked_e_m'])
        total = air_loss + self.kappa * out['per_loss']
        terms = dict(terms)
        terms['per'] = out['per_loss'].detach()
        terms['air'] = air_loss.detach()
        return total, terms
