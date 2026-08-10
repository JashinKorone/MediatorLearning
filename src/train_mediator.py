"""Training entry point for Mediator Learning.

The script reads the preprocessed GDELT tensors produced by ``data_utils.py``, turns them
into the prediction task of Eq.(1) -- "will the rare event ``Y`` occur within the future
window ``dt``?" -- and trains the model of``mediator.py`` with the objective of Eq.(12).

It follows the protocol of Section 5.1 and Appendix C: a chronological 8:1:1 split, up to
100 epochs of AdamW with early stopping on validation BACC after 10 stagnant epochs, and
BACC / F1 / MCC reported overall as well as per rarity band (R1, R2, R3).

Usage:
    cd src
    python cameo.py                                   # build the CAMEO taxonomy once
    python train_mediator.py --dataset ME
    python train_mediator.py --dataset EUR --ablation no_semantic
    python train_mediator.py --dataset ME --lag_days 180# RQ3: cross-period study
"""

import argparse
import json
import logging as log
import os
import time

import numpy as np
import torch

from cameo import build_taxonomy, fetch_codebook, load_taxonomy, save_taxonomy
from data_utils import TS_TYPE, load_saved_dfs
from mediator import ABLATIONS, MediatorLearning

BANDS = ('R1', 'R2', 'R3')


# ----------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------
class PipelineConfig(object):
    """The subset of settings that ``data_utils.load_saved_dfs`` reads.

    The preprocessing helper is shared with the rest of the repository and expects a
    configuration object, so the relevant command line arguments are mirrored here.
    """

    def __init__(self, args):
        self.dataset = args.dataset
        self.dataset_dir = args.data_dir
        self.start_date = args.start_date
        self.forecast_date = args.forecast_date
        self.horizon = args.horizon
        self.lookback_days = args.lookback_days
        self.lookahead_days = 1
        self.fea_day_offset = 0
        self.label = 'ts_target'
        # Keep only the aggregated regional series, which is the granularity the paper
        # operates on.
        self.regional_only = True
        self.model_type = 'mediator'


def load_region(args):
    """Load the preprocessed tensors of one region.

    Returns:
        event_codes: the event vocabulary in node order
        series: ``[|E|, T]`` daily occurrence counts of the region
        rare_event_info: the R1..R4 bands computed by the pipeline
    """
    config = PipelineConfig(args)
    dataset_dir = os.path.join(args.data_dir, args.dataset)
    suffixes = ['{}_{}.csv'.format(dtype, args.lookback_days) for dtype in TS_TYPE]
    data_fp_lst = [os.path.join(dataset_dir, 'ts', suffix) for suffix in suffixes]
    missing = [fp for fp in data_fp_lst if not os.path.exists(fp)]
    if missing:
        raise FileNotFoundError(
            'Preprocessed time series not found: {}. Run "python data_utils.py --regions {}" '
            'first.'.format(', '.join(missing), args.dataset))

    _, event_codes, country2df_dct, rare_event_info, _ = load_saved_dfs(
        config, data_fp_lst, args.dataset)

    # The regional aggregate is stored under the dataset name itself.
    day_inputs, _, _, _, _, feas = country2df_dct[args.dataset]
    fea_name = '{}_ts_log1p'.format(args.dataset)
    if fea_name not in feas:
        raise KeyError('Feature {!r} is absent from the preprocessed tensors; available: '
                       '{}'.format(fea_name, feas))
    # day_inputs: [T, |E|, lookback, F]. The last day of each window holds that day's
    # value, and the stored feature is log1p transformed.
    daily = day_inputs[:, :, -1, feas.index(fea_name)]
    series = torch.expm1(daily).clamp_min(0).t().contiguous().numpy()
    return event_codes, np.ascontiguousarray(series.astype(np.float32)), rare_event_info


def rarity_bands(rare_event_info, event_codes):
    """Section 3.1: map the pipeline's rarity bands onto node indices.

    R1 (0, 1%], R2 (1%, 5%] and R3 (5%, 10%] form the rare events ``R``, while the events
    above 10% (``r4_nodes``) are the precursor candidates.
    """
    event2idx = {code: i for i, code in enumerate(event_codes)}
    bands = {}
    for name, key in zip(BANDS, ('r1_nodes', 'r2_nodes', 'r3_nodes')):
        bands[name] = np.array(sorted(event2idx[c] for c in rare_event_info[key]
                                if c in event2idx), dtype=int)
    rare_index = np.sort(np.concatenate([bands[b] for b in BANDS if bands[b].size])
                         if any(bands[b].size for b in BANDS) else np.array([], dtype=int))
    candidate_index = np.array(sorted(event2idx[c] for c in rare_event_info['r4_nodes']
                                      if c in event2idx), dtype=int)
    return bands, rare_index, candidate_index


class WindowDataset(torch.utils.data.Dataset):
    """Sliding windows over the event series.

    ``X`` is the observed window ``X_{0:t}`` of every event and ``Y`` indicates, for each
    rare event, whether it occurs at least once inside the following ``horizon`` days.
    """

    def __init__(self, series, rare_index, lookback, horizon, start, end):
        self.series = series
        self.rare_index = rare_index
        self.lookback = lookback
        self.horizon = horizon
        last = end - lookback - horizon + 1
        self.offsets = list(range(start, max(start, last)))
        if not self.offsets:
            raise ValueError(
                'Split [{}, {}) is too short for lookback={} plus horizon={}'.format(
                    start, end, lookback, horizon))

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, item):
        i = self.offsets[item]
        x = self.series[:, i:i + self.lookback]
        future = self.series[np.ix_(self.rare_index,
                                   range(i + self.lookback,
                                         i + self.lookback + self.horizon))]
        y = (future.sum(axis=1) > 0).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(y)


# ----------------------------------------------------------------------------------
# Metrics (Eq.(13))
# ----------------------------------------------------------------------------------
def confusion(pred, target):
    pred, target = pred.astype(bool), target.astype(bool)
    tp = int(np.sum(pred & target))
    tn = int(np.sum(~pred & ~target))
    fp = int(np.sum(pred & ~target))
    fn = int(np.sum(~pred & target))
    return tp, tn, fp, fn


def metrics(pred, target):
    """Balanced accuracy, F1 and Matthews correlation coefficient."""
    tp, tn, fp, fn = confusion(pred, target)
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    denominator = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = ((tp * tn - fp * fn) / denominator) if denominator > 0 else 0.0
    return {'BACC': 0.5 * (recall + specificity), 'F1': f1, 'MCC': mcc}


def evaluate(model, loader, device, rare_index, bands, threshold=0.5):
    model.eval()
    logits_all, target_all = [], []
    with torch.no_grad():
        for x, y in loader:
            out = model(x.to(device))
            logits_all.append(out['logits'].cpu())
            target_all.append(y)
    logits = torch.cat(logits_all).numpy()
    target = torch.cat(target_all).numpy()
    pred = (1.0 / (1.0 + np.exp(-logits)) >= threshold)

    report = metrics(pred.reshape(-1), target.reshape(-1))
    position = {int(idx): col for col, idx in enumerate(rare_index)}
    for name in BANDS:
        columns = [position[int(i)] for i in bands[name] if int(i) in position]
        if columns:
            band = metrics(pred[:, columns].reshape(-1), target[:, columns].reshape(-1))
            report.update({'{}_{}'.format(name, k): v for k, v in band.items()})
    return report


# ----------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------
def get_taxonomy(data_dir):
    try:
        return load_taxonomy(data_dir)
    except FileNotFoundError:
        log.info('CAMEO taxonomy not found, building it from the official codebook')
        save_taxonomy(data_dir, *build_taxonomy(fetch_codebook(data_dir)))
        return load_taxonomy(data_dir)


def main():
    parser = argparse.ArgumentParser(description='Train Mediator Learning')
    parser.add_argument('--dataset', default='ME', choices=['ME', 'EUR'])
    parser.add_argument('--data_dir', default=os.path.join('..', 'data'))
    parser.add_argument('--start_date', default='2015-02-18')
    parser.add_argument('--forecast_date', default='2022-03-01')
    parser.add_argument('--lookback_days', type=int, default=28)
    parser.add_argument('--horizon', type=int, default=7, help='prediction window dt')
    parser.add_argument('--lag_days', type=int, default=0,
                        help='extra gap inserted before the test split (RQ3)')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-2)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--max_epochs', type=int, default=100)
    parser.add_argument('--early_stop_epochs', type=int, default=10)
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--out_dir', default=os.path.join('..', 'output'))
    # Model / paper hyperparameters (Appendix C)
    parser.add_argument('--node_dim', type=int, default=64)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--id_dim', type=int, default=64)
    parser.add_argument('--num_mediators', type=int, default=64)
    parser.add_argument('--max_steps', type=int, default=4)
    parser.add_argument('--gamma', type=float, default=0.1)
    parser.add_argument('--per_eps', type=float, default=1e-2)
    parser.add_argument('--cooccurrence_window', type=int, default=7)
    parser.add_argument('--patch_size', type=int, default=7)
    parser.add_argument('--mask_ratio', type=float, default=0.75)
    parser.add_argument('--zeta1', type=float, default=1e-2)
    parser.add_argument('--zeta2', type=float, default=1.0)
    parser.add_argument('--zeta3', type=float, default=1.0)
    parser.add_argument('--kappa', type=float, default=1e-2)
    parser.add_argument('--temperature', type=float, default=0.5)
    parser.add_argument('--ablation', default='none', choices=list(ABLATIONS))
    args = parser.parse_args()

    log.basicConfig(level=log.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    # ---- data ----
    event_nodes, series, rare_event_info = load_region(args)
    bands, rare_index, candidate_index = rarity_bands(rare_event_info, event_nodes)
    if rare_index.size == 0:
        raise ValueError('No rare event found; check the preprocessing output.')
    total_days = series.shape[1]
    log.info('%s: |E|=%d, |R|=%d (R1=%d, R2=%d, R3=%d), candidates=%d, days=%d',
             args.dataset, series.shape[0], rare_index.size, bands['R1'].size,
             bands['R2'].size, bands['R3'].size, candidate_index.size, total_days)

    # Chronological 8:1:1 split. ``lag_days`` widens the gap between the training and the
    # test period for the cross-period study: the test period stays fixed at the end of
    # the timeline, so the results remain comparable, while training ends earlier.
    span = int(total_days * 0.1)
    test_start = total_days - span
    train_end = test_start - span - args.lag_days
    val_end = train_end + span
    if train_end <= args.lookback_days + args.horizon:
        raise ValueError(
            'lag_days={} leaves only {} training days; reduce it or use a longer '
            'period.'.format(args.lag_days, max(train_end, 0)))
    splits = {
        'train': (0, train_end),
        'val': (train_end, val_end),
        'test': (test_start, total_days),
    }
    if args.lag_days:
        log.info('RQ3 cross-period setting: %d-day gap between the training and the '
                 'test period', test_start - val_end)

    # The co-occurrence score may only look at the training period, otherwise the
    # transition matrix would leak information from the evaluation periods.
    loaders = {}
    for name, (start, end) in splits.items():
        dataset = WindowDataset(series, rare_index, args.lookback_days, args.horizon,
                                start, end)
        loaders[name] = torch.utils.data.DataLoader(
            dataset, batch_size=args.batch_size, shuffle=(name == 'train'))
        log.info('%-5s split: days [%d, %d), %d windows', name, start, end, len(dataset))

    roots, base, leaves, parent_of, descriptions = get_taxonomy(args.data_dir)
    del roots, base, leaves

    # ---- model ----
    model = MediatorLearning(
        event_codes=event_nodes, parent_of=parent_of, descriptions=descriptions,
        series=series[:, :train_end], rare_index=rare_index,
        candidate_index=candidate_index, window=args.lookback_days,
        node_dim=args.node_dim, hidden_dim=args.hidden_dim, id_dim=args.id_dim,
        dropout=args.dropout, num_mediators=args.num_mediators, max_steps=args.max_steps,
        gamma=args.gamma, eps=args.per_eps, cooccurrence_window=args.cooccurrence_window,
        semantic_cache=os.path.join(args.data_dir, '{}_semantic.npz'.format(args.dataset)),
        patch_size=args.patch_size, mask_ratio=args.mask_ratio, zeta1=args.zeta1,
        zeta2=args.zeta2, zeta3=args.zeta3, kappa=args.kappa,
        temperature=args.temperature, ablation=args.ablation).to(device)
    log.info('Trainable parameters: %d', sum(p.numel() for p in model.parameters()
                                             if p.requires_grad))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)

    os.makedirs(args.out_dir, exist_ok=True)
    tag = '{}_{}'.format(args.dataset, args.ablation)
    checkpoint = os.path.join(args.out_dir, '{}.cpt'.format(tag))

    best_score, best_epoch, start_time = -1.0, -1, time.time()
    for epoch in range(args.max_epochs):
        model.train()
        running = {}
        for x, y in loaders['train']:
            optimizer.zero_grad(set_to_none=True)
            out = model(x.to(device))
            loss, terms = model.loss(out, y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running['loss'] = running.get('loss', 0.0) + float(loss.detach())
            for key, value in terms.items():
                running[key] = running.get(key, 0.0) + float(value)

        steps = max(len(loaders['train']), 1)
        report = evaluate(model, loaders['val'], device, rare_index, bands, args.threshold)
        log.info('epoch %3d | loss %.4f (pred %.4f kl %.4f recon %.4f per %.4f) | '
                 'val BACC %.4f F1 %.4f MCC %.4f', epoch,
                 running['loss'] / steps, running.get('prediction', 0.0) / steps,
                 running.get('kl', 0.0) / steps, running.get('reconstruction', 0.0) / steps,
                 running.get('per', 0.0) / steps,
                 report['BACC'], report['F1'], report['MCC'])

        if report['BACC'] > best_score:
            best_score, best_epoch = report['BACC'], epoch
            torch.save(model.state_dict(), checkpoint)
        elif epoch - best_epoch >= args.early_stop_epochs:
            log.info('Early stopping: BACC has not improved for %d epochs',
                     args.early_stop_epochs)
            break

    model.load_state_dict(torch.load(checkpoint, map_location=device))
    result = {'best_epoch': best_epoch, 'val_BACC': best_score,
              'test': evaluate(model, loaders['test'], device, rare_index, bands,
                               args.threshold),
              'config': vars(args)}
    with open(os.path.join(args.out_dir, '{}.json'.format(tag)), 'w') as f:
        json.dump(result, f, indent=2, default=str)

    test = result['test']
    log.info('Best epoch %d | test BACC %.4f F1 %.4f MCC %.4f | %.1fs',
             best_epoch, test['BACC'], test['F1'], test['MCC'], time.time() - start_time)
    for name in BANDS:
        if '{}_BACC'.format(name) in test:
            log.info('  %s: BACC %.4f F1 %.4f MCC %.4f', name,
                     test['{}_BACC'.format(name)], test['{}_F1'.format(name)],
                     test['{}_MCC'.format(name)])


if __name__ == '__main__':
    main()
