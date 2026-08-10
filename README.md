<div align="center">

# Mediator Learning (ML)

**Towards Rare Social Event Prediction via Mediator Learning**

Mingjie Qiu, Zhiyi Tan, Bing-Kun Bao

*The ACM Web Conference 2026 (WWW '26), Dubai, United Arab Emirates*

### Selected for Oral Presentation

[![Oral](https://img.shields.io/badge/WWW%202026-Oral%20Presentation-b31b1b?style=for-the-badge)](https://www2026.thewebconf.org/)

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2.2-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.1-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)

</div>

---

## Overview

Rare social events, such as terrorist attacks, mass protests and coups, are precisely the
events worth forecasting, yet they are severely under-represented in web event streams.
Existing methods resort to **static re-balancing** (cost-sensitive losses, resampling),
which imprints outdated correlations onto the model and generalises poorly over time.

Mediator Learning reformulates the problem as a **two-stage transition**. Instead of
jumping directly from the observed stream to a rare event, the model first routes to a set
of **precursor events** (mediators) that occur often enough to be learnable while remaining
predictive of the rare target. Three modules implement this idea:

| Module | Role |
|---|---|
| **PER** (Section 4.1) | *Precursor Event Router.* Builds an event transition matrix from a structural, a co-occurrence and a semantic view, then routes from the observed events to the rare events with a differentiable entropy-regularised shortest path, producing the mediator set `M`. |
| **CHG** (Section 4.2) | *Conditional Hierarchical Graph network.* A bottom-up `E -> M -> R` hierarchy whose upper level is gated by the Beta-Bernoulli occurrence distribution estimated at the lower level. |
| **AIR** (Section 4.3) | *Adaptive Information Regularizer.* A conditional information bottleneck that balances the two stages instead of re-weighting the classes. |

## Table of Contents

- [Installation](#installation)
- [Data Preparation](#data-preparation)
- [Quick Start](#quick-start)
- [Ablation Studies](#ablation-studies)
- [Cross-Period Study](#cross-period-study)
- [Hyperparameters](#hyperparameters)
- [Repository Structure](#repository-structure)
- [Mapping from Paper to Code](#mapping-from-paper-to-code)
- [Tests](#tests)
- [Citation](#citation)

## Installation

`env.sh` builds the whole environment (PyTorch 2.2.2 + CUDA 12.1, the PyG extensions and
the remaining dependencies) and finishes with a health check:

```bash
bash env.sh                 # creates the "mediator" environment
bash env.sh --recreate      # rebuilds it if it already exists
bash env.sh --cuda=cpu      # CPU-only build of PyTorch
conda activate mediator
```

To install manually:

```bash
conda create -n mediator python=3.10 -y && conda activate mediator
pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

`sentence-transformers` supplies the Sentence-BERT model (`all-MiniLM-L6-v2`) used by the
semantic score of Eq.(2). If it is absent the code falls back to a deterministic character
n-gram representation and emits a warning; the pipeline still runs, but the fallback does
**not** reproduce the reported numbers.

## Data Preparation

The datasets are derived from [GDELT](https://www.gdeltproject.org/) and cover two regions,
the Middle East (**ME**) and Europe (**EUR**), spanning 2015-02-18 to 2022-03-01
(2,584 days) and split chronologically 8:1:1.

| Dataset | Region | \|E\| | \|R\| | #Days | #Train | #Valid | #Test |
|---|---|---|---|---|---|---|---|
| ME | Middle East | 342 | 75 | 2,584 | 25,133,953 | 3,141,744 | 2,929,510 |
| EUR | Europe | 362 | 68 | 2,584 | 38,223,620 | 4,778,019 | 4,567,119 |

### Step 1: build the CAMEO taxonomy

The pipeline needs the nested event-code files plus the event description texts, the latter
feeding the semantic score:

```bash
cd src
python cameo.py                     # downloads the official CAMEO codebook
```

This writes `EventRootCode.json`, `EventBaseCode.json`, `EventCode.json` and
`EventDescription.json` into `../data`, covering 20 root, 146 base and 144 leaf codes.
To obtain the region-dependent `|E|` reported above, re-run the script after step 2 so that
only the codes actually observed in a region are kept:

```bash
python cameo.py --source discover --region ME
```

### Step 2: download and preprocess GDELT

```bash
python data_utils.py --regions ME EUR --start_date 2015-02-18 --end_date 2022-03-01
```

> The complete GDELT 2.0 archive is roughly 37 GB of compressed CSVs. The date range above
> restricts the download to the period used in the paper (about 26 GB compressed, ~130 GB
> extracted), so plan disk space accordingly. Downloading is resumable: files already
> present are skipped.

## Quick Start

```bash
cd src
python train_mediator.py --dataset ME
python train_mediator.py --dataset EUR
```

The task follows Eq.(1): given the observed window `X_{0:t}` of every event, predict for
each rare event whether it occurs within the next `horizon` days (`dt`). Training uses
AdamW for up to 100 epochs with early stopping once validation BACC has not improved for
10 epochs. **BACC**, **F1** and **MCC** are reported overall and per rarity band
(R1, R2, R3), and the results are written to `../output/<dataset>_<ablation>.json`.

> Every run writes the resolved configuration alongside the metrics, so an experiment can
> be reproduced from its own output file.

## Ablation Studies

Every variant of Table 3 is reachable through a single switch:

| Variant | Command | Effect |
|---|---|---|
| Random routing | `--ablation random_routing` | Keeps the candidate pool but shuffles the routing ranking |
| w/o co-occurrence score | `--ablation no_cooccurrence` | Drops `T_o` from the transition matrix |
| w/o structural score | `--ablation no_structural` | Drops `T_h` |
| w/o semantic score | `--ablation no_semantic` | Drops `T_s` |
| Plain temporal model | `--ablation plain_temporal` | Removes the graph entirely, classifying from the node embeddings |
| Non-hierarchical graph | `--ablation non_hierarchical` | A single flat graph over the observed events, without the mediator level |
| Unconditional graph | `--ablation unconditional` | Retains the hierarchy but disables the Beta-Bernoulli gate |
| Standard BCE loss | `--ablation bce` | Keeps only the prediction term of Eq.(12) |
| Standard IB loss | `--ablation ib` | Replaces the conditional prior with a fixed `N(0, 1)` |

## Cross-Period Study

`--lag_days` widens the gap between the training and the test period. The test period stays
fixed at the end of the timeline so that the numbers remain comparable across runs, while
training ends progressively earlier:

```bash
for lag in 0 90 180 360; do
    python train_mediator.py --dataset ME --lag_days $lag
done
```

Repeating the sweep with `--ablation ib` and `--ablation bce` contrasts the adaptive
regulariser against a standard information bottleneck and a plain cross-entropy objective.

## Hyperparameters

Defaults follow Appendix C of the paper.

| Argument | Default | Description |
|---|---|---|
| `lr` | `1e-3` | AdamW learning rate |
| `weight_decay` | `1e-2` | Weight decay |
| `dropout` | `0.2` | Dropout probability |
| `node_dim` / `hidden_dim` / `id_dim` | `64` | Node embedding, hidden and graph dimensions are uniformly 64 |
| `lookback_days` | `28` | Length of the observation window `t` |
| `horizon` | `7` | Prediction window `dt` |
| `cooccurrence_window` | `7` | Window size of the co-occurrence score |
| `semantic_model` | `all-MiniLM-L6-v2` | Sentence-BERT model behind the semantic score |
| `num_mediators` | `64` | Size of the mediator set `M` |
| `max_steps` / `gamma` | `4` / `0.1` | Routing depth and entropy smoothing of the differentiable search |
| `patch_size` / `mask_ratio` | `7` / `0.75` | Masked autoencoder of the compressive term |
| `zeta1` / `zeta2` / `zeta3` | `1e-2` / `1.0` / `1.0` | The three weights of Eq.(12) |
| `kappa` | `1e-2` | Weight of `L_PER` |
| `max_epochs` / `early_stop_epochs` | `100` / `10` | Early stopping on validation BACC |
| `seed` | `2025` | Random seed |

Run `python train_mediator.py --help` for the complete list.

## Repository Structure

```
src/
|-- cameo.py            CAMEO taxonomy builder (codebook / discover modes)
|-- per.py              Section 4.1: transition matrix, differentiable router, L_PER
|-- nbeats.py           Eq.(4): trend / seasonality node embedding
|-- chg.py              Section 4.2: Eq.(5)-(10), Beta-Bernoulli gate, conditional GCN
|-- air.py              Section 4.3: Eq.(12), Gaussian KL, masked autoencoder, BCE
|-- mediator.py         The full model and the objective of Eq.(12)
|-- train_mediator.py   Training and evaluation entry point
|-- data_utils.py       GDELT download and preprocessing
`-- tests/              Sanity checks that require no data
```

## Mapping from Paper to Code

| Paper | Implementation |
|---|---|
| Eq.(2) structural score `T_h` | `per.cameo_shortest_path` (shortest path in the CAMEO tree) |
| Eq.(2) co-occurrence score `T_o` | `per.joint_entropy_score` (joint entropy over a 7-day window) |
| Eq.(2) semantic score `T_s = f_Theta(v_i, v_j)` | `per.SemanticSimilarity` (learnable projection over Sentence-BERT embeddings) |
| Eq.(2) event transition matrix | `per.EventTransitionMatrix` |
| Eq.(3) multi-view entropy path routing | `per.SoftDijkstraRouter` (forward-backward marginals in log space) |
| Section 4.1.3 mediator selection | `per.PrecursorEventRouter` (enforces a disjoint `M` and `R`) |
| Eq.(4) node embedding | `nbeats.NodeEmbedding` (`TrendBlock`, `SeasonalityBlock`, `GenericBlock`) |
| Eq.(5) adaptive edge generator | `chg.AdaptiveEdgeGenerator` |
| Eq.(6) bottom-level graph convolution | `chg.GraphConv` through `ConditionalHierarchicalGraph` |
| Eq.(7) Beta-Bernoulli estimation | `chg.BetaBernoulliHead` |
| Eq.(8) differentiable sampler | `chg.DifferentiableSampler` (Kumaraswamy and Gumbel-Sigmoid) |
| Eq.(9) conditional gating | `chg.ConditionalHierarchicalGraph.forward` |
| Eq.(10) upper-level convolution and classifier | the same module, `readout='cross'` |
| Lemma 2 and Eq.(12) `L_AIR` | `air.AdaptiveInformationRegularizer` |
| Eq.(11) `L_PER` | `per.PrecursorEventRouter` |
| Eq.(13) BACC / F1 / MCC | `train_mediator.metrics` |
| Section 3.1 rarity bands | `train_mediator.rarity_bands` |

Each module docstring restates the equations it implements, so the code can be read
side by side with the method section.

## Tests

The checks run on synthetic data and need no download:

```bash
cd src
python -m tests.test_mediator   # modules, the properties asserted in the paper, all ablations
python -m tests.test_training   # rarity bands, window labels, metrics, split integrity
```

## Citation

This work was selected for an **oral presentation** at WWW 2026.

```bibtex
@inproceedings{qiu2026mediator,
  title     = {Towards Rare Social Event Prediction via Mediator Learning},
  author    = {Qiu, Mingjie and Tan, Zhiyi and Bao, Bing-Kun},
  booktitle = {Proceedings of the ACM Web Conference 2026 (WWW '26)},
  address   = {Dubai, United Arab Emirates},
  year      = {2026},
  publisher = {ACM},
  note      = {Oral presentation}
}
```

## Acknowledgments

Use of the GDELT data should follow its
[official terms](https://www.gdeltproject.org/about.html).
