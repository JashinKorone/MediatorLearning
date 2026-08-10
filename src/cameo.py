"""Build the CAMEO event taxonomy files required by the data pipeline.

`data_utils.py` and the model both depend on three nested JSON files that describe the
CAMEO hierarchy, plus the event description texts used by the semantic score of the
Precursor Event Router:

    EventRootCode.json   {root: description}
    EventBaseCode.json   {root: {base: description}}
    EventCode.json       {root: {base: {leaf: description}}}
    EventDescription.json{code: description}          (flat, all levels)

CAMEO organizes events in a tree: a 2-digit root code (01..20), a 3-digit base code and
an optional 4-digit leaf code, where a child code is prefixed by its parent code. The
official codebook is published by GDELT at

    https://www.gdeltproject.org/data/lookups/CAMEO.eventcodes.txt

Two build modes are available:

* ``codebook``  (default) uses the official codebook only. Fully deterministic and
  reproducible: 20 root, 146 base and 144 leaf codes (310 event types in total).
* ``discover``  additionally scans the region-specific export CSVs produced by
  ``data_utils.py`` and keeps the event codes that are actually observed in that region,
  including codes that are absent from the official codebook (GDELT contains a small
  number of undocumented codes). This reproduces the region-dependent ``|E|`` reported in
  the paper, and requires the export step of the pipeline to have finished.

Usage:
    python cameo.py                # codebook mode
    python cameo.py --source discover --region ME    # observed codes of one region
    python cameo.py --codebook /path/to/CAMEO.eventcodes.txt   # offline
"""

import argparse
import csv
import json
import logging as log
import os

CODEBOOK_URL = 'https://www.gdeltproject.org/data/lookups/CAMEO.eventcodes.txt'
CODEBOOK_FILE = 'CAMEO.eventcodes.txt'

EVENT_ROOT_CODE_KEY = 'EventRootCode.json'
EVENT_BASE_CODE_KEY = 'EventBaseCode.json'
EVENT_CODE_KEY = 'EventCode.json'
EVENT_DESC_KEY = 'EventDescription.json'

ROOT_LEN, BASE_LEN, LEAF_LEN = 2, 3, 4


def fetch_codebook(data_dir, codebook_path=None):
    """Return {code: description}. Downloads the official codebook if necessary."""
    local = codebook_path or os.path.join(data_dir, CODEBOOK_FILE)
    if not os.path.exists(local):
        import requests
        log.info('Downloading CAMEO codebook from %s', CODEBOOK_URL)
        response = requests.get(CODEBOOK_URL, timeout=60)
        response.raise_for_status()
        os.makedirs(os.path.dirname(local) or '.', exist_ok=True)
        with open(local, 'wb') as f:
            f.write(response.content)
    else:
        log.info('Using cached CAMEO codebook at %s', local)

    codes = {}
    with open(local, 'r', encoding='utf-8', errors='ignore') as f:
        reader = csv.reader(f, delimiter='\t')
        header = next(reader, None)
        if header and header[0].strip().upper() != 'CAMEOEVENTCODE':
            # The file has no header row; treat the first line as data.
            f.seek(0)
            reader = csv.reader(f, delimiter='\t')
        for row in reader:
            if len(row) < 2:
                continue
            code, desc = row[0].strip(), row[1].strip()
            if code:
                codes[code] = desc
    if not codes:
        raise RuntimeError('No event codes parsed from {}'.format(local))
    log.info('Parsed %d event codes from the codebook', len(codes))
    return codes


def discover_observed_codes(data_dir, region):
    """Collect the event codes that actually appear in a region's export CSVs."""
    import pandas as pd
    from tqdm import tqdm

    export_dir = os.path.join(data_dir, region, 'export')
    if not os.path.isdir(export_dir):
        raise FileNotFoundError(
            'Region export directory not found: {}. Run data_utils.py first so that the '
            'region-specific CSVs exist, or use --source codebook.'.format(export_dir))

    files = sorted(f for f in os.listdir(export_dir) if f.lower().endswith('.csv'))
    if not files:
        raise FileNotFoundError('No CSV files under {}'.format(export_dir))

    observed = set()
    columns = ['EventRootCode', 'EventBaseCode', 'EventCode']
    for name in tqdm(files, desc='Discovering codes for {}'.format(region), unit='csv'):
        try:
            df = pd.read_csv(os.path.join(export_dir, name), usecols=columns,
                             dtype=str, low_memory=False)
        except (ValueError, pd.errors.EmptyDataError):
            continue
        for col in columns:
            observed.update(df[col].dropna().str.strip().unique().tolist())
    observed.discard('')
    log.info('Observed %d distinct event codes in region %s', len(observed), region)
    return observed


def _normalize(code):
    """CAMEO codes are zero padded; some exports drop the leading zero."""
    code = code.strip()
    if not code.isdigit():
        return None
    if len(code) in (ROOT_LEN, BASE_LEN, LEAF_LEN):
        return code
    if len(code) == 1:
        return code.zfill(ROOT_LEN)
    return None


def build_taxonomy(codebook, observed=None):
    """Assemble the nested CAMEO hierarchy.

    Args:
        codebook: {code: description} from the official codebook.
        observed: optional set of codes observed in the data. When given, only observed
            codes are kept, and observed codes missing from the codebook are still
            inserted (their description falls back to the closest documented ancestor).
    Returns:
        (root_dct, base_dct, code_dct, desc_dct)
    """
    if observed is None:
        codes = set(codebook)
    else:
        codes = {c for c in (_normalize(c) for c in observed) if c}

    def describe(code):
        if code in codebook:
            return codebook[code]
        for cut in (BASE_LEN, ROOT_LEN):
            if len(code) > cut and code[:cut] in codebook:
                return '{} (undocumented sub-type of {})'.format(
                    codebook[code[:cut]], code[:cut])
        return 'Undocumented CAMEO code {}'.format(code)

    roots = sorted(c for c in codes if len(c) == ROOT_LEN)
    bases = sorted(c for c in codes if len(c) == BASE_LEN)
    leaves = sorted(c for c in codes if len(c) == LEAF_LEN)

    # Codes are only meaningful together with their ancestors; add missing ancestors so
    # that the hierarchy stays a proper tree.
    for base in bases:
        if base[:ROOT_LEN] not in roots:
            roots.append(base[:ROOT_LEN])
    for leaf in leaves:
        if leaf[:BASE_LEN] not in bases:
            bases.append(leaf[:BASE_LEN])
        if leaf[:ROOT_LEN] not in roots:
            roots.append(leaf[:ROOT_LEN])
    roots, bases = sorted(set(roots)), sorted(set(bases))

    root_dct = {r: describe(r) for r in roots}
    base_dct = {r: {} for r in roots}
    for base in bases:
        base_dct[base[:ROOT_LEN]][base] = describe(base)
    code_dct = {r: {b: {} for b in base_dct[r]} for r in roots}
    for leaf in leaves:
        code_dct[leaf[:ROOT_LEN]][leaf[:BASE_LEN]][leaf] = describe(leaf)

    desc_dct = {}
    for r in roots:
        desc_dct[r] = root_dct[r]
    for r, bs in base_dct.items():
        desc_dct.update(bs)
    for r, bs in code_dct.items():
        for b, ls in bs.items():
            desc_dct.update(ls)

    log.info('Taxonomy: %d root, %d base, %d leaf codes (%d event types in total)',
             len(roots), len(bases), len(leaves), len(roots) + len(bases) + len(leaves))
    return root_dct, base_dct, code_dct, desc_dct


def save_taxonomy(data_dir, root_dct, base_dct, code_dct, desc_dct):
    os.makedirs(data_dir, exist_ok=True)
    for name, payload in ((EVENT_ROOT_CODE_KEY, root_dct),
                          (EVENT_BASE_CODE_KEY, base_dct),
                          (EVENT_CODE_KEY, code_dct),
                          (EVENT_DESC_KEY, desc_dct)):
        path = os.path.join(data_dir, name)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
        log.info('Wrote %s', path)


def load_taxonomy(data_dir):
    """Load the taxonomy written by this script.

    Returns:
        (root_codes, base_codes, leaf_codes, parent_of, descriptions)
        ``parent_of`` maps every non-root code to its parent, which lets the structural
        score walk the CAMEO tree.
    """
    with open(os.path.join(data_dir, EVENT_ROOT_CODE_KEY), 'r', encoding='utf-8') as f:
        root_dct = json.load(f)
    with open(os.path.join(data_dir, EVENT_BASE_CODE_KEY), 'r', encoding='utf-8') as f:
        base_dct = json.load(f)
    with open(os.path.join(data_dir, EVENT_CODE_KEY), 'r', encoding='utf-8') as f:
        code_dct = json.load(f)

    desc_path = os.path.join(data_dir, EVENT_DESC_KEY)
    descriptions = {}
    if os.path.exists(desc_path):
        with open(desc_path, 'r', encoding='utf-8') as f:
            descriptions = json.load(f)

    root_codes = list(root_dct.keys())
    base_codes, leaf_codes, parent_of = [], [], {}
    for root in root_codes:
        for base in base_dct.get(root, {}):
            base_codes.append(base)
            parent_of[base] = root
            for leaf in code_dct.get(root, {}).get(base, {}):
                leaf_codes.append(leaf)
                parent_of[leaf] = base
    return root_codes, base_codes, leaf_codes, parent_of, descriptions


def main():
    log.basicConfig(level=log.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    parser = argparse.ArgumentParser(description='Build the CAMEO event taxonomy files.')
    parser.add_argument('--data_dir', default='../data', help='Directory to write the JSON files to.')
    parser.add_argument('--source', default='codebook', choices=['codebook', 'discover'],
                        help='codebook: official CAMEO codebook only (deterministic). '
                             'discover: keep the codes observed in a region.')
    parser.add_argument('--region', default=None, help="Region for --source discover, e.g. 'ME'.")
    parser.add_argument('--codebook', default=None,
                        help='Path to a local CAMEO.eventcodes.txt (skips downloading).')
    args = parser.parse_args()

    codebook = fetch_codebook(args.data_dir, args.codebook)
    observed = None
    if args.source == 'discover':
        if not args.region:
            parser.error('--source discover requires --region')
        observed = discover_observed_codes(args.data_dir, args.region)

    taxonomy = build_taxonomy(codebook, observed)
    save_taxonomy(args.data_dir, *taxonomy)
    log.info('Done. The data pipeline can now run data_utils.py.')


if __name__ == '__main__':
    main()
