import os
import time
import json
import torch
import requests
import argparse
import datetime
import urllib.parse
import numpy as np
import pandas as pd
import logging as log
from io import StringIO

from tqdm import tqdm
from pathlib import Path
from datetime import timedelta
from itertools import permutations
from zipfile import ZipFile, BadZipFile
from concurrent.futures import ThreadPoolExecutor


CHECK_URL = 'http://data.gdeltproject.org'
TARGET_URL = 'http://data.gdeltproject.org/gdeltv2/masterfilelist.txt'
DATA_DIR = '../data'
EXPORT_KEYWORD = 'export'
EXPORT_UNZIPPED_KEYWORD = 'export_unzip'
EXPORT_EXPORT_KEYWORD = 'export_export'
MENTION_KEYWORD = 'mention'
MENTION_UNZIPPED_KEYWORD = 'mention_unzip'
MENTION_EXPORT_KEYWORD = 'mention_export'
GKG_KEYWORD = 'gkg'
GKG_UNZIPPED_KEYWORD = 'gkg_unzip'
GKG_EXPORT_KEYWORD = 'gkg_export'
DATA_INDEX_DIR = os.path.join(DATA_DIR, 'index')
TS_KEY = 'ts'
MAX_DOWNLOAD_WORKERS = 50
MAX_WORKERS = 20

EXPORT_COLUMNS = ['GlobalEventID', 'Day', 'MonthYear', 'Year', 'FractionDate',
                  'Actor1Code', 'Actor1Name', 'Actor1CountryCode', 'Actor1KnownGroupCode', 'Actor1EthnicCode', 'Actor1Religion1Code', 'Actor1Religion2Code', 'Actor1Type1Code', 'Actor1Type2Code', 'Actor1Type3Code',
                  'Actor2Code', 'Actor2Name', 'Actor2CountryCode', 'Actor2KnownGroupCode', 'Actor2EthnicCode', 'Actor2Religion1Code', 'Actor2Religion2Code', 'Actor2Type1Code', 'Actor2Type2Code', 'Actor2Type3Code',
                  'IsRootEvent', 'EventCode', 'EventBaseCode', 'EventRootCode', 'QuadClass', 'GoldsteinScale', 'NumMentions', 'NumSources', 'NumArticles', 'AvgTone',
                  'Actor1Geo_Type', 'Actor1Geo_Fullname', 'Actor1Geo_CountryCode', 'Actor1GeoADM1Code', 'Actor1GeoADM2Code', 'Actor1Geo_Lat', 'Actor1Geo_Long', 'Actor1Geo_FeatureID',
                  'Actor2Geo_Type', 'Actor2Geo_Fullname', 'Actor2Geo_CountryCode', 'Actor2GeoADM1Code', 'Actor2GeoADM2Code', 'Actor2Geo_Lat', 'Actor2Geo_Long', 'Actor2Geo_FeatureID',
                  'ActionGeo_Type', 'ActionGeo_Fullname', 'ActionGeo_CountryCode', 'ActionGeoADM1Code', 'ActionGeoADM2Code', 'ActionGeo_Lat', 'ActionGeo_Long', 'ActionGeo_FeatureID',
                  'DATEADDED', 'SOURCEURL']
EXPORT_COLUMNS_SELECT = ['GlobalEventID', 'Day', 'Actor1Code', 'Actor1Name', 'Actor1CountryCode', 'Actor2Code',
                         'Actor2Name', 'Actor2CountryCode', 'EventCode', 'EventBaseCode', 'EventRootCode',
                         'ActionGeo_CountryCode', 'GoldsteinScale', 'NumMentions', 'NumSources', 'NumArticles', 'AvgTone']
EXPORT_COLUMNS_CHECK = ['ActionGeo_CountryCode']
MENTION_COLUMNS = ['GlobalEventID', 'EventTimeDate', 'MentionTimeDate', 'MentionType', 'MentionSourceName',
                   'MentionIdentifier', 'SentenceID', 'Actor1CharOffset', 'Actor2CharOffset', 'ActionCharOffset',
                   'InRawText', 'Confidence', 'MentionDocLen', 'MentionDocTone', 'MentionDocTranslationInfo', 'Extras']
EXPORT_DTYPES = {0: np.int64, 1: np.int64, 2: np.int64, 3: np.int64, 4: np.float64,
                 5: str, 6: str, 7: str, 8: str, 9: str, 10: str, 11: str, 12: str, 13: str, 14: str,
                 15: str, 16: str, 17: str, 18: str, 19: str, 20: str, 21: str, 22: str, 23: str, 24: str,
                 25: np.int64, 26: str, 27: str, 28: str, 29: np.int64, 30: np.float64, 31: np.int64, 32: np.int64, 33: np.int64, 34: np.float64,
                 35: np.int64, 36: str, 37: str, 38: str, 39: str, 40: np.float64, 41: np.float64, 42: str,
                 43: np.int64, 44: str, 45: str, 46: str, 47: str, 48: np.float64, 49: np.float64, 50: str,
                 51: np.int64, 52: str, 53: str, 54: str, 55: str, 56: np.float64, 57: np.float64, 58: str,
                 59: np.int64, 60: str}
MENTION_DTYPES = {0: np.int64, 1: np.int64, 2: np.int64, 3: np.int64, 4: str, 5: str, 6: np.int64, 7: np.int64,
                  8: np.int64, 9: np.int64, 10: np.int64, 11: np.int64, 12: np.int64, 13: np.float64, 14: str, 15: str}

# Region-specified values
ME_CAMEO = ['ME', 'BHR', 'CYP', 'EGY', 'IRN', 'IRQ', 'ISR', 'JOR', 'KWT', 'LBN', 'OMN', 'QAT', 'SAU', 'SYR', 'TUR', 'ARE', 'YEM', 'PSE']
ME_FIPS10 = ['ME', 'BA', 'CY', 'EG', 'IR', 'IZ', 'IS', 'JO', 'KU', 'LE', 'MU', 'QA', 'SA', 'SY', 'TU', 'AE', 'YE', 'WE']

EUR_CAMEO = ["EUR", "UKR", "RUS", "DEU", "FRA", "GBR", "POL", "ITA", "ESP", "BLR", "SRB", "HUN", "BEL", "NLD", "SWE", "FIN"]
EUR_FIPS10 = ["EUR", "UP", "RS", "GM", "FR", "UK", "PL", "IT", "SP", "BO", "RI", "HU", "BE", "NL", "SW", "FI"]

EVENT_CODE_KEY = 'EventCode.json'
EVENT_BASE_CODE_KEY = 'EventBaseCode.json'
EVENT_ROOT_CODE_KEY = 'EventRootCode.json'
GRAPH_KEY = 'graph.cpt'
TS_TYPE = ['ts', 'articles', 'mentions', 'sources']

# ========== Begin of  user-defined values ==========
data_types2download = [EXPORT_KEYWORD]
data_types2unzip = [(EXPORT_UNZIPPED_KEYWORD, EXPORT_KEYWORD)]
data_types2export = [(EXPORT_EXPORT_KEYWORD, EXPORT_UNZIPPED_KEYWORD)]
'''
In our case, we just need the EXPORT class to form the time series. 
If you need to process the MENTION and GKG classes, please add their KEYWORD, UNZIPPED_KEYWORD and EXPORT KEYWORD above. 
'''
regions2process = ['EUR']
'''
In our case, we process two regions: Middle East (ME) and Europe (EUR). 
If you need to process other regions, please first add their CAMEO FIPS10 codes in the region-specified value sections, 
and then add them above. 
'''
horizon = [7]
"""
Determine the rolling window size for each region. 
"""

# ========== End of user-defined values ==========


def check_website_availability(url):
    log.info('Checking connectivity for GDELT website...')
    try:
        response = requests.get(url, timeout=30)
        if response.status_code == 200:
            return True
        else:
            return False
    except requests.exceptions.RequestException as e:
        print(f"The website unavailable with exception: {e}")
        return False

def download_index(url, fp):
    folder = Path(fp)
    folder.mkdir(parents=True, exist_ok=True)
    # current_date = datetime.datetime.now().strftime('%Y%m%d')
    current_date = '20250328'
    fp = fp + f'/index-{current_date}.txt'

    if os.path.exists(fp):
        return fp
    response = requests.get(url)
    with open(fp, 'wb') as f:
        f.write(response.content)
    return fp

def download_zips(url, fp):
    folder = Path(fp)
    folder.mkdir(parents=True, exist_ok=True)

    # Check if the file to be downloaded exists. If so, skip
    parsed_url = urllib.parse.urlparse(url)
    path = parsed_url.path
    fn = os.path.split(path)[-1]
    timestamp = fn.split('.')[0]
    download_fp = os.path.join(folder, fn)
    if os.path.exists(download_fp):
        return None
    # Start Downloading
    try:
        response = requests.get(url, timeout=30, stream=True)
        response.raise_for_status()
        with open(download_fp, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
    except requests.exceptions.RequestException:
        pass
    time.sleep(0.5)
    return fn

def unzip(unzipped, zipped):
    unz_target = os.path.join(DATA_DIR, unzipped)
    fp = os.path.join(DATA_DIR, zipped)
    folder = Path(unz_target)
    folder.mkdir(parents=True, exist_ok=True)

    zip_files = [os.path.join(fp, fn) for fn in os.listdir(fp) if fn.endswith('.zip')]
    broken_zips_lst = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as exe2:
        for broken_zip in list(tqdm(exe2.map(lambda x: extract_zip(x, unz_target), zip_files),
                                    desc=f"Unzipping {zipped} to {unzipped}", total=len(zip_files), unit="zip")):
            broken_zips_lst.append(broken_zip)

    broken_zips_lst = [x for x in broken_zips_lst if x is not None]
    if len(broken_zips_lst) == 0:
        log.info(f"Unzipping complete. No broken zips reported.")
    elif len(broken_zips_lst) > 0:
        log.info(
            f"Unzipping complete. {len(broken_zips_lst)} broken zips, please consider rerun this script to re-download "
            f"these files.")
    else:
        log.info(f"Unzipping failed, please check the code.")

def extract_zip(zip_file, target_file):
    name_without_ext = os.path.splitext(os.path.basename(zip_file))[0]
    unzip_file = os.path.join(target_file, name_without_ext)
    if os.path.exists(unzip_file):
        return None
    try:
        with ZipFile(zip_file, 'r') as fz:
            fz.extractall(target_file)
        return None
    except BadZipFile:
        os.remove(zip_file)
        return zip_file

def merge_dfs(date_files, exp_folder, key):
    date, files = date_files
    daily_data = []
    output_file = os.path.join(exp_folder, f'{date.strftime("%Y%m%d")}.csv')
    if os.path.exists(output_file):
        return
    if key == EXPORT_EXPORT_KEYWORD:
        dtypes = EXPORT_DTYPES
        columns = EXPORT_COLUMNS
    elif key == MENTION_EXPORT_KEYWORD:
        dtypes = MENTION_DTYPES
        columns = MENTION_COLUMNS
    elif key == GKG_EXPORT_KEYWORD:
        raise NotImplementedError
    else:
        raise ValueError
    for file in files:
        try:
            df = pd.read_csv(file, dtype=dtypes, header=None, sep='\t')
            daily_data.append(df)
        except pd.errors.EmptyDataError:
            log.debug(f'Warning: file {file} is empty')
        except FileNotFoundError:
            log.debug(f'Warning: file {file} does not exist')
        except ValueError as e:
            log.error(f'ValueError in file {file}: {e}')
            fixed_data = []

            with open(file, 'r', encoding='utf-8') as f:
                for row_num, line in enumerate(f):
                    try:
                        line_buffer = StringIO(line)
                        row_df = pd.read_csv(line_buffer, dtype=dtypes, header=None, sep='\t')
                        fixed_data.append(row_df)
                    except ValueError:
                        pass
            fixed_df = pd.concat(fixed_data, ignore_index=True)
            daily_data.append(fixed_df)

    if daily_data:
        combined_df = pd.concat(daily_data, ignore_index=True)
        combined_df.columns = columns
        combined_df.to_csv(output_file, index=False)


def process_data_export(date_files, r, c):
    file = os.path.join(DATA_DIR, EXPORT_EXPORT_KEYWORD, date_files)
    save_file = os.path.join(DATA_DIR, r, c, date_files)
    if os.path.exists(save_file):
        return
    try:
        # 1: Dropping columns that have too many NA values
        df = pd.read_csv(file, low_memory=True, dtype=EXPORT_DTYPES)
        df = df[EXPORT_COLUMNS_SELECT]

        # 2: Removing rows from the DataFrame where critical data points are missing.
        df.dropna(subset=EXPORT_COLUMNS_CHECK, inplace=True)

        # 3: Splitting the worldwide dataset to district-specific dataset
        if r == 'ME':
            mask = df['ActionGeo_CountryCode'].isin(ME_FIPS10)
        elif r == 'EUR':
            mask = df['ActionGeo_CountryCode'].isin(EUR_FIPS10)
        else:
            raise NotImplementedError
        df = df[mask]
        df.to_csv(save_file, index=False)
    except PermissionError:
        log.info('PermissionError with file {}'.format(file))
    except ValueError as e:
        log.info(f'ValueError with file {file} with {e}')
        fixed_df = pd.read_csv(file, dtype={'EventCode': str, 'EventBaseCode': str, 'EventRootCode': str}, low_memory=False)
        fixed_df.dropna(subset=['GlobalEventID'], inplace=True)
        fixed_dtypes = dict(zip(EXPORT_COLUMNS, EXPORT_DTYPES.values()))
        fixed_df = fixed_df.astype(fixed_dtypes)
        fixed_df = fixed_df[EXPORT_COLUMNS_SELECT]
        fixed_df.dropna(subset=EXPORT_COLUMNS_CHECK, inplace=True)
        if r == 'ME':
            mask = fixed_df['ActionGeo_CountryCode'].isin(ME_FIPS10)
        elif r == 'EUR':
            mask = fixed_df['ActionGeo_CountryCode'].isin(EUR_FIPS10)
        else:
            raise NotImplementedError
        fixed_df = fixed_df[mask]
        fixed_df.to_csv(save_file, index=False)

def process_data_mention(date_files, r, c):
    raise NotImplementedError

def process_data_gkg(date_files, r, c):
    raise NotImplementedError

def generate_date_list(start, end):
    start_date = datetime.datetime.strptime(start, "%Y%m%d")
    end_date = datetime.datetime.strptime(end, "%Y%m%d")

    if start_date > end_date:
        return []

    date_lst = []
    current_date = start_date

    while current_date <= end_date:
        date_lst.append(current_date.strftime("%Y%m%d"))
        current_date += timedelta(days=1)

    return date_lst

def add_prefix_to_filenames(file_list, prefix_path):
    prefixed_file_lst = []
    for file in file_list:
        prefixed_filename = os.path.join(prefix_path, file)
        prefixed_file_lst.append(prefixed_filename)
    return prefixed_file_lst

def export2ts(df):
    overall_dct = {}
    overall_num_articles_dct = {}
    overall_num_sources_dct = {}
    overall_num_mentions_dct = {}
    agg_funcs = {
        'NumArticles': 'sum',
        'NumSources': 'sum',
        'NumMentions': 'sum'
    }
    # Process EventRootCode
    if 'EventRootCode' in df.columns and root_code_lst:
        grouped_root = df.groupby('EventRootCode')
        root_counts = grouped_root.size()
        root_sums = grouped_root.agg(agg_funcs)
        for root_code in root_code_lst:
            overall_dct[root_code] = root_counts.get(root_code, 0)
            if root_code in root_sums.index:
                overall_num_articles_dct[root_code] = root_sums.loc[root_code, 'NumArticles']
                overall_num_sources_dct[root_code] = root_sums.loc[root_code, 'NumSources']
                overall_num_mentions_dct[root_code] = root_sums.loc[root_code, 'NumMentions']
            else:
                overall_num_articles_dct[root_code] = 0
                overall_num_sources_dct[root_code] = 0
                overall_num_mentions_dct[root_code] = 0
    # Process EventBaseCode
    if 'EventBaseCode' in df.columns and base_code_lst:
        grouped_base = df.groupby('EventBaseCode')
        base_counts = grouped_base.size()
        base_sums = grouped_base.agg(agg_funcs)
        for base_code in base_code_lst:
            overall_dct[base_code] = base_counts.get(base_code, 0)
            if base_code in base_sums.index:
                overall_num_articles_dct[base_code] = base_sums.loc[base_code, 'NumArticles']
                overall_num_sources_dct[base_code] = base_sums.loc[base_code, 'NumSources']
                overall_num_mentions_dct[base_code] = base_sums.loc[base_code, 'NumMentions']
            else:
                overall_num_articles_dct[base_code] = 0
                overall_num_sources_dct[base_code] = 0
                overall_num_mentions_dct[base_code] = 0
    # Process EventCode
    if 'EventCode' in df.columns and code_lst:
        grouped_code = df.groupby('EventCode')
        code_counts = grouped_code.size()
        code_sums = grouped_code.agg(agg_funcs)
        for event_code in code_lst:
            overall_dct[event_code] = code_counts.get(event_code, 0)
            if event_code in code_sums.index:
                overall_num_articles_dct[event_code] = code_sums.loc[event_code, 'NumArticles']
                overall_num_sources_dct[event_code] = code_sums.loc[event_code, 'NumSources']
                overall_num_mentions_dct[event_code] = code_sums.loc[event_code, 'NumMentions']
            else:
                overall_num_articles_dct[event_code] = 0
                overall_num_sources_dct[event_code] = 0
                overall_num_mentions_dct[event_code] = 0

        # Data format: {'Code': Num, 'Code': Num, ...}
    return overall_dct, overall_num_articles_dct, overall_num_sources_dct, overall_num_mentions_dct

def process_timestep(fn):
    def merge_df(code, dct, new_dct):
        if code not in dct:
            dct[code] = [new_dct]
        else:
            dct[code].append(new_dct)
    def process_country_timestep(cameo, fips, df):
        masked = df['ActionGeo_CountryCode'] == fips
        df = df[masked]
        ts_dct, article_dct, source_dct, mention_dct = export2ts(df)
        merge_df(cameo, country_df_dct, ts_dct)
        merge_df(cameo, country_df_article_dct, article_dct)
        merge_df(cameo, country_df_mention_dct, mention_dct)
        merge_df(cameo, country_df_source_dct, source_dct)

    region_raw_df = pd.read_csv(fn, dtype={'EventCode': str, 'EventBaseCode': str, 'EventRootCode': str},
                                low_memory=False)
    region_ts_dct, region_article_dct, region_source_dct, region_mention_dct = export2ts(region_raw_df)
    region_ts_lst.append(region_ts_dct)
    region_article_lst.append(region_article_dct)
    region_mention_lst.append(region_mention_dct)
    region_source_lst.append(region_source_dct)

    if region == 'ME':
        for country_cameo, country_fips10 in zip(ME_CAMEO, ME_FIPS10):
            process_country_timestep(country_cameo, country_fips10, region_raw_df)
    elif region == 'EUR':
        for country_cameo, country_fips10 in zip(EUR_CAMEO, EUR_FIPS10):
            process_country_timestep(country_cameo, country_fips10, region_raw_df)
    else:
        raise ValueError(f'Unknown region {region}')

def region_column_fill_and_sort(data_lst):
    data_df = pd.DataFrame(data_lst).fillna(0).astype(np.int32)
    sorted_columns = sorted(data_df.columns.tolist())
    data_df = data_df.reindex(columns=sorted_columns)
    data_df['dates'] = dates
    data_df.set_index('dates', inplace=True)
    return data_df.stack().to_frame()

def country_column_fill_and_sort(data_lst):
    data_df = pd.DataFrame(data_lst).fillna(0).astype(np.int32)
    sorted_columns = sorted(data_df.columns.tolist())
    data_df = data_df.reindex(columns=sorted_columns)
    data_df['dates'] = dates
    data_df.set_index('dates', inplace=True)
    return data_df.stack().to_frame()

def generate_graph(fp):
    root_nodes = root_code_lst
    stem_nodes = base_code_lst
    leaf_nodes = code_lst
    all_nodes = root_nodes + stem_nodes + leaf_nodes
    node2idx = {node: idx for idx, node in enumerate(all_nodes)}

    node_levels = [0] * len(root_nodes) + [1] * len(stem_nodes) + [2] * len(leaf_nodes)

    # Assign edges within one level with initial value
    geo_df_lst = []
    for level in [root_nodes, stem_nodes, leaf_nodes]:
        level = [node2idx[iom] for iom in level]
        permutations_list = list(permutations(level, 2))
        df = pd.DataFrame(permutations_list, columns=['src', 'tgt'])
        df['weight'] = 1.0/np.sqrt(len(df))
        geo_df_lst.append(df)
    geo_all = pd.concat(geo_df_lst, ignore_index=True)
    geo_index_src = list(geo_all['src'])
    geo_index_tgt = list(geo_all['tgt'])
    geo_weight = list(geo_all['weight'])
    assert len(geo_weight) == len(geo_index_tgt) == len(geo_index_src)

    # Assign edges between different levels with initial value
    parent_id, child_id= [], []
    for root in root_nodes:
        topo_tgt = list(base_code_dct[root].keys())
        root2idx = node2idx[root]
        topo_tgt2idx = [node2idx[item] for item in topo_tgt]
        parent_id.extend([root2idx] * len(topo_tgt))
        child_id.extend(topo_tgt2idx)
        for base in topo_tgt:
            topo_sub_tgt = list(code_dct[root][base].keys())
            base2idx = node2idx[base]
            topo_sub_tgt2idx = [node2idx[item] for item in topo_sub_tgt]
            parent_id.extend([base2idx] * len(topo_sub_tgt))
            child_id.extend(topo_sub_tgt2idx)
    topo_index_src = parent_id + child_id
    topo_index_tgt = child_id + parent_id
    topo_weight = [sum(geo_weight) / len(geo_weight)] * len(topo_index_src)
    assert len(topo_weight) == len(topo_index_src) == len(topo_index_tgt)

    edge_index_src = topo_index_src + geo_index_src
    edge_index_tgt = topo_index_tgt + geo_index_tgt

    graph_info = {
        'edge_index': torch.LongTensor([edge_index_src, edge_index_tgt]),
        'edge_weight': torch.FloatTensor(topo_weight + geo_weight),
        'edge_type': torch.LongTensor(np.array([0]*len(topo_weight) + [1]*len(geo_weight))),
        'node_name': all_nodes,
        'node_type': torch.LongTensor(node_levels)
    }
    torch.save(graph_info, fp)
    return graph_info, all_nodes

def add_rolling_features(df_dir, df_save_dir, horizon):
    df = pd.read_csv(df_dir, index_col=['node', 'dates'], dtype={'node': str})
    cols = df.columns.tolist()
    rolling_cols = {f"{col}_rolling": np.log1p(df[col].rolling(horizon).sum()) for col in cols}
    target_cols = {f'{col}_target': np.log1p(df[col].rolling(horizon).sum().shift(1-horizon)) for col in cols}
    log_cols = {f"{col}_log1p": np.log1p(df[col]) for col in cols}
    ext_cols = rolling_cols | target_cols | log_cols
    ext_cols_df = pd.DataFrame(ext_cols)
    df = pd.concat([df, ext_cols_df], axis=1).fillna(0)
    if region == 'ME':
        priority_cols = ['ME', 'ME_log1p', 'ME_rolling', 'ME_target']
    elif region == 'EUR':
        priority_cols = ['EUR', 'EUR_log1p', 'EUR_rolling', 'EUR_target']
    else:
        raise NotImplementedError

    all_cols = df.columns.tolist()
    other_cols = [col for col in all_cols if col not in priority_cols]
    other_cols.sort()
    final_col_order = priority_cols + other_cols
    df = df[final_col_order]

    df.to_csv(df_save_dir, index=True)


def filter_index_by_date(index_df, start_date=None, end_date=None):
    """Keep only the index rows whose file timestamp falls inside ``[start, end]``.

    The master file list covers the whole GDELT 2.0 archive (about 37 GB of zips), so
    restricting it to the period actually used by the paper avoids downloading data that
    is then discarded.
    """
    if not start_date and not end_date:
        return index_df
    stamps = index_df['url'].str.extract(r'/(\d{14})\.', expand=False).str[:8]
    keep = stamps.notna()
    if start_date:
        keep &= stamps >= pd.to_datetime(start_date).strftime('%Y%m%d')
    if end_date:
        keep &= stamps <= pd.to_datetime(end_date).strftime('%Y%m%d')
    log.info('Index filtered to %s .. %s: %d of %d entries kept',
             start_date or 'begin', end_date or 'end', int(keep.sum()), len(index_df))
    return index_df[keep]


if __name__ == '__main__':
    log.basicConfig(level=log.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    parser = argparse.ArgumentParser(
        description='Download and preprocess the GDELT event data.')
    parser.add_argument('--regions', nargs='+', default=regions2process,
                        help='Regions to process, e.g. --regions ME EUR')
    parser.add_argument('--start_date', default='2015-02-18',
                        help='First day to download (the GDELT 2.0 archive starts here).')
    parser.add_argument('--end_date', default='2022-03-01', help='Last day to download.')
    cli_args = parser.parse_args()
    regions2process = list(cli_args.regions)
    log.info('Processing regions: %s', regions2process)

    # url_status = check_website_availability(CHECK_URL)
    # assert url_status

    # Download the index file for all csvs
    index = download_index(TARGET_URL, DATA_INDEX_DIR)
    log.info('Analyzing downloaded index file...')
    index_df = pd.read_csv(index, low_memory=False, header=None, sep=' ')
    index_df.columns = ['id', 'MD5', 'url']
    index_df = filter_index_by_date(index_df, cli_args.start_date, cli_args.end_date)

    # Download zips according to the index file
    missing_lst = []
    for k in data_types2download:
        target_df = index_df[index_df['url'].str.contains(k, na=False)]
        urls = target_df['url'].tolist()
        data_dir = os.path.join(DATA_DIR, k)
        lst = []
        with ThreadPoolExecutor(max_workers=MAX_DOWNLOAD_WORKERS) as exe1:
            for missing in list(tqdm(exe1.map(lambda url: download_zips(url, data_dir)
                    , urls), total=len(urls), desc=k, unit='url')):
                lst.append(missing)
        lst = [x for x in lst if x is not None]
        missing_lst.append(lst)
    for i, k in enumerate(data_types2download):
        log.info(f'Missing {len(missing_lst[i])} {k} urls')

    # Extract downloaded zips
    log.info('Extracting downloaded zip files...')
    for unz, z in data_types2unzip:
        unzip(unz, z)

    # Merge csvs into daily organized format
    log.info('Merging extracted csv into daily organized format...')
    for exp, unz in data_types2export:
        export_folder = Path(os.path.join(DATA_DIR, exp))
        export_folder.mkdir(parents=True, exist_ok=True)
        merge_target = os.path.join(DATA_DIR, unz)
        csv_files = [f for f in os.listdir(merge_target) if (f.endswith('.csv') or f.endswith('.CSV'))]
        daily_files = {}
        for filename in csv_files:
            try:
                timestamp_str = filename.split('.')[0]
                dt = datetime.datetime.strptime(timestamp_str, '%Y%m%d%H%M%S')
                dt = dt.date()
                if dt not in daily_files:
                    daily_files[dt] = []
                daily_files[dt].append(os.path.join(merge_target, filename))
            except ValueError:
                log.info(f'Skipping {filename}')

        for item in tqdm(daily_files.items(), total=len(daily_files), desc='Merging', unit='csv'):
            merge_dfs(item, export_folder, exp)

    # Refactor merged csvs by regions
    for region in regions2process:
        for datatype in data_types2download:
            if datatype == EXPORT_KEYWORD:
                read_dir = os.path.join(DATA_DIR, EXPORT_EXPORT_KEYWORD)
                save_dir = os.path.join(DATA_DIR, region, datatype)
                save_path = Path(save_dir)
                save_path.mkdir(parents=True, exist_ok=True)

                csv_files = [f for f in os.listdir(read_dir) if (f.endswith('.csv')) or (f.endswith('.CSV'))]
                for file_name in tqdm(csv_files, desc=f'Inspecting {datatype} for {region}', total=len(csv_files), unit='csv'):
                    process_data_export(file_name, region, datatype)
            elif datatype == MENTION_KEYWORD:
                process_data_mention(None, region, datatype)

            elif datatype == GKG_KEYWORD:
                process_data_gkg(None, region, datatype)

            else:
                raise NotImplementedError

    # Discover event topologies to generate time-series and hierarchical graph
    log.info('Discovering event topologies...')
    code_dir = os.path.join(DATA_DIR, EVENT_CODE_KEY)
    base_code_dir = os.path.join(DATA_DIR, EVENT_BASE_CODE_KEY)
    root_code_dir = os.path.join(DATA_DIR, EVENT_ROOT_CODE_KEY)
    for path in (code_dir, base_code_dir, root_code_dir):
        if not os.path.exists(path):
            raise FileNotFoundError(
                'CAMEO taxonomy file missing: {}. Build the taxonomy first with '
                '"python cameo.py --data_dir {}".'.format(path, DATA_DIR))
    with open(code_dir, 'r') as f:
        code_dct = json.load(f)
    with open(base_code_dir, 'r') as f:
        base_code_dct = json.load(f)
    with open(root_code_dir, 'r') as f:
        root_code_dct = json.load(f)
    root_code_lst = list(root_code_dct.keys())
    base_code_lst = []
    for root_codes in root_code_lst:
        base_content = base_code_dct[root_codes]
        base_code_lst.append(list(base_content.keys()))
    assert len(base_code_lst) == len(root_code_lst)
    code_lst = []
    for i, root_codes in enumerate(root_code_lst):
        root_content = code_dct[root_codes]
        for j, base_codes in enumerate(base_code_lst[i]):
            base_content = root_content[base_codes]
            if base_content:
                code_lst.append(list(base_content.keys()))
    base_code_lst = [item for sublist in base_code_lst for item in sublist]
    code_lst = [item for sublist in code_lst for item in sublist]

    if EXPORT_KEYWORD in data_types2download:
        log.info('Refactor export csvs to time-series...')
        for region in regions2process:
            read_dir = os.path.join(DATA_DIR, region, EXPORT_KEYWORD)
            save_dir = os.path.join(DATA_DIR, region, TS_KEY)
            if os.path.exists(save_dir):
                log.info(f'Time-series for region {region} already exists, skipping...')
                continue
            save_path = Path(save_dir)
            save_path.mkdir(parents=True, exist_ok=True)
            csv_files = [f for f in os.listdir(read_dir) if (f.endswith('.csv')) or (f.endswith('.CSV'))]
            start_date_str = os.path.splitext(csv_files[0])[0]
            end_date_str = os.path.splitext(csv_files[-1])[0]
            dt_lst = generate_date_list(start_date_str, end_date_str)
            prefixed_read_dir = add_prefix_to_filenames(csv_files, read_dir)
            region_ts_lst, region_article_lst, region_mention_lst, region_source_lst = [], [], [], []
            country_df_dct, country_df_article_dct, country_df_mention_dct, country_df_source_dct = {}, {}, {}, {}
            for read_dir in tqdm(prefixed_read_dir, total=len(prefixed_read_dir),
                                 desc=f'Inspecting timestep for {region}', unit='file'):
                process_timestep(read_dir)

            dates = pd.to_datetime(dt_lst)
            region_lsts = {
                'ts': region_ts_lst,
                'articles': region_article_lst,
                'mentions': region_mention_lst,
                'sources': region_source_lst,
            }
            region_dfs = {}
            for name, r_lst in region_lsts.items():
                rdf = region_column_fill_and_sort(r_lst)
                rdf.columns = [region]
                rdf.index.names = ['dates', 'node']
                rdf = rdf.reorder_levels(['node', 'dates'])
                rdf.sort_index(sort_remaining=True, inplace=True)
                region_dfs.update({name: rdf})

            countries = country_df_dct.keys()
            country_dfs = {
                'ts': country_df_dct,
                'articles': country_df_article_dct,
                'mentions': country_df_mention_dct,
                'sources': country_df_source_dct,
            }
            for name, cdf_dct in country_dfs.items():
                country_df_lst = []
                for country in countries:
                    cdf = country_column_fill_and_sort(cdf_dct[country])
                    cdf.columns = [country]
                    cdf.index.names = ['dates', 'node']
                    cdf = cdf.reorder_levels(['node', 'dates'])
                    cdf.sort_index(sort_remaining=True, inplace=True)
                    country_df_lst.append(cdf)
                merged_c = pd.concat(country_df_lst, axis=1).fillna(0)
                merged_rc = pd.concat([region_dfs[name], merged_c], axis=1).fillna(0).astype(np.int32)
                merged_rc.to_csv(os.path.join(save_dir, f'{name}.csv'))


    # Generate initial hierarchical graph
    graph_fp = os.path.join(DATA_DIR, GRAPH_KEY)
    if not os.path.exists(graph_fp):
        log.info('Generating initial hierarchical graph...')
        _, nodes = generate_graph(graph_fp)
    else:
        log.info('Graph already exists, skipping...')


    # Construct rolling features
    for region in regions2process:
        for file_name in tqdm(TS_TYPE, desc=f"Constructing rolling features for {region}"):
            for forecast_day in horizon:
                read_dir = os.path.join(DATA_DIR, region, 'ts', f'{file_name}.csv')
                save_dir = os.path.join(DATA_DIR, region, 'ts', f'{file_name}_{forecast_day}.csv')
                if os.path.exists(save_dir):
                    continue
                add_rolling_features(read_dir, save_dir, forecast_day)


    log.info('Congrats! All jobs done!')
    log.info('The folder ../data/export, ../data/export_unzip and ../data/export_export can be deleted to reclaim disk space.')


def load_saved_dfs(config, data_fp_lst, dataset):
    ttype_df_dct = {}
    event_type_lst, date_lst = [], []
    forecast_date_ts = pd.to_datetime(config.forecast_date)
    for l, dtype in enumerate(TS_TYPE):
        df = pd.read_csv(data_fp_lst[l], parse_dates=['dates'], dtype={'node': str}, index_col=['node', 'dates'],
                         low_memory=False)
        df = df[(df.index.get_level_values('dates') >= config.start_date) &
                (df.index.get_level_values('dates') <= forecast_date_ts + pd.Timedelta(days=30))]
        ttype_df_dct.update({dtype: df})
        if not event_type_lst and not date_lst:
            event_type_lst = df.index.get_level_values(0).unique().tolist()
            date_lst = df.index.get_level_values(1).unique().tolist()
        else:
            assert event_type_lst == df.index.get_level_values(0).unique().tolist()
            assert date_lst == df.index.get_level_values(1).unique().tolist()

    if dataset == 'ME':
        country_code_lst = ME_CAMEO
    elif dataset == 'EUR':
        country_code_lst = EUR_CAMEO
    else:
        raise ValueError('Dataset incorrect')
    log.info(f'# Event Types: {len(event_type_lst)}, # Countries: {len(country_code_lst)}, # Dates: {len(date_lst)}, '
             f'Max Date: {date_lst[-1].date()}')

    log.info(f'Step 1: Building features...')
    country2df_dct = {}
    for c in country_code_lst:
        country_wise_df_lst = []
        for ttype, df in ttype_df_dct.items():
            df[f'{c}_target'] = np.expm1(df[f'{c}_target'])
            contains_substring = df.columns.str.contains(c)
            df = df.loc[:, contains_substring]
            df = df.rename(columns={f'{c}': f'{c}_{ttype}', f'{c}_log1p': f'{c}_{ttype}_log1p',
                                    f'{c}_rolling': f'{c}_{ttype}_rolling',
                                    f'{c}_target': f'{c}_{ttype}_target'})
            for f_days in range(7, config.horizon+1, 7):
                fea = f'{c}_{ttype}.rolling({f_days}).sum()'
                df[fea] = df[f'{c}_{ttype}'].rolling(f_days).sum().fillna(0)
                fea = f'{c}_{ttype}.rolling({f_days}).sum().shift({f_days})'
                df[fea] = df[f'{c}_{ttype}'].rolling(f_days).sum().shift(f_days).fillna(0)
            country_wise_df_lst.append(df)
        country_wise_df = pd.concat(country_wise_df_lst, axis=1)

        # Add weekday features
        date_index_values = country_wise_df.index.get_level_values('dates')
        country_wise_df['weekday'] = date_index_values.weekday
        country2df_dct.update({f'{c}': country_wise_df})

    log.info(f'Step 2: Building tensors...')

    country2df_output_dct = {}
    for c, c_df in country2df_dct.items():
        feas = c_df.columns[c_df.columns.str.contains('log1p|rolling|weekday', regex=True)].tolist()
        labels = c_df.columns[c_df.columns.str.contains('target', regex=True)].tolist()
        fea_matrix = c_df[feas].to_xarray().to_array().to_numpy().transpose((1, 2, 0))
        label_matrix = c_df[labels].to_xarray().to_array().to_numpy().transpose((1, 2, 0))

        used_dates = list(map(lambda x: x.date(), date_lst))
        day_inputs, outputs, label_dates = [], [], []
        label2idx = {label: idx for idx, label in enumerate(labels)}
        label_idx = label2idx[f'{c}_{config.label}']

        for day_idx in range(config.lookback_days-config.fea_day_offset, len(used_dates)):
            cur_date_end = day_idx + config.fea_day_offset
            cur_date_start = cur_date_end - config.lookback_days
            day_input = fea_matrix[:, cur_date_start:cur_date_end, :].copy()
            if day_idx + config.lookahead_days > len(used_dates):
                tmp = label_matrix[:, day_idx:day_idx + config.lookahead_days, label_idx].copy()
                sz = tmp.shape
                tmp_empty = np.zeros((sz[0], config.lookahead_days - sz[1]))
                output = np.concatenate([tmp, tmp_empty], axis=1)
            else:
                output = label_matrix[:, day_idx:day_idx + config.lookahead_days, label_idx].copy()
            day_inputs.append(day_input)
            outputs.append(output)
            label_dates.append(used_dates[day_idx])

        day_inputs = np.stack(day_inputs, axis=0)
        # Size of day_inputs: [num_samples, num_nodes, lookback_days, day_feature_dim]
        outputs = np.stack(outputs, axis=0)
        # Size of outputs: [num_samples, num_nodes, 1]
        assert isinstance(outputs, np.ndarray)
        outputs_mask = (outputs > 0).astype(np.uint8)
        # 1/0 array of outputs: [num_samples, num_nodes, 1]
        # outputs_mask = balance_sparsity(outputs_mask)

        day_inputs = torch.from_numpy(day_inputs).float()
        outputs = torch.from_numpy(outputs).float()
        outputs_mask = torch.from_numpy(outputs_mask).byte()
        assert day_inputs.shape[-1] == len(feas)

        country2df_output_dct.update({f'{c}': (day_inputs, outputs, outputs_mask, label_dates, fea_matrix, feas)})

    log.info(f'Step 3: Identifying BS events...')
    flattened_df_list = []
    for c, df in country2df_dct.items():
        first_col_df = df.iloc[:, 0].unstack(level='dates')
        flattened_df_list.append(first_col_df)

    regional_sum_df = flattened_df_list[0].copy()
    for cid in range(1, len(flattened_df_list)):
        regional_sum_df= regional_sum_df.add(flattened_df_list[cid], fill_value=0)

    is_zero_df = (regional_sum_df == 0).astype(int)

    zero_counts_per_node = is_zero_df.sum(axis=1)
    total_counts_per_node = is_zero_df.count(axis=1)
    zero_rate_per_node = (zero_counts_per_node / total_counts_per_node).fillna(0)
    non_zero_rate_per_node = 1 - zero_rate_per_node

    r1_nodes = non_zero_rate_per_node[
        (non_zero_rate_per_node >= 0) & (non_zero_rate_per_node <= 0.01)
        ].to_dict()

    r2_nodes = non_zero_rate_per_node[
        (non_zero_rate_per_node > 0.01) & (non_zero_rate_per_node <= 0.05)
        ].to_dict()

    r3_nodes = non_zero_rate_per_node[
        (non_zero_rate_per_node > 0.05) & (non_zero_rate_per_node <= 0.10)
        ].to_dict()

    r4_nodes = non_zero_rate_per_node[
        non_zero_rate_per_node > 0.10
        ].to_dict()

    bs_events_lst = list(r1_nodes.keys()) + list(r2_nodes.keys()) + list(r3_nodes.keys())
    regular_events_lst = r4_nodes

    rare_event_info = {
        'r1_nodes': r1_nodes,
        'r2_nodes': r2_nodes,
        'r3_nodes': r3_nodes,
        'r4_nodes': r4_nodes,
        'rare_events': bs_events_lst,
        'regular_events': regular_events_lst
    }

    with open(os.path.join(DATA_DIR, EVENT_CODE_KEY), 'r') as f:
        level3_codes = json.load(f)
    with open(os.path.join(DATA_DIR, EVENT_BASE_CODE_KEY), 'r') as f:
        level2_codes = json.load(f)
    with open(os.path.join(DATA_DIR, EVENT_ROOT_CODE_KEY), 'r') as f:
        level1_codes = json.load(f)
    level1_code_lst = list(level1_codes.keys())
    level2_code_lst = []
    for level1_codes in level1_code_lst:
        level2_content = level2_codes[level1_codes]
        level2_code_lst.append(list(level2_content.keys()))
    assert len(level2_code_lst) == len(level1_code_lst)
    level3_code_lst = []
    for idx, level1_code in enumerate(level1_code_lst):
        level1_content = level3_codes[level1_code]
        for idx2, level2_code in enumerate(level2_code_lst[idx]):
            level2_content = level1_content[level2_code]
            if level2_content:
                level3_code_lst.append(list(level2_content.keys()))
    level2_code_lst = [l for sublist in level2_code_lst for l in sublist]
    level3_code_lst = [l for sublist in level3_code_lst for l in sublist]

    hierarchical_event_info = {
        'root_event': level1_code_lst,
        'base_event': level2_code_lst,
        'rare_event': level3_code_lst
    }

    # The model operates on the aggregated regional series, so the per-country frames are
    # dropped and only the regional aggregate is kept.
    if getattr(config, 'regional_only', False):
        country_code_lst = [config.dataset]
        country2df_output_dct = {config.dataset: country2df_output_dct[config.dataset]}

    return country_code_lst, event_type_lst, country2df_output_dct, rare_event_info, hierarchical_event_info


def balance_sparsity(array, fill_value=1):
    balanced_array = array.copy()
    flat_array = balanced_array.flatten()
    total_elements = flat_array.size
    target_zeros = int(np.ceil(total_elements * 0.50))
    current_zeros = np.sum(flat_array == 0)
    diff = current_zeros - target_zeros

    if diff == 0:
        return balanced_array
    if diff < 0:
        num_to_zero = abs(diff)
        non_zero_indices = np.flatnonzero(flat_array)
        indices_to_zero = np.random.choice(non_zero_indices, size=num_to_zero, replace=False)
        flat_array[indices_to_zero] = 0
    else:
        num_to_fill = diff
        zero_indices = np.flatnonzero(flat_array == 0)
        indices_to_fill = np.random.choice(zero_indices, size=num_to_fill, replace=False)
        if fill_value == 'random':
            fill_values = np.random.randn(num_to_fill)
        else:
            fill_values = np.full((num_to_fill,), fill_value)
        if np.issubdtype(array.dtype, np.integer):
            fill_values = np.ones(num_to_fill, dtype=array.dtype)
        flat_array[indices_to_fill] = fill_values.astype(array.dtype)
    return flat_array.reshape(array.shape)


