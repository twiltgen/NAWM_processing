#!/usr/bin/env python3
# coding: utf-8

"""
Collect the SAMSEG volumes (all structures, intracranial volume and brain parenchyma volume) of all sessions
processed by pipeline/run_nawm_database.py into one csv file (one row per session). Run it after the pipeline has finished.

Example:
    python3 data_collection/collect_volumes_samseg.py --bids_dir /data/my_BIDS_database
"""
import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

# make the processing package importable when this script is run directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from processing.utils import find_output_files

# SAMSEG stats (with the sub-<label>_ses-<label>_ prefix added by run_nawm_database.py)
SAMSEG_SUFFIX = 'samseg.stats'
TIV_SUFFIX = 'sbtiv.stats'

# SAMSEG structures that are summed up to the brain parenchyma volume
PARENCHYMA_LIST = str(Path(__file__).resolve().parents[1] / 'docs' / 'SAMSEG_brain_parenchyma_volumes.csv')


def read_samseg_stats(path):
    """
    This function reads a SAMSEG stats file (lines '# Measure <structure>, <volume>, mm^3').

    Parameters:
    -----------
    path : str
        Path of the samseg.stats or sbtiv.stats file

    Returns:
    --------
    volumes : series
        Volumes in mm^3, indexed by the structure names (without '# Measure ')
    """
    stats = pd.read_csv(path, header=None, names=['ROI', 'volume', 'unit'], skipinitialspace=True)
    return pd.Series(stats['volume'].values, index=stats['ROI'].str.replace('# Measure ', ''))


def collect_samseg_data(output_dir, parenchyma_list=PARENCHYMA_LIST):
    """
    This function collects the SAMSEG volumes of all sessions processed by run_nawm_database.py: the volumes of all
    structures (samseg.stats), the intracranial volume (sbtiv.stats) and the brain parenchyma volume, i.e. the sum of
    the structures listed in parenchyma_list.

    Parameters:
    -----------
    output_dir : str
        Output folder of run_nawm_database.py (e.g. <bids_dir>/derivatives/NAWM_pipeline)
    parenchyma_list : str
        Path of the csv file with the structures of the brain parenchyma (same format as samseg.stats, without volumes)

    Returns:
    --------
    df : dataframe
        One row per session: sub-ID, ses-ID and the volumes in mm^3, named SAMSEG_<structure>
        (e.g. SAMSEG_Left-Cerebral-White-Matter, SAMSEG_Intra-Cranial, SAMSEG_Brain-Parenchyma)
    """
    parenchyma = pd.read_csv(parenchyma_list, header=None, names=['ROI', 'unit'])['ROI'].str.replace('# Measure ', '').tolist()

    rows = []
    for sub_id, ses_id, path in find_output_files(output_dir, SAMSEG_SUFFIX):
        tiv_path = path.with_name(path.name[:-len(SAMSEG_SUFFIX)] + TIV_SUFFIX)
        volumes = pd.concat([read_samseg_stats(path), read_samseg_stats(tiv_path)])
        missing = [roi for roi in parenchyma if roi not in volumes.index]
        if missing:
            raise ValueError(f'{path} does not contain the brain parenchyma structures {missing}.')
        volumes['Brain-Parenchyma'] = volumes[parenchyma].sum()
        row = {'sub-ID': sub_id, 'ses-ID': ses_id}
        row.update({f'SAMSEG_{roi}': volume for roi, volume in volumes.items()})
        rows.append(row)
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=['sub-ID', 'ses-ID'])


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Collect the SAMSEG volumes of all sessions processed by '
                                                 'run_nawm_database.py into one csv file.')
    parser.add_argument('--bids_dir',
                        help='Path of the BIDS database.',
                        type=str,
                        required=True)
    parser.add_argument('--output_dir',
                        help='Output folder of run_nawm_database.py (default: <bids_dir>/derivatives/NAWM_pipeline).',
                        type=str,
                        default='')
    parser.add_argument('--csv',
                        help='Path of the output csv file (default: <output_dir>/SAMSEG_volume_data.csv).',
                        type=str,
                        default='')

    # read the arguments
    args = parser.parse_args()
    output_dir = args.output_dir or os.path.join(args.bids_dir, 'derivatives', 'NAWM_pipeline')
    csv_path = args.csv or os.path.join(output_dir, 'SAMSEG_volume_data.csv')

    # collect the data and write the table
    df = collect_samseg_data(output_dir)
    if df.empty:
        sys.exit(f'No processed sessions found in {output_dir}.')
    df.to_csv(csv_path, index=False)
    print(f'{datetime.now()}: SAMSEG volumes of {len(df)} sessions written to {csv_path}')
