#!/usr/bin/env python3
# coding: utf-8

"""
Collect the results of all sessions processed by pipeline/run_nawm_database.py into one csv file (one row per session):
the NAWM intensity features, the LST-AI lesion statistics and the SAMSEG volumes.
Run it after the pipeline has finished.

Example:
    python3 pipeline/collect_nawm_data.py \\
        --derivatives_dir /data/my_BIDS_database/derivatives/NAWM_pipeline \\
        --output_dir /data/results \\
        --cohort /data/cohort.csv

The data of each tool can also be collected separately with the scripts in data_collection/.
"""
import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

# make the processing and data_collection packages importable when this script is run directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_collection.collect_intensity_data import collect_intensity_data
from data_collection.collect_volumes_lstai import collect_lesion_data
from data_collection.collect_volumes_samseg import collect_samseg_data
from processing.utils import read_cohort, report_missing_sessions


def collect_nawm_data(derivatives_dir, cohort=None):
    """
    This function collects the NAWM intensity features, the LST-AI lesion statistics and the SAMSEG volumes of all
    sessions processed by run_nawm_database.py and merges them into one table.

    Parameters:
    -----------
    derivatives_dir : str
        Output folder of run_nawm_database.py (e.g. <bids_dir>/derivatives/NAWM_pipeline)
    cohort : list of tuple or None
        Only these sessions, as (subject ID, session ID) without 'sub-'/'ses-', or all sessions if None

    Returns:
    --------
    df : dataframe
        One row per session: sub-ID, ses-ID, the intensity features (NAWM_...), the lesion statistics (LST-AI_...)
        and the volumes (SAMSEG_...)
    """
    tables = {'intensity features': collect_intensity_data(derivatives_dir, cohort),
              'LST-AI lesion statistics': collect_lesion_data(derivatives_dir, cohort),
              'SAMSEG volumes': collect_samseg_data(derivatives_dir, cohort)}

    # merge the tables (one row per session)
    df = None
    for table in tables.values():
        df = table if df is None else df.merge(table, on=['sub-ID', 'ses-ID'], how='outer')

    # report sessions of the cohort without any results, and sessions that are missing in one of the tables
    # (their values are left empty)
    if cohort is not None:
        report_missing_sessions(df, cohort, 'results')
    for name, table in tables.items():
        report_missing_sessions(table, list(zip(df['sub-ID'], df['ses-ID'])), name)

    return df.sort_values(['sub-ID', 'ses-ID']).reset_index(drop=True)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Collect the NAWM intensity features, LST-AI lesion statistics and SAMSEG '
                                                 'volumes of all sessions processed by run_nawm_database.py into one csv file.')
    parser.add_argument('--derivatives_dir',
                        help='Absolute path of the folder with the pipeline results (output folder of run_nawm_database.py, '
                             'e.g. <bids_dir>/derivatives/NAWM_pipeline).',
                        type=str,
                        required=True)
    parser.add_argument('--output_dir',
                        help='Absolute path of the folder in which the csv file (NAWM_data.csv) is saved.',
                        type=str,
                        required=True)
    parser.add_argument('--cohort',
                        help='Absolute path of a csv file with the columns subID and sesID '
                             'of the sessions whose data should be collected (default: all processed sessions).',
                        type=str,
                        default='')

    # read the arguments
    args = parser.parse_args()
    cohort = read_cohort(args.cohort) if args.cohort else None
    csv_path = os.path.join(args.output_dir, 'NAWM_data.csv')

    # collect the data and write the table
    df = collect_nawm_data(args.derivatives_dir, cohort)
    if df.empty:
        sys.exit(f'No processed sessions found in {args.derivatives_dir}.')
    os.makedirs(args.output_dir, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f'{datetime.now()}: data of {len(df)} sessions ({len(df.columns) - 2} values each) written to {csv_path}')
