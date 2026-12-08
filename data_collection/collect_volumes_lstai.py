#!/usr/bin/env python3
# coding: utf-8

"""
Collect the LST-AI lesion statistics (all lesions and per lesion location) of all sessions processed by
pipeline/run_nawm_database.py into one csv file (one row per session). Run it after the pipeline has finished.

Example:
    python3 data_collection/collect_volumes_lstai.py \\
        --derivatives_dir /data/my_BIDS_database/derivatives/NAWM_pipeline \\
        --output_dir /data/results
"""
import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

# make the processing package importable when this script is run directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from processing.utils import find_output_files, read_cohort, report_missing_sessions

# LST-AI lesion stats (with the sub-<label>_ses-<label>_ prefix added by run_nawm_database.py)
LESION_SUFFIX = 'lesion_stats.csv'
ANNOTATED_SUFFIX = 'annotated_lesion_stats.csv'


def collect_lesion_data(derivatives_dir, cohort=None):
    """
    This function collects the LST-AI lesion statistics of all sessions processed by run_nawm_database.py:
    the number of lesions, number of lesion voxels and lesion volume of all lesions (lesion_stats.csv) and per
    lesion location (annotated_lesion_stats.csv: Periventricular, Juxtacortical, Subcortical, Infratentorial).

    Parameters:
    -----------
    derivatives_dir : str
        Output folder of run_nawm_database.py (e.g. <bids_dir>/derivatives/NAWM_pipeline)
    cohort : list of tuple or None
        Only these sessions, as (subject ID, session ID) without 'sub-'/'ses-', or all sessions if None

    Returns:
    --------
    df : dataframe
        One row per session: sub-ID, ses-ID, the stats of all lesions (e.g. LST-AI_Lesion_Volume) and the stats per
        location (e.g. LST-AI_Periventricular_Lesion_Volume)
    """
    rows = []
    for sub_id, ses_id, path in find_output_files(derivatives_dir, LESION_SUFFIX, cohort):
        row = {'sub-ID': sub_id, 'ses-ID': ses_id}
        # all lesions (one row; to_dict keeps the integer columns as integers)
        row.update({f'LST-AI_{stat}': value for stat, value in pd.read_csv(path).to_dict('records')[0].items()})
        # one row per lesion location
        annotated_path = path.with_name(path.name[:-len(LESION_SUFFIX)] + ANNOTATED_SUFFIX)
        for region_stats in pd.read_csv(annotated_path).to_dict('records'):
            region = region_stats.pop('Region')
            row.update({f'LST-AI_{region}_{stat}': value for stat, value in region_stats.items()})
        rows.append(row)
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=['sub-ID', 'ses-ID'])


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Collect the LST-AI lesion statistics of all sessions processed by '
                                                 'run_nawm_database.py into one csv file.')
    parser.add_argument('--derivatives_dir',
                        help='Absolute path of the folder with the pipeline results (output folder of run_nawm_database.py, '
                             'e.g. <bids_dir>/derivatives/NAWM_pipeline).',
                        type=str,
                        required=True)
    parser.add_argument('--output_dir',
                        help='Absolute path of the folder in which the csv file (LST-AI_lesion_data.csv) is saved.',
                        type=str,
                        required=True)
    parser.add_argument('--cohort',
                        help='Absolute path of a csv file with the columns subID and sesID (IDs without "sub-"/"ses-") '
                             'of the sessions whose data should be collected (default: all processed sessions).',
                        type=str,
                        default='')

    # read the arguments
    args = parser.parse_args()
    cohort = read_cohort(args.cohort) if args.cohort else None
    csv_path = os.path.join(args.output_dir, 'LST-AI_lesion_data.csv')

    # collect the data and write the table
    df = collect_lesion_data(args.derivatives_dir, cohort)
    if cohort is not None:
        report_missing_sessions(df, cohort, 'LST-AI lesion statistics')
    if df.empty:
        sys.exit(f'No processed sessions found in {args.derivatives_dir}.')
    os.makedirs(args.output_dir, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f'{datetime.now()}: LST-AI lesion statistics of {len(df)} sessions written to {csv_path}')
