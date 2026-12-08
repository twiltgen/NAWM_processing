#!/usr/bin/env python3
# coding: utf-8

"""
Collect the NAWM intensity features of all sessions processed by pipeline/run_nawm_database.py into one csv file
(one row per session). Run it after the pipeline has finished.

Example:
    python3 data_collection/collect_intensity_data.py --bids_dir /data/my_BIDS_database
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

# intensity features of nawm.py (with the sub-<label>_ses-<label>_ prefix added by run_nawm_database.py)
INTENSITY_SUFFIX = 'desc-biascorr_label-NAWM_T1w_stats-intensity.csv'


def collect_intensity_data(output_dir):
    """
    This function collects the intensity features of the bias-corrected T1w image within the NAWM of all sessions
    processed by run_nawm_database.py.

    Parameters:
    -----------
    output_dir : str
        Output folder of run_nawm_database.py (e.g. <bids_dir>/derivatives/NAWM_pipeline)

    Returns:
    --------
    df : dataframe
        One row per session: sub-ID, ses-ID and the intensity features, named <ROI>_<feature> (e.g. NAWM_mean)
    """
    rows = []
    for sub_id, ses_id, path in find_output_files(output_dir, INTENSITY_SUFFIX):
        row = {'sub-ID': sub_id, 'ses-ID': ses_id}
        # one row per ROI (the pipeline writes one row, ROI = NAWM)
        for roi_stats in pd.read_csv(path).to_dict('records'):
            roi = roi_stats.pop('ROI')
            row.update({f'{roi}_{feature}': value for feature, value in roi_stats.items()})
        rows.append(row)
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=['sub-ID', 'ses-ID'])


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Collect the NAWM intensity features of all sessions processed by '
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
                        help='Path of the output csv file (default: <output_dir>/NAWM_intensity_data.csv).',
                        type=str,
                        default='')

    # read the arguments
    args = parser.parse_args()
    output_dir = args.output_dir or os.path.join(args.bids_dir, 'derivatives', 'NAWM_pipeline')
    csv_path = args.csv or os.path.join(output_dir, 'NAWM_intensity_data.csv')

    # collect the data and write the table
    df = collect_intensity_data(output_dir)
    if df.empty:
        sys.exit(f'No processed sessions found in {output_dir}.')
    df.to_csv(csv_path, index=False)
    print(f'{datetime.now()}: intensity features of {len(df)} sessions written to {csv_path}')
