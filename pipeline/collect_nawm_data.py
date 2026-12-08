#!/usr/bin/env python3
# coding: utf-8

"""
Collect the results of all sessions processed by pipeline/run_nawm_database.py into one csv file (one row per session):
the NAWM intensity features, the LST-AI lesion statistics and the SAMSEG volumes.
Run it after the pipeline has finished, with the same --bids_dir (and --output_dir, if used) as run_nawm_database.py.

Example:
    python3 pipeline/collect_nawm_data.py --bids_dir /data/my_BIDS_database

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


def collect_nawm_data(output_dir):
    """
    This function collects the NAWM intensity features, the LST-AI lesion statistics and the SAMSEG volumes of all
    sessions processed by run_nawm_database.py and merges them into one table.

    Parameters:
    -----------
    output_dir : str
        Output folder of run_nawm_database.py (e.g. <bids_dir>/derivatives/NAWM_pipeline)

    Returns:
    --------
    df : dataframe
        One row per session: sub-ID, ses-ID, the intensity features (NAWM_...), the lesion statistics (LST-AI_...)
        and the volumes (SAMSEG_...)
    """
    tables = {'intensity features': collect_intensity_data(output_dir),
              'LST-AI lesion statistics': collect_lesion_data(output_dir),
              'SAMSEG volumes': collect_samseg_data(output_dir)}

    # report sessions that are missing in one of the tables (their values are left empty)
    sessions = {name: set(zip(table['sub-ID'], table['ses-ID'])) for name, table in tables.items()}
    all_sessions = set.union(*sessions.values())
    for name, found in sessions.items():
        missing = sorted(all_sessions - found)
        if missing:
            print(f'WARNING: no {name} for {len(missing)} session(s): '
                  + ', '.join(f'sub-{sub}' + (f'_ses-{ses}' if ses else '') for sub, ses in missing))

    # merge the tables (one row per session)
    df = None
    for table in tables.values():
        df = table if df is None else df.merge(table, on=['sub-ID', 'ses-ID'], how='outer')
    return df.sort_values(['sub-ID', 'ses-ID']).reset_index(drop=True)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Collect the NAWM intensity features, LST-AI lesion statistics and SAMSEG '
                                                 'volumes of all sessions processed by run_nawm_database.py into one csv file.')
    parser.add_argument('--bids_dir',
                        help='Path of the BIDS database.',
                        type=str,
                        required=True)
    parser.add_argument('--output_dir',
                        help='Output folder of run_nawm_database.py (default: <bids_dir>/derivatives/NAWM_pipeline).',
                        type=str,
                        default='')
    parser.add_argument('--csv',
                        help='Path of the output csv file (default: <output_dir>/NAWM_data.csv).',
                        type=str,
                        default='')

    # read the arguments
    args = parser.parse_args()
    output_dir = args.output_dir or os.path.join(args.bids_dir, 'derivatives', 'NAWM_pipeline')
    csv_path = args.csv or os.path.join(output_dir, 'NAWM_data.csv')

    # collect the data and write the table
    df = collect_nawm_data(output_dir)
    if df.empty:
        sys.exit(f'No processed sessions found in {output_dir}.')
    df.to_csv(csv_path, index=False)
    print(f'{datetime.now()}: data of {len(df)} sessions ({len(df.columns) - 2} values each) written to {csv_path}')
