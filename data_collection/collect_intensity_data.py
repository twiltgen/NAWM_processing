import argparse
import os
from datetime import datetime
import pandas as pd
from pathlib import Path
from utils import getSubjectID, getSessionID

        
################################
# main            
if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Collect histogram data of image intensities within a specific region of interest (ROI).')
    parser.add_argument('-i', '--input_directory', 
                        help='Path of BIDS database.', 
                        type=str,
                        required=True)
    
    parser.add_argument('-s', '--stats_suffix', 
                        help="Suffix of the stats files that should be collected." 
                        "Example: 'space-T1w_desc-eroded_label-NAWM_intensity_features.csv'.", 
                        type=str,
                        required=True)
    
    parser.add_argument('--roi_name',
                        help='Name of the region of interest (ROI) for which the stats were calculated. Example: "NAWM_patchD4_h0.02".',
                        type=str,
                        required=True)
    
    parser.add_argument('--derivatives',
                        help='Name of the derivatives folder in the BIDS database. Example: "ANTs-v2.4.3".',
                        type=str,
                        required=True)
    
    parser.add_argument('-o', '--output_directory', 
                        help='Destination folder for the output table with volume stats.', 
                        type=str,
                        required=True)

    # read the arguments
    args = parser.parse_args()

    bids_path = args.input_directory
    stats_suff = args.stats_suffix
    roi_name = args.roi_name
    output_path = args.output_directory

    # define suffixes and derivatives
    stats_derivatives = args.derivatives
    stats_deriv_path = os.path.join(bids_path, 'derivatives', stats_derivatives)
    
    # generate list with available statistics files
    stats_list = sorted(list(Path(stats_deriv_path).rglob(f'*{stats_suff}')))
    print(f'Number of csv files: {len(stats_list)}')
    
    # initialize empty dataframe into which we will write the stats data of all cases
    df_stat = pd.DataFrame()
    for i in range(len(stats_list)):

        # get subject and session ID
        subID = getSubjectID(stats_list[i])
        sesID = getSessionID(stats_list[i])

        # get stats of current session
        loop_stat = pd.read_csv(stats_list[i])
        loop_stat.insert(0, "ses-ID", sesID)
        loop_stat.insert(0, "sub-ID", subID)

        # select only the row of the current ROI
        loop_stat = loop_stat[loop_stat['ROI'] == roi_name]

        # write stats in the final dataframe
        df_stat = pd.concat([df_stat, loop_stat])
        print(f'sub-{subID}_ses-{sesID}: stats added.')

    # write stats table to .csv file in chosen output directory
    df_stat.to_csv(os.path.join(output_path, f'{roi_name}_{stats_suff}'), index=False)

    print(f'{datetime.now()}: DONE!')