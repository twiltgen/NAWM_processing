#!/usr/bin/env python3
# coding: utf-8

"""
NAWM pipeline for one T1w/FLAIR image pair.

REQUIRES (external tools, with the versions the pipeline was validated with)
> FreeSurfer 7.3.2 (SAMSEG)                                  --FS_path
> LST-AI v2.0.0, with HD-BET installed in the same environment --lst_path
> greedy (used by LST-AI and for the lesion mask registration) --greedy_path
> ANTs (N4BiasFieldCorrection)                               --ants_path
"""
import os
import sys
import tempfile
import shutil
import argparse
import numpy as np
from datetime import datetime
from pathlib import Path

# make the processing package importable when this script is run directly (e.g. python3 nawm.py)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from processing.N4_bias_correction import bias_correct
from processing.samseg import process_samseg
from processing.create_NAWM import create_NAWM_mask
from processing.extract_intensity_features import extract_intensity_features, save_masked_image
from processing.lst_ai import process_lst_ai
from processing.registration import apply_warp_label
from processing.utils import harmonize_affines, check_dependencies

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='NAWM pipeline for one T1w/FLAIR image pair: T1w bias field correction, '
                                                 'SAMSEG and LST-AI segmentation, eroded NAWM mask and NAWM intensity features.')

    # Input Images
    parser.add_argument('--t1',
                        dest='t1',
                        help='Path to T1 image',
                        type=str,
                        required=True)
    parser.add_argument('--flair',
                        dest='flair',
                        help='Path to FLAIR image',
                        type=str,
                        required=True)
    
    parser.add_argument('--samseg_seg',
                        dest='samseg_seg',
                        default='',
                        help='Path to SAMSEG segmentation nifti file.',
                        type=str)
    parser.add_argument('--lstai_seg',
                        dest='lstai_seg',
                        default='',
                        help='Path to LST-AI segmentation nifti file.',
                        type=str)
    
    # Output Images
    parser.add_argument('--output',
                        dest='output',
                        help='Path to directory to store output files.',
                        type=str,
                        required=True)

    # Temporary directory
    parser.add_argument('--temp',
                        dest='temp',
                        default='',
                        help='Path to temp directory.',
                        type=str)

    # Mode (full pipeline (default), or NAWM mask from existing segmentations)
    parser.add_argument('--masking_only',
                        action='store_true',
                        dest='masking_only',
                        help='Only create the NAWM from existing segmentations (does not run full SAMSEG and LST-AI).')

    # Model Settings
    parser.add_argument('--erosion_element',
                        dest='erosion_element',
                        help='Defines the dimensions of the structuring element used during NAWM mask erosion to avoid partial volume effects. (default: 3 3 3)',
                        nargs=3,
                        type=int,
                        default=[3, 3, 3])

    parser.add_argument('--WM_label',
                        dest='wm_label',
                        help='Should be set to the label(s) of WM in the provided SAMSEG segmentation. (default: 2 41)',
                        nargs='+',
                        type=int,
                        default=[2, 41])
    
    parser.add_argument('--intensity_map',
                        action='store_true',
                        dest='intensity_map',
                        help='Additionally store the NAWM-masked bias-corrected T1w image.',
                        default=False)

    # Computing Resources
    parser.add_argument('--FS_path',
                        dest='fs_path',
                        help='Path to the FreeSurfer installation (FREESURFER_HOME, validated with v7.3.2). Required unless --masking_only is set.',
                        type=str,
                        default='')

    parser.add_argument('--ants_path',
                        dest='ants_path',
                        help='Folder containing the ANTs binaries (default: N4BiasFieldCorrection on PATH).',
                        type=str,
                        default='')

    parser.add_argument('--lst_path',
                        dest='lst_path',
                        help='Path to the lst executable of the LST-AI environment (validated with LST-AI v2.0.0; default: lst on PATH).',
                        type=str,
                        default='lst')

    parser.add_argument('--greedy_path',
                        dest='greedy_path',
                        help='Folder containing the greedy executable, used by LST-AI and for the lesion mask registration (default: greedy on PATH).',
                        type=str,
                        default='')

    parser.add_argument('--device',
                        dest='device',
                        help='Either int for GPU ID or "cpu" for CPU (default: 0)',
                        type=str,
                        default='0')

    parser.add_argument('--threads',
                        dest='threads',
                        help='Number of threads to be used for processing (default: 1)',
                        type=int,
                        default=1)

    args = parser.parse_args()

    # Sanity Checks
    assert os.path.exists(args.t1), 'NAWM aborted. T1w Image Path does not exist.'
    assert os.path.exists(args.flair), 'NAWM aborted. Flair Image Path does not exist.'
    assert str(args.t1).endswith(".nii.gz"), 'Please provide T1w as a zipped nifti.'
    assert str(args.flair).endswith(".nii.gz"), 'Please provide FLAIR as a zipped nifti.'
    if args.masking_only:
        assert os.path.exists(args.samseg_seg), 'NAWM aborted. Please provide SAMSEG segmentation as a zipped nifti.'
        assert os.path.exists(args.lstai_seg), 'NAWM aborted. Please provide LST-AI segmentation as a zipped nifti.'
    assert not os.path.isfile(args.output), 'Please provide an output directory path, not a filename.'
    assert args.masking_only or os.path.exists(args.fs_path), 'Please provide a valid path to the FreeSurfer installation via --FS_path.'

    # check that all external tools can be found before starting the (long) processing
    try:
        check_dependencies(ants_path=args.ants_path,
                           fs_path=args.fs_path,
                           lst_path=args.lst_path,
                           greedy_path=args.greedy_path,
                           full_mode=not args.masking_only)
    except RuntimeError as error:
        print(f'NAWM aborted. {error}')
        sys.exit(1)

    if os.path.isfile(args.samseg_seg) and not args.masking_only:
        print("Existing SAMSEG segmentation may only be used with --masking_only flag.")
        print("Aborted.")
        sys.exit(1)
    if os.path.isfile(args.lstai_seg) and not args.masking_only:
        print("Existing LST-AI segmentation may only be used with --masking_only flag.")
        print("Aborted.")
        sys.exit(1)

    # convert input
    str_element = np.ones(tuple(args.erosion_element))
    wm_label = args.wm_label

    ## make output path (in case it does not exist), before the temporary directory is created inside it
    if not os.path.exists(args.output):
        os.makedirs(args.output)

    if not args.temp:
        work_dir = tempfile.mkdtemp(prefix='nawm_', dir=args.output)
    else:
        work_dir = os.path.abspath(args.temp)
        # make temp directory in case it does not exist
        if not os.path.exists(work_dir):
            os.makedirs(work_dir)

    ## harmonize sform and qform of input files
    # Harmonize the qform and sform of the inputs before anything reads them.
    # nibabel (create_NAWM, extract_intensity_features) prefers the sform, while greedy
    # (registration in LST-AI and in this pipeline) reads the qform; if a prior co-registration
    # updated only the sform, the two disagree and the segmentation is mislocated.
    # See CompImg/LST-AI#44 (LST-AI v1.1.0 does not do this itself; we harmonize here, so the
    # pipeline does not depend on the LST-AI version doing it). The originals are
    # left untouched; the pipeline continues on work-dir copies.
    harmonized_t1 = os.path.join(work_dir, 'input_T1w.nii.gz')
    harmonized_flair = os.path.join(work_dir, 'input_FLAIR.nii.gz')
    harmonize_affines(args.t1, harmonized_t1)
    harmonize_affines(args.flair, harmonized_flair)
    args.t1 = harmonized_t1
    args.flair = harmonized_flair
    # Existing segmentations (--masking_only) are combined voxel-wise with the T1w image, and the
    # header of the SAMSEG segmentation is used for the NAWM mask, so they have to be harmonized
    # the same way or they would disagree with the harmonized T1w image.
    if args.masking_only:
        harmonized_samseg_seg = os.path.join(work_dir, 'input_samseg_seg.nii.gz')
        harmonized_lstai_seg = os.path.join(work_dir, 'input_lstai_seg.nii.gz')
        harmonize_affines(args.samseg_seg, harmonized_samseg_seg)
        harmonize_affines(args.lstai_seg, harmonized_lstai_seg)
        args.samseg_seg = harmonized_samseg_seg
        args.lstai_seg = harmonized_lstai_seg


    ##  Define Image Paths 
    #  raw
    path_orig_t1w               = os.path.join(work_dir, 'sub-X_ses-Y_T1w.nii.gz')
    path_orig_flair             = os.path.join(work_dir, 'sub-X_ses-Y_FLAIR.nii.gz')
    
    #  bias-corrected
    path_bias_t1w               = os.path.join(work_dir, 'ANTs', 'sub-X_ses-Y_desc-biascorr_T1w.nii.gz')

    #  SAMSEG
    path_samseg_flair           = os.path.join(work_dir, 'SAMSEG', 'sub-X_ses-Y_space-T1w_FLAIR.nii.gz')
    path_samseg_seg             = os.path.join(work_dir, 'SAMSEG', 'sub-X_ses-Y_space-T1w_seg.nii.gz')
    path_samseg_stats           = os.path.join(work_dir, 'SAMSEG', 'samseg.stats')
    path_samseg_stast_tiv       = os.path.join(work_dir, 'SAMSEG', 'sbtiv.stats')

    #  LST-AI
    path_lstai_les_mask_mni     = os.path.join(work_dir, 'LST-AI', 'sub-X_ses-Y_space-mni_label-lesion_mask.nii.gz')
    path_lstai_t1w_affine       = os.path.join(work_dir, 'LST-AI', 'sub-X_ses-Y_space-mni_T1w.mat')
    path_lstai_stats            = os.path.join(work_dir, 'LST-AI', 'lesion_stats.csv')
    path_lstai_stats_annotated  = os.path.join(work_dir, 'LST-AI', 'annotated_lesion_stats.csv')

    #  registered files
    path_lstai_les_mask_t1w     = os.path.join(work_dir, 'LST-AI', 'sub-X_ses-Y_space-T1w_label-lesion_mask.nii.gz')

    # NAWM
    path_nawm                   = os.path.join(work_dir, 'sub-X_ses-Y_space-T1w_desc-eroded_label-NAWM_mask.nii.gz')
    path_t1w_nawm_hist          = os.path.join(work_dir, 'sub-X_ses-Y_desc-biascorr_label-NAWM_T1w_hist.png')
    path_t1w_nawm_stats         = os.path.join(work_dir, 'sub-X_ses-Y_desc-biascorr_label-NAWM_T1w_stats-intensity.csv')
    path_t1w_nawm_masked        = os.path.join(work_dir, 'sub-X_ses-Y_desc-biascorr_label-NAWM_T1w.nii.gz')

    # filenames
    filename_nawm_seg               = "space-T1w_desc-eroded_label-NAWM_mask.nii.gz"
    filename_nawm_hist              = "desc-biascorr_label-NAWM_T1w_hist.png"
    filename_nawm_stats             = "desc-biascorr_label-NAWM_T1w_stats-intensity.csv"
    filename_bias_t1w               = "desc-biascorr_T1w.nii.gz"

    filename_samseg_seg             = "space-T1w_seg.nii.gz"
    filename_lstai_les_mask         = "space-T1w_label-lesion_mask.nii.gz"

    filename_samseg_stats           = "samseg.stats"
    filename_samseg_stats_tiv       = "sbtiv.stats"
    filename_lstai_stats            = "lesion_stats.csv"
    filename_lstai_stats_annotated  = "annotated_lesion_stats.csv"


    ## processing
    # copy T1w image to work directory
    shutil.copy(args.t1, path_orig_t1w)


    # run bias correction on T1w image
    print(f'{datetime.now()} Running bias-field correction on T1w image...')
    bias_correct(input_im       = path_orig_t1w,
                 corrected_im   = path_bias_t1w,
                 ants_path      = args.ants_path)


    # run full processing pipeline if masking_only flag is not set
    if not args.masking_only:

        # copy FLAIR image to work directory (only needed if SAMSEG and LST-AI are run)
        shutil.copy(args.flair, path_orig_flair)
        
        # run SAMSEG segmentation
        print(f'{datetime.now()} Running SAMSEG segmentation, this may take a while...')
        process_samseg(t1w              = path_orig_t1w,
                       flair            = path_orig_flair,
                       seg_out          = path_samseg_seg,
                       flair_reg_out    = path_samseg_flair,
                       freesurfer_path  = args.fs_path,
                       threads          = args.threads)
        
        # run LST-AI
        print(f'{datetime.now()} Running LST-AI lesion segmentation...')
        process_lst_ai(t1w              = path_orig_t1w,
                       flair            = path_orig_flair,
                       seg_out          = path_lstai_les_mask_mni,
                       affine_out       = path_lstai_t1w_affine,
                       lst_path         = args.lst_path,
                       lesion_threshold = 15,
                       threads          = args.threads,
                       device           = args.device,
                       greedy_path      = args.greedy_path)

        # register LST-AI lesion mask to T1w space
        print(f'{datetime.now()} Registering LST-AI lesion mask to T1w space...')
        apply_warp_label(input_im       = path_lstai_les_mask_mni,
                         reference_im   = path_bias_t1w,
                         affine         = path_lstai_t1w_affine,
                         registered_im  = path_lstai_les_mask_t1w,
                         reverse        = True,
                         threads        = args.threads,
                         greedy_path    = args.greedy_path)
        
        # store relevant SAMSEG and LST-AI files in output directory
        print(f'{datetime.now()} Storing SAMSEG and LST-AI results in output directory...')
        shutil.copy(path_samseg_seg, os.path.join(args.output, filename_samseg_seg))
        shutil.copy(path_lstai_les_mask_t1w, os.path.join(args.output, filename_lstai_les_mask))

        shutil.copy(path_samseg_stats, os.path.join(args.output, filename_samseg_stats))
        shutil.copy(path_samseg_stast_tiv, os.path.join(args.output, filename_samseg_stats_tiv))
        shutil.copy(path_lstai_stats, os.path.join(args.output, filename_lstai_stats))
        shutil.copy(path_lstai_stats_annotated, os.path.join(args.output, filename_lstai_stats_annotated))


    # if masking_only flag is set, use the existing SAMSEG and LST-AI segmentations (assumed to be in T1w space)
    else:
        print(f'{datetime.now()} NAWM processing assumes existing SAMSEG and LST-AI segmentations to be in T1w space.')

        # check availability of required segmentations
        if os.path.isfile(args.samseg_seg):
            os.makedirs(os.path.dirname(path_samseg_seg), exist_ok=True)
            shutil.copy(args.samseg_seg, path_samseg_seg)
        else:
            print(f'{datetime.now()} Existing SAMSEG segmentation does not exist.')
            print(f'{datetime.now()} Please provide a valid path via --samseg_seg.')
            sys.exit(1)

        if os.path.isfile(args.lstai_seg):
            os.makedirs(os.path.dirname(path_lstai_les_mask_t1w), exist_ok=True)
            shutil.copy(args.lstai_seg, path_lstai_les_mask_t1w)
        else:
            print(f'{datetime.now()} Existing LST-AI segmentation does not exist.')
            print(f'{datetime.now()} Please provide a valid path via --lstai_seg.')
            sys.exit(1)


    # create NAWM mask
    print(f'{datetime.now()} Creating NAWM mask from SAMSEG and LST-AI segmentations...')
    create_NAWM_mask(segmentation        = path_samseg_seg,
                        lesion_seg          = path_lstai_les_mask_t1w,
                        output_NAWM         = path_nawm,
                        WM_label            = wm_label,
                        structuring_element = str_element)

    # extract NAWM intensity characteristics from bias-corrected T1w image
    print(f'{datetime.now()} Extracting NAWM intensity features from bias-corrected T1w image...')
    extract_intensity_features(image_path   = path_bias_t1w,
                                mask_path    = path_nawm,
                                mask_region  = "NAWM",
                                hist_out     = path_t1w_nawm_hist,
                                stats_out    = path_t1w_nawm_stats)

    # store the NAWM-masked bias-corrected T1w image if flag is set
    if args.intensity_map:
        print(f'{datetime.now()} Creating NAWM-masked bias-corrected T1w image...')
        save_masked_image(image_path    = path_bias_t1w,
                            mask_path     = path_nawm,
                            mask_region   = "NAWM",
                            masked_out    = path_t1w_nawm_masked)
        # store file in output directory
        shutil.copy(path_t1w_nawm_masked, os.path.join(args.output, "desc-biascorr_label-NAWM_T1w.nii.gz"))
    

    # store files in output directory
    print(f'{datetime.now()} Storing results in output directory...')
    shutil.copy(path_bias_t1w, os.path.join(args.output, filename_bias_t1w))
    shutil.copy(path_nawm, os.path.join(args.output, filename_nawm_seg))
    shutil.copy(path_t1w_nawm_hist, os.path.join(args.output, filename_nawm_hist))
    shutil.copy(path_t1w_nawm_stats, os.path.join(args.output, filename_nawm_stats))


    print(f'All output files are stored in the temporary directory: {work_dir}')
    print(f'NAWM-relevant files are copied to: {args.output}')
    if not args.temp:
        print(f"Delete temporary directory: {work_dir}")
        shutil.rmtree(work_dir)
    print("Done.")
