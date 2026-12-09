import csv
import os
import shutil
import re
from pathlib import Path
import nibabel as nib
import numpy as np

# FreeSurfer version the pipeline was validated with (SAMSEG results differ between versions)
REQUIRED_FS_VERSION = '7.3.2'

# stats files of a SAMSEG segmentation and of an LST-AI lesion mask. When existing segmentations are used, these files
# are searched in the folder of the segmentation (file names ending with these names, see find_stats_files).
SAMSEG_STATS = ('samseg.stats', 'sbtiv.stats')
LSTAI_STATS = ('lesion_stats.csv', 'annotated_lesion_stats.csv')

# bids helpers
def getSubjectID(path):
    """
    This function extracts the subject ID from the file path (BIDS format)

    Parameters:
    -----------
    path : str
        Path to data file
    
    Returns:
    --------
    found : str 
        BIDS-compliant subject ID
    """
    stringList = str(path).split("/")
    indices = [i for i, s in enumerate(stringList) if 'sub-' in s]
    try:
        text = stringList[indices[0]]
        found = re.search(r'sub-([a-zA-Z0-9]+)', text).group(1)
    except (IndexError, AttributeError):
        # no subject ID in the path
        found = ''
    return found

def getSessionID(path):
    """
    This function extracts the session ID from the file path (BIDS format)

    Parameters:
    -----------
    path : str
        Path to data file

    Returns:
    --------
    found : str
        BIDS-compliant session ID ('' if the path contains no session, e.g. in databases without sessions)
    """
    stringList = str(path).split("/")
    indices = [i for i, s in enumerate(stringList) if 'ses-' in s]
    try:
        text = stringList[indices[0]]
        found = re.search(r'ses-([a-zA-Z0-9]+)', text).group(1)
    except (IndexError, AttributeError):
        # no session ID in the path
        found = ''
    return found

def get_bids_prefix(path):
    """
    This function returns the BIDS prefix for the output file names of a session, built from the subject and
    session ID in the file name of one of its images (e.g. the T1w image):
    'sub-01_ses-01_' for sub-01_ses-01_T1w.nii.gz, or 'sub-01_' for sub-01_T1w.nii.gz (database without sessions).
    Only the file name is used, so that folders above the BIDS database cannot be mistaken for the subject.

    Parameters:
    -----------
    path : str
        Path to data file (BIDS file name, starting with sub-<label>)

    Returns:
    --------
    prefix : str
        BIDS prefix of the output file names ('' if the file name contains no subject ID)
    """
    name = os.path.basename(path)
    sub_id = getSubjectID(name)
    ses_id = getSessionID(name)
    if not sub_id:
        return ''
    return f'sub-{sub_id}_ses-{ses_id}_' if ses_id else f'sub-{sub_id}_'

def find_output_files(derivatives_dir, suffix, cohort=None):
    """
    This function finds an output file of all sessions processed by run_nawm_database.py, i.e. the files
    <derivatives_dir>/sub-<label>/ses-<label>/anat/sub-<label>_ses-<label>_<suffix>
    (or <derivatives_dir>/sub-<label>/anat/sub-<label>_<suffix> in databases without sessions).
    Files without this prefix (e.g. of sessions that failed) are not returned.

    Parameters:
    -----------
    derivatives_dir : str
        Output folder of run_nawm_database.py (e.g. <bids_dir>/derivatives/NAWM_pipeline)
    suffix : str
        File name without the sub-<label>_ses-<label>_ prefix (e.g. 'samseg.stats')
    cohort : list of tuple or None
        Only these sessions, as (subject ID, session ID) without 'sub-'/'ses-' (see read_cohort),
        or all sessions if None

    Returns:
    --------
    files : list of tuple
        (subject ID, session ID, path) of each file, sorted by path; the session ID is '' without sessions
    """
    paths = sorted(list(Path(derivatives_dir).glob(f'sub-*/ses-*/anat/sub-*{suffix}')) +
                   list(Path(derivatives_dir).glob(f'sub-*/anat/sub-*{suffix}')))
    # keep only <prefix><suffix> (e.g. not sub-01_ses-01_annotated_lesion_stats.csv for the suffix lesion_stats.csv)
    files = [(getSubjectID(path.name), getSessionID(path.name), path) for path in paths
             if path.name == get_bids_prefix(path.name) + suffix]
    if cohort is not None:
        cohort = set(cohort)
        files = [(sub_id, ses_id, path) for sub_id, ses_id, path in files if (sub_id, ses_id) in cohort]
    return files

def read_cohort(path):
    """
    This function reads a cohort file: a csv file with the columns subID and sesID, one row per session,
    with the IDs without 'sub-'/'ses-' (the same format as the --cohort file of run_nawm_database.py).

    Parameters:
    -----------
    path : str
        Path of the cohort csv file

    Returns:
    --------
    cohort : list of tuple
        (subject ID, session ID) of each session
    """
    with open(path, newline='') as f:
        return [(row['subID'], row['sesID']) for row in csv.DictReader(f)]

def report_missing_sessions(df, sessions, what):
    """
    This function prints a warning listing the sessions that have no row in a collected data table.

    Parameters:
    -----------
    df : dataframe
        Collected data, with the columns sub-ID and ses-ID
    sessions : list of tuple
        Expected sessions, as (subject ID, session ID)
    what : str
        Name of the data for the warning (e.g. 'SAMSEG volumes')

    Returns:
    --------
    None
    """
    missing = sorted(set(sessions) - set(zip(df['sub-ID'], df['ses-ID'])))
    if missing:
        print(f'WARNING: no {what} for {len(missing)} session(s): '
              + ', '.join(f'sub-{sub}' + (f'_ses-{ses}' if ses else '') for sub, ses in missing))

def find_stats_files(seg_path, stats_names):
    """
    This function finds the stats files of an existing segmentation: for each name in stats_names, the one file in
    the folder of the segmentation whose name ends with this name (e.g. sub-01_ses-01_space-T1w_samseg.stats for
    samseg.stats). For lesion_stats.csv, the file ending with annotated_lesion_stats.csv is not counted.

    Parameters:
    -----------
    seg_path : str
        Path of the existing segmentation (SAMSEG segmentation or LST-AI lesion mask)
    stats_names : tuple of str
        Names of the stats files (SAMSEG_STATS or LSTAI_STATS)

    Returns:
    --------
    stats : dict
        Path of each stats file, by name (e.g. stats['samseg.stats'])
    """
    folder = Path(seg_path).parent
    stats, problems = {}, []
    for name in stats_names:
        files = sorted(f.name for f in folder.iterdir()
                       if f.is_file() and f.name.endswith(name) and not f.name.endswith(f'annotated_{name}'))
        if len(files) == 1:
            stats[name] = str(folder / files[0])
        else:
            problems.append(f'{len(files)} files ending with {name}' + (f' ({", ".join(files)})' if files else ''))
    if problems:
        raise FileNotFoundError(f'The folder of {seg_path} has to contain exactly one file ending with each of '
                                f'{", ".join(stats_names)}, but it contains {"; ".join(problems)}.')
    return stats

# dependency helpers
def check_dependencies(ants_path='', fs_path='', lst_path='lst', greedy_path='', run_samseg=True, run_lstai=True):
    """
    This function checks that all external tools required by the NAWM pipeline can be found, so that the
    pipeline fails right away with a clear message instead of after hours of processing.
    It raises a RuntimeError listing all missing tools and prints a warning if the FreeSurfer version
    differs from the validated version (REQUIRED_FS_VERSION).

    Parameters:
    -----------
    ants_path : str
        Folder containing the ANTs binaries (N4BiasFieldCorrection), or '' to search the PATH
    fs_path : str
        Path to the FreeSurfer installation (FREESURFER_HOME), only checked if run_samseg is True
    lst_path : str
        Path to the lst executable of the LST-AI environment (or 'lst' if it is on PATH), only checked if run_lstai is True
    greedy_path : str
        Folder containing the greedy executable (or the path of the executable itself), or '' to search the PATH,
        only checked if run_lstai is True
    run_samseg : bool
        True if SAMSEG is run (i.e. no existing SAMSEG segmentation is used)
    run_lstai : bool
        True if LST-AI is run (i.e. not --masking_only)

    Returns:
    --------
    None
    """
    problems = []

    # ANTs (bias field correction), needed in all modes
    if shutil.which('N4BiasFieldCorrection', path=ants_path or None) is None:
        where = f'in {ants_path}' if ants_path else 'on PATH (or set --ants_path)'
        problems.append(f'ANTs N4BiasFieldCorrection not found {where}.')

    if run_samseg:
        # FreeSurfer (SAMSEG)
        if not fs_path or not os.path.isfile(os.path.join(fs_path, 'SetUpFreeSurfer.sh')):
            problems.append(f'FreeSurfer not found: {fs_path or "(empty)"} does not contain SetUpFreeSurfer.sh (set --FS_path).')
        elif not os.path.isfile(os.path.join(fs_path, 'bin', 'run_samseg')):
            problems.append(f'SAMSEG not found: {os.path.join(fs_path, "bin", "run_samseg")} does not exist.')
        else:
            stamp_file = os.path.join(fs_path, 'build-stamp.txt')
            stamp = open(stamp_file).read().strip() if os.path.isfile(stamp_file) else 'unknown'
            if f'-{REQUIRED_FS_VERSION}-' not in stamp:
                print(f'WARNING: the pipeline was validated with FreeSurfer {REQUIRED_FS_VERSION}, '
                      f'but {fs_path} is version "{stamp}". SAMSEG results may differ.')

    if run_lstai:
        # LST-AI (v2.0.0 installs HD-BET and greedy as Python packages in its own environment)
        if shutil.which(lst_path) is None:
            problems.append(f'LST-AI executable not found: {lst_path} (set --lst_path).')

        # greedy executable for the registration of the lesion mask to T1w space (searched by name)
        greedy_dir = os.path.dirname(greedy_path) if os.path.isfile(greedy_path) else greedy_path
        if shutil.which('greedy', path=greedy_dir or None) is None:
            where = f'in {greedy_dir} (the executable has to be named greedy)' if greedy_dir else 'on PATH (or set --greedy_path)'
            problems.append(f'greedy not found {where}; it is required for the lesion mask registration.')

    if problems:
        raise RuntimeError('Missing dependencies:\n  - ' + '\n  - '.join(problems))


# image helpers
def harmonize_affines(input_path, output_path):
    """
    This function saves a NIfTI image (input_path) to output_path with its qform and sform set to the same
    (nibabel-resolved) affine. Adapted from LST-AI (see https://github.com/CompImg/LST-AI/issues/44).

    A NIfTI file stores two affines. nibabel (used e.g. by create_NAWM and extract_intensity_features)
    reads img.affine, which prefers the sform when sform_code > 0, while greedy (used by LST-AI and for the
    lesion mask registration) reads the qform. When an earlier co-registration step updates only the sform, the two disagree and
    segmentations are mislocated. Setting both forms to img.affine keeps every downstream tool consistent.
    When the two forms already agree this is a no-op. Voxel data are not changed.

    Parameters:
    -----------
    input_path : str
        Path of the input NIfTI image
    output_path : str
        Path of the output NIfTI image with harmonized qform and sform

    Returns:
    --------
    None
        The function saves the image with harmonized qform and sform to output_path
    """
    img = nib.load(input_path)
    # qform/sform only exist in NIfTI files (e.g. not in FreeSurfer .mgz files)
    if not isinstance(img, (nib.Nifti1Image, nib.Nifti2Image)):
        raise ValueError(f'Cannot harmonize qform and sform, {input_path} is not a NIfTI file.')
    affine = img.affine
    code = int(img.header["sform_code"]) or int(img.header["qform_code"]) or 1
    img.set_qform(affine, code=code)
    img.set_sform(affine, code=code)
    nib.save(img, output_path)

def check_same_grid(image_path, reference_path):
    """
    This function checks that an image (e.g. an existing segmentation) is on the voxel grid of a reference image
    (e.g. the T1w image): same dimensions and same affine (as read by nibabel). It raises a ValueError otherwise,
    e.g. for a lesion mask in FLAIR space.

    Parameters:
    -----------
    image_path : str
        Path of the image to check
    reference_path : str
        Path of the reference image

    Returns:
    --------
    None
    """
    image, reference = nib.load(image_path), nib.load(reference_path)
    if image.shape[:3] != reference.shape[:3] or not np.allclose(image.affine, reference.affine, atol=1e-3):
        raise ValueError(f'{image_path} is not in the space of {reference_path} (dimensions {image.shape[:3]} '
                         f'vs {reference.shape[:3]}, affines differ by up to '
                         f'{np.abs(image.affine - reference.affine).max():.3g}).')