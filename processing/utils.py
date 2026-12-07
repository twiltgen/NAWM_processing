import os
import shutil
import re
import nibabel as nib

# FreeSurfer version the pipeline was validated with (SAMSEG results differ between versions)
REQUIRED_FS_VERSION = '7.3.2'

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

# dependency helpers
def check_dependencies(ants_path='', fs_path='', lst_path='lst', greedy_path='', full_mode=True):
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
        Path to the FreeSurfer installation (FREESURFER_HOME), only checked if full_mode is True
    lst_path : str
        Path to the lst executable of the LST-AI environment (or 'lst' if it is on PATH), only checked if full_mode is True
    greedy_path : str
        Folder containing the greedy executable (or the path of the executable itself), or '' to search the PATH,
        only checked if full_mode is True
    full_mode : bool
        True if SAMSEG and LST-AI are run (i.e. not --masking_only)

    Returns:
    --------
    None
    """
    problems = []

    # ANTs (bias field correction), needed in both modes
    if shutil.which('N4BiasFieldCorrection', path=ants_path or None) is None:
        where = f'in {ants_path}' if ants_path else 'on PATH (or set --ants_path)'
        problems.append(f'ANTs N4BiasFieldCorrection not found {where}.')

    if full_mode:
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

        # LST-AI and the tools it calls (HD-BET from the same environment, greedy)
        lst_exe = shutil.which(lst_path)
        if lst_exe is None:
            problems.append(f'LST-AI executable not found: {lst_path} (set --lst_path).')
        elif shutil.which('hd-bet', path=os.path.dirname(lst_exe) + os.pathsep + os.environ.get('PATH', '')) is None:
            problems.append(f'HD-BET (hd-bet) not found next to {lst_exe} or on PATH.')

        # greedy (LST-AI calls it by name, so the executable has to be named greedy)
        greedy_dir = os.path.dirname(greedy_path) if os.path.isfile(greedy_path) else greedy_path
        if shutil.which('greedy', path=greedy_dir or None) is None:
            where = f'in {greedy_dir} (the executable has to be named greedy)' if greedy_dir else 'on PATH (or set --greedy_path)'
            problems.append(f'greedy not found {where}; it is required by LST-AI and for the lesion mask registration.')

    if problems:
        raise RuntimeError('Missing dependencies:\n  - ' + '\n  - '.join(problems))


# image helpers
def harmonize_affines(input_path, output_path):
    """
    This function saves a NIfTI image (input_path) to output_path with its qform and sform set to the same
    (nibabel-resolved) affine. Adapted from LST-AI (see https://github.com/CompImg/LST-AI/issues/44).

    A NIfTI file stores two affines. nibabel (used e.g. by create_NAWM and extract_intensity_features)
    reads img.affine, which prefers the sform when sform_code > 0, while greedy (used by LST-AI for registration)
    reads the qform. When an earlier co-registration step updates only the sform, the two disagree and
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