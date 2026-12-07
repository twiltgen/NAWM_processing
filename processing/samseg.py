import argparse
import os
import re
import shlex
import shutil
import subprocess
from datetime import datetime
from pathlib import Path


def get_freesurfer_env(freesurfer_path):
    """
    Sources the FreeSurfer setup script once (in a throwaway bash process) and returns the
    resulting environment as a dict. Downstream subprocess calls reuse this dict via the
    env= argument instead of each re-sourcing SetUpFreeSurfer.sh themselves, which avoids
    repeated shell-startup and script-parsing overhead on every single command.

    Parameters:
    -----------
    freesurfer_path : str
        Path to freesurfer binaries

    Returns:
    --------
    env : dict
        Environment variables (including PATH, FREESURFER_HOME, etc.) after sourcing
        SetUpFreeSurfer.sh, suitable for passing as subprocess.run(..., env=env)
    """
    # FS_OVERRIDE=1 makes the setup script overwrite variables (e.g. SUBJECTS_DIR) that another FreeSurfer
    # installation sourced in the calling shell may have set already
    cmd = f'''
            export FREESURFER_HOME={shlex.quote(freesurfer_path)} && \
            export FS_OVERRIDE=1 && \
            source {shlex.quote(os.path.join(freesurfer_path, 'SetUpFreeSurfer.sh'))} > /dev/null && \
            env -0
          '''
    result = subprocess.run(cmd, shell=True, executable='/bin/bash',
                            capture_output=True, text=True, check=True)
    env = dict(
        entry.split('=', 1) for entry in result.stdout.split('\0') if '=' in entry
    )

    # make sure the FreeSurfer tools resolve to the requested installation and not to another one on the PATH
    fs_home = os.path.realpath(freesurfer_path)
    for tool in ('run_samseg', 'mri_coreg', 'mri_vol2vol', 'mri_convert'):
        tool_path = shutil.which(tool, path=env.get('PATH', ''))
        if tool_path is None or not os.path.realpath(tool_path).startswith(fs_home + os.sep):
            raise RuntimeError(f'{tool} does not resolve to the FreeSurfer installation {freesurfer_path} (found: {tool_path}).')
    return env


def run_command(cmd, env, timeout):
    """
    Runs a FreeSurfer command in the provided environment and raises an error if it fails or times out.

    Parameters:
    -----------
    cmd : list of str
        Command and its arguments
    env : dict
        FreeSurfer-enabled environment (from get_freesurfer_env) to run the command with
    timeout : int
        Maximum run time of the command in seconds

    Returns:
    --------
    None
    """
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    if result.returncode != 0:
        # FreeSurfer tools often report errors on stdout, so fall back to it if stderr is empty
        message = (result.stderr or result.stdout)[-2000:]
        raise RuntimeError(f'{cmd[0]} failed with exit code {result.returncode}:\n{message}')


def coreg_T1_FLAIR(im_t1, im_flair, im_flair_reg, reg_transform, env):
    """
    This function coregisters the T1w and FLAIR images (FLAIR -> T1w), which is necessary for processing with SAMSEG.
    We use mri_coreg to generate the transformation and mri_vol2vol to apply the transformation to the FLAIR image.

    Parameters:
    -----------
    im_t1 : str
        Path of the T1w image in original subject space
    im_flair : str
        Path of the FLAIR image in original subject space
    im_flair_reg : str
        Path of the output FLAIR image registered to T1w space (format is set by the extension, e.g. .nii.gz or .mgz)
    reg_transform : str
        Path of the output FLAIR -> T1w transformation (.lta)
    env : dict
        FreeSurfer-enabled environment (from get_freesurfer_env) to run commands with

    Returns:
    --------
    None
        This function produces the FLAIR image registered to the T1w image and the corresponding transformation.
    """
    # mri_coreg: estimate the FLAIR -> T1w transformation
    run_command(['mri_coreg', '--mov', im_flair, '--ref', im_t1, '--reg', reg_transform],
                env=env, timeout=3600)

    # mri_vol2vol: apply the transformation to the FLAIR image
    run_command(['mri_vol2vol', '--mov', im_flair, '--reg', reg_transform, '--o', im_flair_reg, '--targ', im_t1],
                env=env, timeout=3600)


def process_samseg(t1w, flair, seg_out, flair_reg_out, freesurfer_path, threads=4):
    """
    This function applies SAMSEG cross sectional segmentation (including lesion segmentation) to one T1w/FLAIR image pair.
    First, the FLAIR image is registered to the T1w image (mri_coreg + mri_vol2vol).
    Next, SAMSEG is run with the T1w image and the registered FLAIR image as input, and we check that SAMSEG
    finished successfully by making sure that the seg.mgz file and the stats files (samseg.stats, sbtiv.stats)
    were generated in the folder of seg_out.
    Finally, the segmentation is converted to nifti.

    Parameters:
    -----------
    t1w : str
        Path of the T1w image in original subject space
    flair : str
        Path of the FLAIR image in original subject space
    seg_out : str or None
        Path of the output nifti segmentation
    flair_reg_out : str or None
        Path of the output FLAIR image registered to T1w space. The transformation is saved next to it
        with the extension replaced by .lta
    freesurfer_path : str
        Path to freesurfer binaries
    threads : int
        Number of threads used by SAMSEG

    Returns:
    --------
    seg_out : str
        Path of the nifti segmentation (in T1w space)
    """
    # validate inputs
    if not os.path.exists(t1w):
        raise FileNotFoundError(f'T1w image not found: {t1w}')
    if not os.path.exists(flair):
        raise FileNotFoundError(f'FLAIR image not found: {flair}')

    # define output paths and create output folder if it does not exist
    output_dir = os.path.dirname(seg_out)
    reg_transform = re.sub(r'(\.nii\.gz|\.nii|\.mgz)$', '', flair_reg_out) + '.lta'
    seg_mgz = os.path.join(output_dir, 'seg.mgz')
    stats = os.path.join(output_dir, 'samseg.stats')
    stats_tiv = os.path.join(output_dir, 'sbtiv.stats')
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # case label for logging
    case = Path(t1w).name

    # source the FreeSurfer environment once instead of once per command
    env = get_freesurfer_env(freesurfer_path)

    # register FLAIR -> T1w
    print(f'{datetime.now()} {case}: start FLAIR->T1w registration...')
    coreg_T1_FLAIR(im_t1=t1w,
                   im_flair=flair,
                   im_flair_reg=flair_reg_out,
                   reg_transform=reg_transform,
                   env=env)
    print(f'{datetime.now()} {case}: FLAIR->T1w registration DONE!')

    # run SAMSEG cross sectional segmentation
    print(f'{datetime.now()} {case}: start SAMSEG segmentation...')
    run_command(['run_samseg', '--input', t1w, flair_reg_out,
                 '--threads', str(threads), '--pallidum-separate', '--lesion',
                 '--lesion-mask-pattern', '0', '1', '-o', output_dir],
                env=env, timeout=15000)

    # check if output folder contains seg.mgz and the stats files, indicating that SAMSEG successfully finished
    missing = [x for x in (seg_mgz, stats, stats_tiv) if not os.path.exists(x)]
    if missing:
        raise RuntimeError(f'{case}: SAMSEG did not generate the following files: {missing}')
    print(f'{datetime.now()} {case}: SAMSEG segmentation DONE!')

    # convert segmentation to nifti
    print(f'{datetime.now()} {case}: convert seg.mgz to nifti file...')
    run_command(['mri_convert', seg_mgz, seg_out],
                env=env, timeout=3600)
    print(f'{datetime.now()} {case}: convert seg.mgz to nifti DONE!')

    return seg_out


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Run SAMSEG cross sectional segmentation (with lesion segmentation) on one T1w/FLAIR image pair.')
    parser.add_argument('-t1', '--t1_image',
                        help='Path of input T1w image.',
                        type=str,
                        required=True)

    parser.add_argument('-flair', '--flair_image',
                        help='Path of input FLAIR image (in original space, it is registered to the T1w image).',
                        type=str,
                        required=True)

    parser.add_argument('-o_seg', '--output_segmentation',
                        help='Path of output nifti segmentation. All other SAMSEG files are stored in the same folder.',
                        type=str,
                        required=True)

    parser.add_argument('-o_flair', '--output_flair',
                        help='Path of output FLAIR image registered to T1w space (the transformation is saved next to it as .lta).',
                        type=str,
                        required=True)

    parser.add_argument('-f', '--freesurfer_path',
                        help='Path to freesurfer binaries.',
                        type=str,
                        required=True)

    parser.add_argument('-t', '--threads',
                        help='Number of threads used by SAMSEG (default: 4).',
                        type=int,
                        default=4)

    # read the arguments
    args = parser.parse_args()

    # call function
    process_samseg(t1w=args.t1_image,
                   flair=args.flair_image,
                   seg_out=args.output_segmentation,
                   flair_reg_out=args.output_flair,
                   freesurfer_path=args.freesurfer_path,
                   threads=args.threads)
