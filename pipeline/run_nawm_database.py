#!/usr/bin/env python3
# coding: utf-8

"""
Apply the NAWM pipeline (processing/nawm.py) to all T1w/FLAIR image pairs of a BIDS database.

Example:
    python3 pipeline/run_nawm_database.py \\
        --bids_dir /data/my_BIDS_database \\
        --FS_path /opt/freesurfer \\
        --lst_path /opt/lst-ai/env/bin/lst \\
        --ants_path /opt/ants/bin \\
        --greedy_path /opt/greedy/bin \\
        --n_jobs 3 --threads 8

For every session (sub-<label>/ses-<label>/anat, or sub-<label>/anat in databases without sessions)
the T1w and FLAIR images are processed with nawm.py, which writes its results to
<output_dir>/sub-<label>/ses-<label>/anat (default output_dir: <bids_dir>/derivatives/NAWM_pipeline).
Afterwards, the subject and session of the T1w file name are put in front of the names of these files
(e.g. desc-biascorr_T1w.nii.gz -> sub-01_ses-01_desc-biascorr_T1w.nii.gz).
Each session gets a log file in <output_dir>/logs, and a summary table of the run is written to
<output_dir>/logs/summary_<date>_<time>.csv.

To process only some sessions, list them in a csv file with the columns subID and sesID and pass it with
--cohort (IDs without "sub-"/"ses-", e.g. a row "01,01" for sub-01/ses-01).
Sessions that were already processed are skipped, so the script can simply be started again after an
interruption or after adding new sessions (use --overwrite to process them again).
Existing SAMSEG results can be used instead of running SAMSEG again (--samseg_dir, e.g.
<bids_dir>/derivatives/samseg-7.3.2), and additionally existing LST-AI lesion masks in T1w space (--lstai_dir, then
nawm.py runs with --masking_only). These folders need the same layout as the database (sub-<label>/ses-<label>/anat);
the stats files have to be in the same folder as the segmentation. Sessions without them are skipped and reported.
All paths (database, output folder, cohort file, existing segmentations, external tools) must be given as absolute paths.
Run with --dry_run first to check which sessions are found.
"""
import argparse
import csv
import os
import shlex
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

# make the processing package importable, independent of the current working directory
REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR))

from processing.utils import check_dependencies, find_stats_files, get_bids_prefix, SAMSEG_STATS, LSTAI_STATS

NAWM_SCRIPT = REPO_DIR / 'processing' / 'nawm.py'

# nawm.py copies this file to the output folder last, so it marks a successful nawm.py run. It is renamed last
# (with the BIDS prefix of the session, e.g. sub-01_ses-01_), so the renamed file marks a successfully processed session.
FINAL_OUTPUT = 'desc-biascorr_label-NAWM_T1w_stats-intensity.csv'


def find_existing_segmentation(derivatives_dir, sub, ses, suffix, stats_names, name, option):
    """
    This function finds the existing segmentation of a session: the one file ending with suffix in
    <derivatives_dir>/sub-<label>/ses-<label>/anat (or <derivatives_dir>/sub-<label>/anat without sessions),
    with its stats files in the same folder (see find_stats_files).

    Parameters:
    -----------
    derivatives_dir : Path
        Folder with the existing segmentations (e.g. <bids_dir>/derivatives/samseg-7.3.2)
    sub, ses : str
        Subject and session folder names (ses is None for databases without sessions)
    suffix : str
        End of the file name of the segmentation (e.g. 'seg.nii.gz')
    stats_names : tuple of str
        Names of the stats files (SAMSEG_STATS or LSTAI_STATS)
    name : str
        Name of the segmentation for the problem message (e.g. 'SAMSEG segmentation')
    option : str
        Option that sets the suffix, for the problem message (e.g. '--samseg_suffix')

    Returns:
    --------
    path : str
        Path of the segmentation ('' if there is a problem)
    problem : str
        Why the segmentation cannot be used ('' if it can be used)
    """
    anat_dir = (derivatives_dir / sub / ses if ses else derivatives_dir / sub) / 'anat'
    files = sorted(anat_dir.glob(f'*{suffix}'))
    if len(files) == 0:
        return '', f'no {name} (*{suffix}) in {anat_dir}'
    if len(files) > 1:
        return '', f'{len(files)} {name}s (*{suffix}), use a more specific {option}: ' + ', '.join(f.name for f in files)
    try:
        find_stats_files(files[0], stats_names)
    except FileNotFoundError as error:
        return '', str(error)
    return str(files[0]), ''


def find_sessions(bids_dir, t1_suffix, flair_suffix, cohort=None, samseg_dir=None, samseg_suffix='seg.nii.gz',
                  lstai_dir=None, lstai_suffix='space-T1w_label-lesion_mask.nii.gz'):
    """
    This function searches the BIDS database for sessions and their T1w and FLAIR images.
    A session is usable if its anat folder contains exactly one file ending with t1_suffix and exactly one
    file ending with flair_suffix; otherwise the reason is stored in 'problem'.
    If samseg_dir (and lstai_dir) are given, the existing segmentations of the session are searched as well
    (see find_existing_segmentation), and a session without them is not usable either.

    Parameters:
    -----------
    bids_dir : Path
        Path of the BIDS database
    t1_suffix : str
        End of the T1w file names (e.g. 'T1w.nii.gz' or 'space-mni_T1w.nii.gz')
    flair_suffix : str
        End of the FLAIR file names (e.g. 'FLAIR.nii.gz')
    cohort : list of tuple or None
        Only these sessions, as (sub, ses) with prefixes (e.g. ('sub-01', 'ses-01')),
        or all sessions of the database if None
    samseg_dir : Path or None
        Folder with existing SAMSEG segmentations, or None if SAMSEG is run
    samseg_suffix : str
        End of the file names of the existing SAMSEG segmentations
    lstai_dir : Path or None
        Folder with existing LST-AI lesion masks in T1w space, or None if LST-AI is run
    lstai_suffix : str
        End of the file names of the existing LST-AI lesion masks

    Returns:
    --------
    sessions : list of dict
        One dict per session with the keys 'sub', 'ses' (None for databases without sessions), 'id',
        't1', 'flair', 'samseg_seg', 'lstai_seg' ('' if not used) and 'problem' (empty string if the session
        can be processed)
    """
    if cohort is None:
        cohort = []
        for sub_dir in sorted(p for p in bids_dir.glob('sub-*') if p.is_dir()):
            ses_dirs = sorted(p for p in sub_dir.glob('ses-*') if p.is_dir())
            # databases without sessions have the anat folder directly in the subject folder
            cohort += [(sub_dir.name, ses_dir.name) for ses_dir in ses_dirs] or [(sub_dir.name, None)]

    sessions = []
    for sub, ses in cohort:
        ses_dir = bids_dir / sub / ses if ses else bids_dir / sub
        anat_dir = ses_dir / 'anat'
        t1_files = sorted(anat_dir.glob(f'*{t1_suffix}'))
        flair_files = sorted(anat_dir.glob(f'*{flair_suffix}'))

        problems = []
        if not ses_dir.is_dir():
            # only possible for sessions listed in the cohort file
            problems.append(f'not in the BIDS database ({ses_dir} not found)')
        else:
            for name, files, suffix, option in (('T1w', t1_files, t1_suffix, '--t1_suffix'),
                                                ('FLAIR', flair_files, flair_suffix, '--flair_suffix')):
                if len(files) == 0:
                    problems.append(f'no {name} image (*{suffix}) in {anat_dir}')
                elif len(files) > 1:
                    problems.append(f'{len(files)} {name} images (*{suffix}), use a more specific {option}: '
                                    + ', '.join(f.name for f in files))

        # existing segmentations (if used)
        samseg_seg = lstai_seg = ''
        if samseg_dir:
            samseg_seg, problem = find_existing_segmentation(samseg_dir, sub, ses, samseg_suffix, SAMSEG_STATS,
                                                             'SAMSEG segmentation', '--samseg_suffix')
            problems += [problem] if problem else []
        if lstai_dir:
            lstai_seg, problem = find_existing_segmentation(lstai_dir, sub, ses, lstai_suffix, LSTAI_STATS,
                                                            'LST-AI lesion mask', '--lstai_suffix')
            problems += [problem] if problem else []

        sessions.append({'sub': sub,
                         'ses': ses,
                         'id': f'{sub}_{ses}' if ses else sub,
                         't1': str(t1_files[0]) if len(t1_files) == 1 else '',
                         'flair': str(flair_files[0]) if len(flair_files) == 1 else '',
                         'samseg_seg': samseg_seg,
                         'lstai_seg': lstai_seg,
                         'problem': '; '.join(problems)})
    return sessions


def session_dir(output_dir, session):
    """Returns the output folder of a session (<output_dir>/sub-<label>[/ses-<label>])."""
    return output_dir / session['sub'] / session['ses'] if session['ses'] else output_dir / session['sub']


def final_output(output_dir, session):
    """Returns the path of the file that marks a successfully processed session (FINAL_OUTPUT with the BIDS prefix)."""
    return session_dir(output_dir, session) / 'anat' / (get_bids_prefix(session['t1']) + FINAL_OUTPUT)


def add_bids_prefix(anat_dir, prefix):
    """
    This function puts the BIDS prefix of the session in front of the names of the files that nawm.py wrote to the
    anat folder (e.g. desc-biascorr_T1w.nii.gz -> sub-01_ses-01_desc-biascorr_T1w.nii.gz). Files with the new name
    from an earlier run are replaced. FINAL_OUTPUT is renamed last, so that it only gets its new name if all
    other files were renamed.

    Parameters:
    -----------
    anat_dir : Path
        Output folder of the session, to which nawm.py wrote its results
    prefix : str
        BIDS prefix of the session (from get_bids_prefix, e.g. 'sub-01_ses-01_')

    Returns:
    --------
    None
    """
    files = [f for f in anat_dir.iterdir() if f.is_file() and not f.name.startswith(prefix)]
    # sort FINAL_OUTPUT to the end (False < True)
    for file in sorted(files, key=lambda f: f.name == FINAL_OUTPUT):
        file.replace(anat_dir / f'{prefix}{file.name}')


def build_command(session, args, output_dir):
    """Returns the nawm.py command line for one session."""
    cmd = [sys.executable, '-u', str(NAWM_SCRIPT),
           '--t1', session['t1'],
           '--flair', session['flair'],
           '--output', str(session_dir(output_dir, session) / 'anat'),
           '--temp', str(session_dir(output_dir, session) / 'temp'),
           '--lst_path', args.lst_path,
           '--device', args.device,
           '--threads', str(args.threads),
           '--erosion_element', *[str(x) for x in args.erosion_element],
           '--WM_label', *[str(x) for x in args.wm_label]]
    if session['samseg_seg']:
        cmd += ['--samseg_seg', session['samseg_seg']]
    if session['lstai_seg']:
        cmd += ['--masking_only', '--lstai_seg', session['lstai_seg']]
    if args.fs_path:
        cmd += ['--FS_path', args.fs_path]
    if args.ants_path:
        cmd += ['--ants_path', args.ants_path]
    if args.greedy_path:
        cmd += ['--greedy_path', args.greedy_path]
    if args.intensity_map:
        cmd.append('--intensity_map')
    return cmd


def run_session(session, args, output_dir, log_dir):
    """
    This function runs nawm.py for one session in a separate process (so that a failing session does not stop
    the other sessions) and writes its output to a log file.
    After a successful run, the BIDS prefix of the session is put in front of the names of the output files.
    The temp folder is created fresh for every run and deleted after a successful run (unless --keep_temp is set);
    after a failed run it is kept for debugging.

    Parameters:
    -----------
    session : dict
        One session as returned by find_sessions()
    args : argparse.Namespace
        Command line arguments of the main script
    output_dir : Path
        Path of the output folder
    log_dir : Path
        Path of the log folder

    Returns:
    --------
    result : dict
        'status' ('done' or 'failed'), 'minutes' (run time) and 'log' (path of the log file)
    """
    anat_dir = session_dir(output_dir, session) / 'anat'
    temp_dir = session_dir(output_dir, session) / 'temp'
    prefix = get_bids_prefix(session['t1'])
    marker = final_output(output_dir, session)
    log_file = log_dir / f'{session["id"]}.log'

    # start from an empty temp folder (nawm.py reuses existing intermediate files) and remove the marker of a
    # previous run, so that a failed run cannot be mistaken for a successful one
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    if marker.exists():
        marker.unlink()

    cmd = build_command(session, args, output_dir)

    # limit the number of threads of ITK-based tools (e.g. N4BiasFieldCorrection), which otherwise use all
    # cores of the machine, also when several sessions run in parallel
    env = os.environ.copy()
    env['ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS'] = str(args.threads)

    start = time.time()
    with open(log_file, 'w') as log:
        log.write(f'{datetime.now()} Command:\n{shlex.join(cmd)}\n\n')
        log.flush()
        returncode = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode

        # nawm.py writes generic file names: if it finished successfully, put the BIDS prefix in front of them
        if returncode == 0 and (anat_dir / FINAL_OUTPUT).exists():
            add_bids_prefix(anat_dir, prefix)
            
    minutes = (time.time() - start) / 60

    success = returncode == 0 and marker.exists()
    if success and not args.keep_temp:
        shutil.rmtree(temp_dir, ignore_errors=True)
    return {'status': 'done' if success else 'failed', 'minutes': round(minutes, 1), 'log': str(log_file)}


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description='Apply the NAWM pipeline (processing/nawm.py) to all T1w/FLAIR image pairs of a BIDS database. '
                    'All paths must be given as absolute paths.')

    # Database
    parser.add_argument('--bids_dir',
                        help='Path of the BIDS database.',
                        type=str,
                        required=True)
    parser.add_argument('--output_dir',
                        help='Output folder (default: <bids_dir>/derivatives/NAWM_pipeline).',
                        type=str,
                        default=None)
    parser.add_argument('--cohort',
                        help='CSV file listing the sessions to process, with the columns subID and sesID and one row '
                             'per session (IDs without "sub-"/"ses-"). Default: all sessions of the database.',
                        type=str,
                        default=None)
    parser.add_argument('--t1_suffix',
                        help='End of the T1w file names in the anat folders. Make it more specific if a session '
                             'contains several T1w images, e.g. "space-mni_T1w.nii.gz" or "acq-mprage_T1w.nii.gz" (default: T1w.nii.gz).',
                        type=str,
                        default='T1w.nii.gz')
    parser.add_argument('--flair_suffix',
                        help='End of the FLAIR file names in the anat folders (default: FLAIR.nii.gz).',
                        type=str,
                        default='FLAIR.nii.gz')

    # Existing segmentations (optional)
    parser.add_argument('--samseg_dir',
                        help='Folder with existing SAMSEG results in the layout of the database (sub-<label>/ses-<label>/anat), '
                             'e.g. <bids_dir>/derivatives/samseg-7.3.2. SAMSEG is then not run. The files ending with '
                             'samseg.stats and sbtiv.stats have to be in the same folder as the segmentation.',
                        type=str,
                        default=None)
    parser.add_argument('--samseg_suffix',
                        help='End of the file names of the existing SAMSEG segmentations (nii.gz) in --samseg_dir (default: seg.nii.gz).',
                        type=str,
                        default='seg.nii.gz')
    parser.add_argument('--lstai_dir',
                        help='Folder with existing LST-AI lesion masks in T1w space, in the layout of the database; only '
                             'together with --samseg_dir. LST-AI is then not run (nawm.py --masking_only). The files ending '
                             'with lesion_stats.csv and annotated_lesion_stats.csv have to be in the same folder as the mask.',
                        type=str,
                        default=None)
    parser.add_argument('--lstai_suffix',
                        help='End of the file names of the existing LST-AI lesion masks in --lstai_dir '
                             '(default: space-T1w_label-lesion_mask.nii.gz).',
                        type=str,
                        default='space-T1w_label-lesion_mask.nii.gz')

    # External tools
    parser.add_argument('--FS_path',
                        dest='fs_path',
                        help='Path to the FreeSurfer installation (FREESURFER_HOME, validated with v7.3.2). '
                             'Required unless --samseg_dir is given.',
                        type=str,
                        default='')
    parser.add_argument('--lst_path',
                        help='Path to the lst executable of the LST-AI environment (validated with LST-AI v2.0.0; default: lst on PATH). '
                             'Not needed with --lstai_dir.',
                        type=str,
                        default='lst')
    parser.add_argument('--ants_path',
                        help='Folder containing the ANTs binaries (default: N4BiasFieldCorrection on PATH).',
                        type=str,
                        default='')
    parser.add_argument('--greedy_path',
                        help='Folder containing the greedy executable, used for the lesion mask registration (default: greedy on PATH).',
                        type=str,
                        default='')

    # Pipeline settings (passed on to nawm.py)
    parser.add_argument('--erosion_element',
                        help='Dimensions of the structuring element for the NAWM mask erosion (default: 3 3 3).',
                        nargs=3,
                        type=int,
                        default=[3, 3, 3])
    parser.add_argument('--WM_label',
                        dest='wm_label',
                        help='Label(s) of WM in the SAMSEG segmentation (default: 2 41).',
                        nargs='+',
                        type=int,
                        default=[2, 41])
    parser.add_argument('--intensity_map',
                        help='Additionally store the NAWM-masked bias-corrected T1w image.',
                        action='store_true')

    # Computing resources
    parser.add_argument('--n_jobs',
                        help='Number of sessions processed in parallel (default: 1).',
                        type=int,
                        default=1)
    parser.add_argument('--threads',
                        help='Number of threads per session, used by SAMSEG, LST-AI, greedy and ANTs (default: 4).',
                        type=int,
                        default=4)
    parser.add_argument('--device',
                        help='GPU ID (e.g. 0) or "cpu", used by LST-AI (default: 0).',
                        type=str,
                        default='0')

    # Run control
    parser.add_argument('--overwrite',
                        help='Process sessions again even if they were already processed.',
                        action='store_true')
    parser.add_argument('--keep_temp',
                        help='Keep the temp folder of successfully processed sessions (temp folders of failed sessions are always kept).',
                        action='store_true')
    parser.add_argument('--dry_run',
                        help='Only report the sessions found and their input problems and check the external tools, '
                             'without processing anything.',
                        action='store_true')

    args = parser.parse_args()
    if args.lstai_dir and not args.samseg_dir:
        parser.error('--lstai_dir can only be used together with --samseg_dir (nawm.py --masking_only needs both segmentations).')

    # ----------------------------------------------------------------------------------------------------------------
    # 1. Folders
    # Check the BIDS database and the folders with existing segmentations, and set the output and log folders
    # (all paths are expected to be absolute).
    # ----------------------------------------------------------------------------------------------------------------
    bids_dir = Path(args.bids_dir)
    if not bids_dir.is_dir():
        sys.exit(f'BIDS database not found: {bids_dir}')
    samseg_dir = Path(args.samseg_dir) if args.samseg_dir else None
    lstai_dir = Path(args.lstai_dir) if args.lstai_dir else None
    for folder, option in ((samseg_dir, '--samseg_dir'), (lstai_dir, '--lstai_dir')):
        if folder and not folder.is_dir():
            sys.exit(f'Folder of {option} not found: {folder}')
    output_dir = Path(args.output_dir) if args.output_dir else bids_dir / 'derivatives' / 'NAWM_pipeline'
    log_dir = output_dir / 'logs'

    # ----------------------------------------------------------------------------------------------------------------
    # 2. External tools
    # Check once that all external tools can be found. A missing tool is only reported after the session overview,
    # so that a dry run still lists the sessions.
    # ----------------------------------------------------------------------------------------------------------------
    try:
        check_dependencies(ants_path=args.ants_path,
                           fs_path=args.fs_path,
                           lst_path=args.lst_path,
                           greedy_path=args.greedy_path,
                           run_samseg=samseg_dir is None,
                           run_lstai=lstai_dir is None)
        dependency_error = None
    except RuntimeError as error:
        dependency_error = error

    # ----------------------------------------------------------------------------------------------------------------
    # 3. Sessions
    # Read the cohort file (if given), find the T1w/FLAIR images (and existing segmentations) of each session and
    # decide whether it is processed, or skipped because it was already processed or because of an input problem.
    # ----------------------------------------------------------------------------------------------------------------
    cohort = None
    if args.cohort:
        with open(args.cohort, newline='') as f:
            cohort = [(f'sub-{row["subID"]}', f'ses-{row["sesID"]}') for row in csv.DictReader(f)]

    sessions = find_sessions(bids_dir, args.t1_suffix, args.flair_suffix, cohort=cohort,
                             samseg_dir=samseg_dir, samseg_suffix=args.samseg_suffix,
                             lstai_dir=lstai_dir, lstai_suffix=args.lstai_suffix)
    for session in sessions:
        # already processed sessions are not reported as input problems, e.g. sessions that were processed without
        # --samseg_dir in an earlier run and have no existing SAMSEG segmentation
        if session['t1'] and final_output(output_dir, session).exists() and not args.overwrite:
            session['status'] = 'skipped: already processed'
        elif session['problem']:
            session['status'] = 'skipped: input problem'
        else:
            session['status'] = 'to do'
    todo = [s for s in sessions if s['status'] == 'to do']

    # ----------------------------------------------------------------------------------------------------------------
    # 4. Overview
    # Print the sessions found and their input problems. A dry run stops here, as does a run with missing tools.
    # ----------------------------------------------------------------------------------------------------------------
    print(f'BIDS database:  {bids_dir}')
    print(f'Output folder:  {output_dir}')
    if args.cohort:
        print(f'Cohort file:    {args.cohort} ({len(cohort)} sessions)')
    if samseg_dir:
        print(f'Existing SAMSEG segmentations: {samseg_dir} (*{args.samseg_suffix}), SAMSEG is not run')
    if lstai_dir:
        print(f'Existing LST-AI lesion masks:  {lstai_dir} (*{args.lstai_suffix}), LST-AI is not run (--masking_only)')
    print(f'Sessions found: {len(sessions)}  (to process: {len(todo)}, '
          f'already processed: {sum(s["status"] == "skipped: already processed" for s in sessions)}, '
          f'input problems: {sum(s["status"] == "skipped: input problem" for s in sessions)})')
    for session in sessions:
        if session['status'] == 'skipped: input problem':
            print(f'  {session["id"]}: {session["problem"]}')

    if not sessions:
        sys.exit('No sessions found. Check the provided --bids_dir directory.')

    if dependency_error:
        print(f'\n{dependency_error}')
        sys.exit(1)
    if args.dry_run:
        print('\nDry run: all external tools were found, no session was processed.')
        sys.exit(0)

    # ----------------------------------------------------------------------------------------------------------------
    # 5. Processing
    # Run nawm.py for the sessions to do, --n_jobs of them in parallel, each in its own process with its own log file.
    # ----------------------------------------------------------------------------------------------------------------
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f'\n{datetime.now()} Processing {len(todo)} session(s), {args.n_jobs} in parallel '
          f'with {args.threads} threads each. Logs: {log_dir}')
    
    # pool of n_jobs threads; 
    # each thread processes one session at a time with run_session, 
    # which starts nawm.py as a separate process and waits for it
    with ThreadPoolExecutor(max_workers=max(1, args.n_jobs)) as executor:
        # submit all sessions at once: the first n_jobs start immediately, the others wait in a queue and start as
        # soon as a thread is free. Each future stands for the result of one session; the dict maps it to its session.
        futures = {executor.submit(run_session, session, args, output_dir, log_dir): session for session in todo}
        # as_completed returns the futures in the order in which the sessions finish
        for count, future in enumerate(as_completed(futures), start=1):
            session = futures[future]
            try:
                # add the result of run_session (status, minutes, log) to the session, for the summary table
                session.update(future.result())
            except Exception as error:
                # error in run_session itself, e.g. the log file could not be written (a failing nawm.py does not
                # end up here, it only sets the status to 'failed'); mark the session as failed, the others continue
                session.update({'status': 'failed', 'problem': f'{type(error).__name__}: {error}'})
            # progress line, e.g. '[3/120] sub-01_ses-01: done (17.2 min)'
            print(f'{datetime.now()} [{count}/{len(todo)}] {session["id"]}: {session["status"]}'
                  + (f' ({session["minutes"]} min)' if 'minutes' in session else '')
                  + (f', see {session["log"]}' if session['status'] == 'failed' and 'log' in session else ''))

    # ----------------------------------------------------------------------------------------------------------------
    # 6. Summary
    # Write the status of all sessions to a summary table in the log folder and list the failed sessions.
    # ----------------------------------------------------------------------------------------------------------------
    summary_file = log_dir / f'summary_{datetime.now():%Y%m%d_%H%M%S}.csv'
    columns = ['sub', 'ses', 'status', 'minutes', 'problem', 't1', 'flair', 'samseg_seg', 'lstai_seg', 'log']
    with open(summary_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(sessions)

    failed = [s for s in todo if s['status'] == 'failed']
    print(f'\nDone: {len(todo) - len(failed)} processed, {len(failed)} failed, '
          f'{len(sessions) - len(todo)} skipped. Summary: {summary_file}')
    if failed:
        print('Failed sessions (their temp folders were kept for debugging):')
        for session in failed:
            print(f'  {session["id"]}: {session.get("log", session["problem"])}')
        sys.exit(1)
