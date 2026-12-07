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
Each session gets a log file in <output_dir>/logs, and a summary table of the run is written to
<output_dir>/logs/summary_<date>_<time>.csv.

Sessions that were already processed are skipped, so the script can simply be started again after an
interruption or after adding new sessions (use --overwrite to process them again).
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

from processing.utils import check_dependencies

NAWM_SCRIPT = REPO_DIR / 'processing' / 'nawm.py'

# nawm.py copies this file to the output folder last, so it marks a successfully processed session
FINAL_OUTPUT = 'desc-biascorr_label-NAWM_T1w_stats-intensity.csv'


def normalize_labels(labels, prefix):
    """
    Returns the set of BIDS labels with prefix (e.g. 'sub-'), accepting labels given with or without it,
    or None if no labels were given.
    """
    if not labels:
        return None
    return {label if label.startswith(prefix) else prefix + label for label in labels}


def find_sessions(bids_dir, t1_suffix, flair_suffix, participant_labels=None, session_labels=None):
    """
    This function searches the BIDS database for sessions and their T1w and FLAIR images.
    A session is usable if its anat folder contains exactly one file ending with t1_suffix and exactly one
    file ending with flair_suffix; otherwise the reason is stored in 'problem'.

    Parameters:
    -----------
    bids_dir : Path
        Path of the BIDS database
    t1_suffix : str
        End of the T1w file names (e.g. 'T1w.nii.gz' or 'space-mni_T1w.nii.gz')
    flair_suffix : str
        End of the FLAIR file names (e.g. 'FLAIR.nii.gz')
    participant_labels : set of str or None
        Only sessions of these subjects (with 'sub-' prefix), or all subjects if None
    session_labels : set of str or None
        Only these sessions (with 'ses-' prefix), or all sessions if None

    Returns:
    --------
    sessions : list of dict
        One dict per session with the keys 'sub', 'ses' (None for databases without sessions), 'id',
        't1', 'flair' and 'problem' (empty string if the session can be processed)
    """
    sessions = []
    for sub_dir in sorted(p for p in bids_dir.glob('sub-*') if p.is_dir()):
        if participant_labels and sub_dir.name not in participant_labels:
            continue

        ses_dirs = sorted(p for p in sub_dir.glob('ses-*') if p.is_dir())
        # databases without sessions have the anat folder directly in the subject folder
        for ses_dir in ses_dirs or [None]:
            ses = ses_dir.name if ses_dir else None
            if session_labels and ses not in session_labels:
                continue

            anat_dir = (ses_dir or sub_dir) / 'anat'
            t1_files = sorted(anat_dir.glob(f'*{t1_suffix}'))
            flair_files = sorted(anat_dir.glob(f'*{flair_suffix}'))

            problems = []
            for name, files, suffix, option in (('T1w', t1_files, t1_suffix, '--t1_suffix'),
                                                ('FLAIR', flair_files, flair_suffix, '--flair_suffix')):
                if len(files) == 0:
                    problems.append(f'no {name} image (*{suffix}) in {anat_dir}')
                elif len(files) > 1:
                    problems.append(f'{len(files)} {name} images (*{suffix}), use a more specific {option}: '
                                    + ', '.join(f.name for f in files))

            sessions.append({'sub': sub_dir.name,
                             'ses': ses,
                             'id': f'{sub_dir.name}_{ses}' if ses else sub_dir.name,
                             't1': str(t1_files[0]) if len(t1_files) == 1 else '',
                             'flair': str(flair_files[0]) if len(flair_files) == 1 else '',
                             'problem': '; '.join(problems)})
    return sessions


def session_dir(output_dir, session):
    """Returns the output folder of a session (<output_dir>/sub-<label>[/ses-<label>])."""
    return output_dir / session['sub'] / session['ses'] if session['ses'] else output_dir / session['sub']


def build_command(session, args, output_dir):
    """Returns the nawm.py command line for one session."""
    cmd = [sys.executable, '-u', str(NAWM_SCRIPT),
           '--t1', session['t1'],
           '--flair', session['flair'],
           '--output', str(session_dir(output_dir, session) / 'anat'),
           '--temp', str(session_dir(output_dir, session) / 'temp'),
           '--FS_path', args.fs_path,
           '--lst_path', args.lst_path,
           '--device', args.device,
           '--threads', str(args.threads),
           '--erosion_element', *[str(x) for x in args.erosion_element],
           '--WM_label', *[str(x) for x in args.wm_label]]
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
    The temp folder is created fresh for every run and deleted after a successful run (unless --keep_temp is set);
    after a failed run it is kept for debugging.

    Returns:
    --------
    result : dict
        'status' ('done' or 'failed'), 'minutes' (run time) and 'log' (path of the log file)
    """
    anat_dir = session_dir(output_dir, session) / 'anat'
    temp_dir = session_dir(output_dir, session) / 'temp'
    log_file = log_dir / f'{session["id"]}.log'

    # start from an empty temp folder (nawm.py reuses existing intermediate files) and remove the marker of a
    # previous run, so that a failed run cannot be mistaken for a successful one
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    if (anat_dir / FINAL_OUTPUT).exists():
        (anat_dir / FINAL_OUTPUT).unlink()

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
    minutes = (time.time() - start) / 60

    success = returncode == 0 and (anat_dir / FINAL_OUTPUT).exists()
    if success and not args.keep_temp:
        shutil.rmtree(temp_dir, ignore_errors=True)
    return {'status': 'done' if success else 'failed', 'minutes': round(minutes, 1), 'log': str(log_file)}


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description='Apply the NAWM pipeline (processing/nawm.py) to all T1w/FLAIR image pairs of a BIDS database.')

    # Database
    parser.add_argument('--bids_dir',
                        help='Path of the BIDS database.',
                        type=str,
                        required=True)
    parser.add_argument('--output_dir',
                        help='Output folder (default: <bids_dir>/derivatives/NAWM_pipeline).',
                        type=str,
                        default=None)
    parser.add_argument('--participant_label',
                        help='Only process these subjects (with or without "sub-"), e.g. --participant_label 01 02.',
                        nargs='+',
                        default=None)
    parser.add_argument('--session_label',
                        help='Only process these sessions (with or without "ses-"), e.g. --session_label 01.',
                        nargs='+',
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

    # External tools
    parser.add_argument('--FS_path',
                        dest='fs_path',
                        help='Path to the FreeSurfer installation (FREESURFER_HOME, validated with v7.3.2).',
                        type=str,
                        required=True)
    parser.add_argument('--lst_path',
                        help='Path to the lst executable of the LST-AI environment (validated with LST-AI v2.0.0; default: lst on PATH).',
                        type=str,
                        default='lst')
    parser.add_argument('--ants_path',
                        help='Folder containing the ANTs binaries (default: N4BiasFieldCorrection on PATH).',
                        type=str,
                        default='')
    parser.add_argument('--greedy_path',
                        help='Folder containing the greedy executable, used by LST-AI and for the lesion mask registration (default: greedy on PATH).',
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
                        help='Only list the sessions that would be processed and check the external tools.',
                        action='store_true')

    args = parser.parse_args()

    # input and output folders
    bids_dir = Path(args.bids_dir).resolve()
    if not bids_dir.is_dir():
        sys.exit(f'BIDS database not found: {bids_dir}')
    output_dir = Path(args.output_dir).resolve() if args.output_dir else bids_dir / 'derivatives' / 'NAWM_pipeline'
    log_dir = output_dir / 'logs'
    # absolute paths, so that they stay valid in the nawm.py processes
    args.fs_path = os.path.abspath(args.fs_path)
    if os.sep in args.lst_path:
        args.lst_path = os.path.abspath(args.lst_path)
    if args.ants_path:
        args.ants_path = os.path.abspath(args.ants_path)
    if args.greedy_path:
        args.greedy_path = os.path.abspath(args.greedy_path)

    # check the external tools once before starting
    try:
        check_dependencies(ants_path=args.ants_path, fs_path=args.fs_path, lst_path=args.lst_path,
                           greedy_path=args.greedy_path, full_mode=True)
        dependency_error = None
    except RuntimeError as error:
        dependency_error = error

    # find sessions and decide what to do with each of them
    sessions = find_sessions(bids_dir, args.t1_suffix, args.flair_suffix,
                             participant_labels=normalize_labels(args.participant_label, 'sub-'),
                             session_labels=normalize_labels(args.session_label, 'ses-'))
    for session in sessions:
        if session['problem']:
            session['status'] = 'skipped: input problem'
        elif (session_dir(output_dir, session) / 'anat' / FINAL_OUTPUT).exists() and not args.overwrite:
            session['status'] = 'skipped: already processed'
        else:
            session['status'] = 'to do'
    todo = [s for s in sessions if s['status'] == 'to do']

    print(f'BIDS database:  {bids_dir}')
    print(f'Output folder:  {output_dir}')
    print(f'Sessions found: {len(sessions)}  (to process: {len(todo)}, '
          f'already processed: {sum(s["status"] == "skipped: already processed" for s in sessions)}, '
          f'input problems: {sum(s["status"] == "skipped: input problem" for s in sessions)})')
    for session in sessions:
        if session['problem']:
            print(f'  {session["id"]}: {session["problem"]}')

    if not sessions:
        sys.exit('No sessions found. Is --bids_dir the top folder of the BIDS database (containing the sub-* folders)?')

    if args.dry_run:
        print('\nDry run, sessions to process:')
        for session in todo:
            print(f'  {session["id"]}: {Path(session["t1"]).name}, {Path(session["flair"]).name}')
        if todo:
            print(f'\nCommand for the first session:\n{shlex.join(build_command(todo[0], args, output_dir))}')

    if dependency_error:
        print(f'\n{dependency_error}')
        sys.exit(1)
    if args.dry_run:
        print('\nAll external tools were found.')
        sys.exit(0)

    # process the sessions
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f'\n{datetime.now():%Y-%m-%d %H:%M:%S} Processing {len(todo)} session(s), {args.n_jobs} in parallel '
          f'with {args.threads} threads each. Logs: {log_dir}')
    with ThreadPoolExecutor(max_workers=max(1, args.n_jobs)) as executor:
        futures = {executor.submit(run_session, session, args, output_dir, log_dir): session for session in todo}
        for count, future in enumerate(as_completed(futures), start=1):
            session = futures[future]
            try:
                session.update(future.result())
            except Exception as error:
                # e.g. the log file could not be written; the other sessions continue
                session.update({'status': 'failed', 'problem': f'{type(error).__name__}: {error}'})
            print(f'{datetime.now():%Y-%m-%d %H:%M:%S} [{count}/{len(todo)}] {session["id"]}: {session["status"]}'
                  + (f' ({session["minutes"]} min)' if 'minutes' in session else '')
                  + (f', see {session["log"]}' if session['status'] == 'failed' and 'log' in session else ''))

    # summary table of this run
    summary_file = log_dir / f'summary_{datetime.now():%Y%m%d_%H%M%S}.csv'
    columns = ['sub', 'ses', 'status', 'minutes', 'problem', 't1', 'flair', 'log']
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
