# NAWM_processing
This repository contains the processing pipeline used to analyze NAWM intensities in conventional MRI.

For each T1w/FLAIR image pair the pipeline
1. corrects the bias field of the T1w image (ANTs N4),
2. segments the brain with SAMSEG (FreeSurfer, T1w + FLAIR, including lesions),
3. segments the MS lesions with LST-AI and registers the lesion mask to T1w space,
4. creates an eroded normal-appearing white matter (NAWM) mask: SAMSEG WM minus LST-AI lesions,
5. extracts intensity features (mean, std, median, IQR, ...) and a histogram of the bias-corrected T1w image within the NAWM mask.

<img width="2700" height="1782" alt="pipeline_overview" src="https://github.com/user-attachments/assets/2f12c5d5-cde4-48d3-a13b-512b71906e56" />

## Requirements
External tools (please use these versions, so that results are comparable across centers):

| Tool | Version | Passed to the pipeline with |
|---|---|---|
| [FreeSurfer](https://surfer.nmr.mgh.harvard.edu/) (SAMSEG) | 7.3.2 | `--FS_path` (FreeSurfer installation folder) |
| [LST-AI](https://github.com/CompImg/LST-AI) (incl. HD-BET in the same environment) | v2.0.0 | `--lst_path` (the `lst` executable of the LST-AI environment) |
| [greedy](https://sites.google.com/view/greedyreg) | as required by LST-AI | `--greedy_path` (folder with the `greedy` executable), or on `PATH` |
| [ANTs](https://github.com/ANTsX/ANTs) (`N4BiasFieldCorrection`) | 2.5.2 | `--ants_path` (folder with the ANTs binaries), or on `PATH` |

Python (tested with Python 3.13):
```bash
python3 -m venv nawm_env
source nawm_env/bin/activate
pip install -r requirements.txt
```

Both scripts check that all external tools can be found before they start processing.
LST-AI runs on GPU 0 by default (`--device 0`); use `--device cpu` on machines without a GPU.

## Usage

### Whole BIDS database (recommended)
```bash
python3 pipeline/run_nawm_database.py \
    --bids_dir /path/to/BIDS_database \
    --FS_path /path/to/freesurfer \
    --lst_path /path/to/lst-ai_env/bin/lst \
    --ants_path /path/to/ants/bin \
    --greedy_path /path/to/greedy/bin \
    --n_jobs 3 --threads 8
```
- Run it with `--dry_run` first: it reports the number of sessions found and their input problems and checks the external tools without processing anything.
- All paths (`--bids_dir`, `--output_dir`, `--cohort`, `--FS_path`, `--lst_path`, `--ants_path`, `--greedy_path`) must be absolute paths.
- The database is expected in BIDS format: `sub-<label>/ses-<label>/anat/` (or `sub-<label>/anat/` without sessions),
  with exactly one T1w image (`*T1w.nii.gz`) and one FLAIR image (`*FLAIR.nii.gz`) per session.
  If a session contains several T1w images, choose one with a more specific `--t1_suffix` (e.g. `--t1_suffix acq-mprage_T1w.nii.gz`); the same applies to `--flair_suffix`.
  The T1w file names have to be BIDS names (`sub-<label>[_ses-<label>]_..._T1w.nii.gz`): their subject and session are used to name the output files.
- Results are written to `<bids_dir>/derivatives/NAWM_pipeline/sub-<label>/ses-<label>/anat/` (change with `--output_dir`), see [Output files](#output-files-per-session).
- One log file per session and a summary table of each run (`summary_<date>_<time>.csv`) are written to `<output_dir>/logs/`.
- Sessions that were already processed are skipped, so the script can simply be started again after an interruption or when new sessions are added. Use `--overwrite` to process them again.
- To process only some sessions, list them in a csv file and pass it with `--cohort cohort.csv`.
  The file needs the columns `subID` and `sesID`, one row per session, with the IDs without `sub-`/`ses-`:
  ```
  subID,sesID
  01,01
  01,02
  02,01
  ```
  List each session only once (a session listed twice is processed twice, with `--n_jobs` > 1 possibly at the same time in the same folders).
  Listed sessions that are not found in the database are reported as input problems.
  `--cohort` only works for databases with session folders (`sub-<label>/ses-<label>/anat/`); without sessions, process the whole database.
- `--n_jobs` sessions are processed in parallel with `--threads` threads each.
- The temp folder of a session is deleted after successful processing (keep it with `--keep_temp`) and kept for debugging if processing failed.

One session takes about 15–20 minutes with 8 threads and a GPU (most of it SAMSEG). Per session the results need about 25 MB, the temp folder about 180 MB while the session is processed (1 mm isotropic images).

Run `python3 pipeline/run_nawm_database.py --help` for all options.

### Single image pair
```bash
python3 processing/nawm.py \
    --t1 /path/to/sub-01_ses-01_T1w.nii.gz \
    --flair /path/to/sub-01_ses-01_FLAIR.nii.gz \
    --output /path/to/derivatives/NAWM_pipeline/sub-01/ses-01/anat \
    --FS_path /path/to/freesurfer \
    --lst_path /path/to/lst-ai_env/bin/lst \
    --ants_path /path/to/ants/bin \
    --greedy_path /path/to/greedy/bin \
    --threads 8
```
`nawm.py` works with any file names; it writes the output files without the `sub-<label>_ses-<label>_` prefix (see below).
Without `--temp`, a temporary folder is created inside the output folder and deleted at the end.
With `--masking_only` (plus `--samseg_seg` and `--lstai_seg`), existing SAMSEG and LST-AI segmentations in T1w space are used instead of running SAMSEG and LST-AI.

## Output files (per session)
`run_nawm_database.py` puts the subject and session of the T1w image in front of all file names in the `anat` output folder,
`sub-<label>_ses-<label>_` (`sub-<label>_` in databases without sessions), e.g. `sub-01_ses-01_desc-biascorr_T1w.nii.gz`.
`nawm.py` alone writes the file names below without this prefix. The files in the temp folder keep generic names.

| File | Content |
|---|---|
| `desc-biascorr_T1w.nii.gz` | Bias-corrected T1w image (ANTs N4) |
| `space-T1w_seg.nii.gz` | SAMSEG segmentation |
| `samseg.stats`, `sbtiv.stats` | SAMSEG volumes and total intracranial volume |
| `space-T1w_label-lesion_mask.nii.gz` | LST-AI lesion mask in T1w space |
| `lesion_stats.csv`, `annotated_lesion_stats.csv` | LST-AI lesion statistics |
| `space-T1w_desc-eroded_label-NAWM_mask.nii.gz` | Eroded NAWM mask |
| `desc-biascorr_label-NAWM_T1w_stats-intensity.csv` | NAWM intensity features of the bias-corrected T1w image |
| `desc-biascorr_label-NAWM_T1w_hist.png` | NAWM intensity histogram |
| `desc-biascorr_label-NAWM_T1w.nii.gz` | NAWM-masked bias-corrected T1w image (only with `--intensity_map`) |
