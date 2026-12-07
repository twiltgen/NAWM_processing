# NAWM_processing
This repository contains the processing pipeline used to analyze NAWM intensities in conventional MRI.

For each T1w/FLAIR image pair the pipeline
1. corrects the bias field of the T1w image (ANTs N4),
2. segments the brain with SAMSEG (FreeSurfer, T1w + FLAIR, including lesions),
3. segments the MS lesions with LST-AI and registers the lesion mask to T1w space,
4. creates an eroded normal-appearing white matter (NAWM) mask: SAMSEG WM minus LST-AI lesions,
5. extracts intensity features (mean, std, median, IQR, ...) and a histogram of the bias-corrected T1w image within the NAWM mask.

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
A GPU is used by LST-AI if available (`--device 0`); use `--device cpu` otherwise.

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
- Run it with `--dry_run` first: it lists the sessions found and checks the external tools without processing anything.
- The database is expected in BIDS format: `sub-<label>/ses-<label>/anat/` (or `sub-<label>/anat/` without sessions),
  with exactly one T1w image (`*T1w.nii.gz`) and one FLAIR image (`*FLAIR.nii.gz`) per session.
  If a session contains several T1w images, choose one with a more specific `--t1_suffix` (e.g. `--t1_suffix acq-mprage_T1w.nii.gz`); the same applies to `--flair_suffix`.
- Results are written to `<bids_dir>/derivatives/NAWM_pipeline/sub-<label>/ses-<label>/anat/` (change with `--output_dir`).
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
  Listed sessions that are not found in the database are reported as input problems.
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
Without `--temp`, a temporary folder is created inside the output folder and deleted at the end.
With `--masking_only` (plus `--samseg_seg` and `--lstai_seg`), existing SAMSEG and LST-AI segmentations in T1w space are used instead of running SAMSEG and LST-AI.

## Output files (per session)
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
