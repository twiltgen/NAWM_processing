# NAWM_processing
This repository contains the processing pipeline used to analyze NAWM intensities in conventional MRI.

For each T1w/FLAIR image pair the pipeline
1. corrects the bias field of the T1w image (ANTs N4),
2. segments the brain with SAMSEG (FreeSurfer, T1w + FLAIR, including lesions),
3. segments the MS lesions with LST-AI and registers the lesion mask to T1w space,
4. creates an eroded normal-appearing white matter (NAWM) mask: SAMSEG WM minus LST-AI lesions,
5. extracts intensity features (mean, std, median, IQR, ...) and a histogram of the bias-corrected T1w image within the NAWM mask.

![Overview of the NAWM pipeline](docs/pipeline_overview.png)

## Requirements
### External tools
Please use these versions, so that results are comparable across centers:

| Tool | Version | Passed to the pipeline with |
|---|---|---|
| [FreeSurfer](https://surfer.nmr.mgh.harvard.edu/) (SAMSEG) | 7.3.2 | `--FS_path` (FreeSurfer installation folder) |
| [LST-AI](https://github.com/CompImg/LST-AI) (incl. HD-BET) | v2.0.0 | `--lst_path` (the `lst` executable of the LST-AI environment) |
| [greedy](https://sites.google.com/view/greedyreg) | 1.3.0-alpha | `--greedy_path` (folder with the `greedy` executable), or on `PATH` |
| [ANTs](https://github.com/ANTsX/ANTs) (`N4BiasFieldCorrection`) | 2.5.2 | `--ants_path` (folder with the ANTs binaries), or on `PATH` |

If a tool is not installed yet, open the section for your operating system.
The commands install everything into `$HOME/software` (any folder works); the arrow (→) gives the path to pass to the pipeline.

<details>
<summary><b>Linux</b> (tested on Ubuntu)</summary>

Needs `wget`, `unzip` and `python3-venv` (Ubuntu: `sudo apt-get install wget unzip python3-venv`).

**FreeSurfer 7.3.2.** Choose the archive for your distribution in the [7.3.2 download folder](https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/7.3.2/) (CentOS 7/8, Ubuntu 18/20/22) and request the free license file `license.txt` on the [registration page](https://surfer.nmr.mgh.harvard.edu/registration.html).
```bash
mkdir -p $HOME/software/freesurfer-7.3.2
wget https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/7.3.2/freesurfer-linux-ubuntu22_amd64-7.3.2.tar.gz
tar -xzf freesurfer-linux-ubuntu22_amd64-7.3.2.tar.gz -C $HOME/software/freesurfer-7.3.2
cp license.txt $HOME/software/freesurfer-7.3.2/freesurfer/
```
→ `--FS_path $HOME/software/freesurfer-7.3.2/freesurfer` (the pipeline sets up the FreeSurfer environment itself).

**ANTs 2.5.2.** Builds for other distributions (Ubuntu 18.04/20.04, CentOS 7) are on the [release page](https://github.com/ANTsX/ANTs/releases/tag/v2.5.2).
```bash
wget https://github.com/ANTsX/ANTs/releases/download/v2.5.2/ants-2.5.2-ubuntu-22.04-X64-gcc.zip
unzip ants-2.5.2-ubuntu-22.04-X64-gcc.zip -d $HOME/software
```
→ `--ants_path $HOME/software/ants-2.5.2/bin`

**greedy 1.3.0-alpha.**
```bash
wget -O greedy-1.3.0-alpha-Linux-x86_64.tar.gz https://sourceforge.net/projects/greedy-reg/files/Experimental/greedy-1.3.0-alpha-Linux-x86_64.tar.gz/download
tar -xzf greedy-1.3.0-alpha-Linux-x86_64.tar.gz -C $HOME/software
```
→ `--greedy_path $HOME/software/greedy-1.3.0-alpha-Linux-x86_64/bin`

**LST-AI v2.0.0** in its own Python environment (Python ≥ 3.10). HD-BET is installed with it; the model weights are downloaded at the first run.
So far, v2.0.0 is only available as release candidate `2.0.0rc1`.
```bash
python3 -m venv $HOME/software/lst_env
source $HOME/software/lst_env/bin/activate
pip install lst-ai==2.0.0rc1
deactivate
```
→ `--lst_path $HOME/software/lst_env/bin/lst`

LST-AI also runs without a GPU (much slower): pass `--device cpu` to the pipeline.
If your NVIDIA driver reports CUDA ≤ 12.8 in `nvidia-smi`, PyTorch from the default index cannot use the GPU;
install PyTorch for CUDA 12.6 before LST-AI (after `source ...`): `pip install --index-url https://download.pytorch.org/whl/cu126 torch`.

</details>

<details>
<summary><b>macOS</b> (not tested)</summary>

FreeSurfer 7.3.2 only exists for Intel Macs (officially macOS 10.14–12); on Apple silicon it has to run under Rosetta 2. Otherwise the steps are the same as on Linux:

- **FreeSurfer 7.3.2:** `freesurfer-darwin-macOS-7.3.2.tar.gz` from the [7.3.2 download folder](https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/7.3.2/), plus `license.txt` in the `freesurfer` folder.
- **ANTs 2.5.2:** `ants-2.5.2-macos-14-ARM64-clang.zip` (Apple silicon) or `ants-2.5.2-macos-12-X64-clang.zip` (Intel) from the [release page](https://github.com/ANTsX/ANTs/releases/tag/v2.5.2).
  The binaries are not signed, so allow them with `xattr -r -d com.apple.quarantine $HOME/software/ants-2.5.2/bin/*`.
- **greedy 1.3.0-alpha:** `greedy-1.3.0-alpha-MacOS-arm64.dmg` (Apple silicon) or `greedy-1.3.0-alpha-MacOS-x86_64.dmg` (Intel) from [SourceForge](https://sourceforge.net/projects/greedy-reg/files/Experimental/); copy the `greedy` executable from the disk image into a folder and pass this folder with `--greedy_path`.
- **LST-AI v2.0.0:** as on Linux (CPU only, `--device cpu`).

</details>

<details>
<summary><b>Windows</b> (via WSL2, not tested)</summary>

FreeSurfer has no Windows version, so the pipeline runs in WSL2 (Linux inside Windows). Install Ubuntu in PowerShell (as administrator):
```powershell
wsl --install -d Ubuntu-22.04
```
Then open the Ubuntu terminal and follow the Linux instructions, for the external tools and for the pipeline itself.
For LST-AI on the GPU, the NVIDIA driver for Windows is sufficient (do not install a Linux NVIDIA driver inside WSL).
Keep the data in the Linux file system of WSL (e.g. in `$HOME`); processing data under `/mnt/c/...` is much slower.

</details>

### Python
Clone the repository and install the Python packages in a virtual environment.
The pipeline was developed and tested with Python 3.13 and the package versions in `requirements.txt`:
```bash
git clone --branch v1.0.0 https://github.com/twiltgen/NAWM_processing.git
python3 -m venv nawm_env
source nawm_env/bin/activate
cd NAWM_processing
pip install -r requirements.txt
```
These package versions need Python ≥ 3.12 (numpy 2.5.5, scipy 1.18.1), so `pip install -r requirements.txt` fails with older versions, e.g. Python 3.10 of Ubuntu 22.04.
With an older Python (not tested), install the packages without fixed versions instead; pip then chooses the newest versions that support your Python
(the minimum versions are needed for the functions used by the pipeline):
```bash
pip install matplotlib nibabel numpy pandas "scikit-image>=0.19" "scipy>=1.9"
```

## Usage
Run the commands below in the repository folder (`NAWM_processing`), with the Python environment activated (`source nawm_env/bin/activate`).
The processing scripts (`run_nawm_database.py` for a whole database, `nawm.py` for one image pair) check that all external tools can be found before they start processing.
LST-AI runs on GPU 0 by default (`--device 0`); use `--device cpu` on machines without a GPU (much slower).

### Whole BIDS database (recommended)
```bash
python3 pipeline/run_nawm_database.py \
    --bids_dir /path/to/BIDS_database \
    --FS_path /path/to/freesurfer \
    --lst_path /path/to/lst-ai_env/bin/lst \
    --ants_path /path/to/ants/bin \
    --greedy_path /path/to/greedy \
    --n_jobs 3 --threads 8
```
Run it with `--dry_run` first: it reports the number of sessions found and their input problems and checks the external tools without processing anything.

**Options** (all paths must be absolute paths; `python3 pipeline/run_nawm_database.py --help` shows the same list)

*Database*
- `--bids_dir`: the BIDS database (required).
- `--output_dir`: folder for the results (default: `<bids_dir>/derivatives/NAWM_pipeline`).
- `--cohort`: csv file with the sessions to process (default: all sessions of the database), see below.
- `--t1_suffix`: end of the T1w file names (default: `T1w.nii.gz`).
- `--flair_suffix`: end of the FLAIR file names (default: `FLAIR.nii.gz`).

*Existing segmentations*, see [Using existing SAMSEG and LST-AI results](#using-existing-samseg-and-lst-ai-results)
- `--samseg_dir`: folder with existing SAMSEG results; SAMSEG is then not run.
- `--samseg_suffix`: end of the file names of the existing SAMSEG segmentations (default: `seg.nii.gz`).
- `--lstai_dir`: folder with existing LST-AI lesion masks in T1w space, only together with `--samseg_dir`; LST-AI is then not run either.
- `--lstai_suffix`: end of the file names of the existing LST-AI lesion masks (default: `space-T1w_label-lesion_mask.nii.gz`).

*External tools*, see [Requirements](#requirements)
- `--FS_path`: FreeSurfer installation folder (required unless `--samseg_dir` is given).
- `--lst_path`: `lst` executable of the LST-AI environment (default: `lst` on `PATH`; not needed with `--lstai_dir`).
- `--ants_path`: folder with the ANTs binaries (default: `PATH`).
- `--greedy_path`: folder with the `greedy` executable (default: `PATH`; not needed with `--lstai_dir`).

*Pipeline settings*
- `--erosion_element`: size of the structuring element (in voxels) for the erosion of the NAWM mask (default: `3 3 3`).
- `--WM_label`: WM labels of the SAMSEG segmentation (default: `2 41`).
- `--intensity_map`: additionally save the NAWM-masked bias-corrected T1w image.

*Computing resources*
- `--n_jobs`: number of sessions processed in parallel (default: `1`).
- `--threads`: number of threads per session, used by SAMSEG, LST-AI, greedy and ANTs (default: `4`).
- `--device`: GPU ID (e.g. `0`) or `cpu`, used by LST-AI (default: `0`).

*Run control*
- `--overwrite`: process sessions again that were already processed (by default they are skipped).
- `--keep_temp`: keep the temp folder of successfully processed sessions (the temp folders of failed sessions are always kept for debugging).
- `--dry_run`: only report the sessions found and their input problems and check the external tools, without processing anything.

**Notes**
- The database is expected in BIDS format: `sub-<label>/ses-<label>/anat/` (or `sub-<label>/anat/` without sessions),
  with exactly one T1w image (`*T1w.nii.gz`) and one FLAIR image (`*FLAIR.nii.gz`) per session.
  If a session contains several T1w images, choose one with a more specific `--t1_suffix` (e.g. `--t1_suffix acq-mprage_T1w.nii.gz`); the same applies to `--flair_suffix`.
  The T1w file names have to be BIDS names (`sub-<label>[_ses-<label>]_..._T1w.nii.gz`): their subject and session are used to name the output files.
- Results are written to `<output_dir>/sub-<label>/ses-<label>/anat/`, see [Output files](#output-files-per-session); the temp folder of a session is `<output_dir>/sub-<label>/ses-<label>/temp/`.
- One log file per session and a summary table of each run (`summary_<date>_<time>.csv`) are written to `<output_dir>/logs/`.
- Sessions that were already processed are skipped, so the script can simply be started again after an interruption or when new sessions are added.
- The `--cohort` file needs the columns `subID` and `sesID`, one row per session, with the IDs without `sub-`/`ses-`:
  ```
  subID,sesID
  01,01
  01,02
  02,01
  ```
  List each session only once (a session listed twice is processed twice, with `--n_jobs` > 1 possibly at the same time in the same folders).
  Listed sessions that are not found in the database are reported as input problems.
  `--cohort` only works for databases with session folders (`sub-<label>/ses-<label>/anat/`); without sessions, process the whole database.

One session takes about 15–20 minutes with 8 threads and a GPU (most of it SAMSEG). Per session the results need about 25 MB, the temp folder about 180 MB while the session is processed (1 mm isotropic images).

#### Using existing SAMSEG and LST-AI results
If SAMSEG results of the database already exist, pass their folder with `--samseg_dir`. SAMSEG is then not run (and `--FS_path` is not needed), so a session takes about 1 minute with a GPU:
```bash
python3 pipeline/run_nawm_database.py \
    --bids_dir /path/to/BIDS_database \
    --samseg_dir /path/to/BIDS_database/derivatives/samseg-7.3.2 \
    --lst_path /path/to/lst-ai_env/bin/lst \
    --ants_path /path/to/ants/bin \
    --greedy_path /path/to/greedy/bin
```
- The folder needs the layout of the database (`sub-<label>/ses-<label>/anat/`). The segmentation of a session is the one file ending in `seg.nii.gz` (change with `--samseg_suffix`), i.e. SAMSEG's `seg.mgz` converted to NIfTI (`mri_convert`).
  The SAMSEG stats files (file names ending in `samseg.stats` and `sbtiv.stats`) have to be in the same folder.
- So that the results are comparable, the SAMSEG results have to be made as in the pipeline (see `processing/samseg.py`): FreeSurfer 7.3.2, `run_samseg` with the T1w image and the FLAIR image registered to it (`mri_coreg`),
  and the options `--pallidum-separate --lesion --lesion-mask-pattern 0 1`. Segmentations that are not on the grid of the T1w image are rejected.
- To also use existing LST-AI lesion masks, pass their folder with `--lstai_dir` as well. LST-AI is then not run either (`nawm.py --masking_only`; only ANTs is needed).
  The masks have to be in T1w space: the one file ending in `space-T1w_label-lesion_mask.nii.gz` (change with `--lstai_suffix`), with the files ending in `lesion_stats.csv` and `annotated_lesion_stats.csv` in the same folder.
  LST-AI itself writes its masks in FLAIR space; they are only accepted if the FLAIR image is on the same grid as the T1w image.
- The output folder of an earlier pipeline run can be used for both, e.g. to create the NAWM masks again with another `--erosion_element` (with a different `--output_dir`).
- Sessions without these files are skipped and listed as input problems. Process them in a second run without `--samseg_dir`/`--lstai_dir`; the sessions that are already processed are then skipped.
- The existing segmentations and stats files are copied to the output folder, so the results look the same as after a full run. The summary table lists the segmentations that were used.

### Collecting the results
After `run_nawm_database.py` has finished, collect the results of all processed sessions in one table:
```bash
python3 pipeline/collect_nawm_data.py \
    --derivatives_dir /path/to/BIDS_database/derivatives/NAWM_pipeline \
    --output_dir /path/to/results \
    --cohort /path/to/cohort.csv
```
- `--derivatives_dir`: the folder with the pipeline results, i.e. the output folder of `run_nawm_database.py` (`<bids_dir>/derivatives/NAWM_pipeline`, or its `--output_dir`).
- `--output_dir`: the folder in which the table `NAWM_data.csv` is saved (created if it does not exist; an existing table is overwritten).
- `--cohort` (optional): only the sessions listed in this csv file are collected, otherwise all processed sessions.
  The file has the same format as for `run_nawm_database.py` (columns `subID` and `sesID`, IDs without `sub-`/`ses-`). Listed sessions without results are reported.
- All paths must be absolute paths.
- The table has one row per session: `sub-ID` and `ses-ID` (without `sub-`/`ses-`), followed by
  - `NAWM_<feature>`: the NAWM intensity features (`mean`, `std`, `var`, `cov`, `median`, `iqr`, `mode`, `min`, `max`, `nb_voxels`),
  - `LST-AI_<stat>` and `LST-AI_<location>_<stat>`: number of lesions, number of lesion voxels and lesion volume, of all lesions and per location (Periventricular, Juxtacortical, Subcortical, Infratentorial),
  - `SAMSEG_<structure>`: the SAMSEG volumes in mm³, plus `SAMSEG_Intra-Cranial` (from `sbtiv.stats`) and `SAMSEG_Brain-Parenchyma`, the sum of the structures listed in [`docs/SAMSEG_brain_parenchyma_volumes.csv`](docs/SAMSEG_brain_parenchyma_volumes.csv).
- Only sessions that were processed successfully are collected (their output files have the `sub-<label>_ses-<label>_` prefix). Sessions that are missing in one of the parts are reported, and their values for that part are left empty.
- The three parts can also be collected separately, with the same options (each script saves its own table in `--output_dir`):
  `data_collection/collect_intensity_data.py` (→ `NAWM_intensity_data.csv`), `data_collection/collect_volumes_lstai.py` (→ `LST-AI_lesion_data.csv`)
  and `data_collection/collect_volumes_samseg.py` (→ `SAMSEG_volume_data.csv`).

### Single image pair
```bash
python3 processing/nawm.py \
    --t1 /path/to/sub-01_ses-01_T1w.nii.gz \
    --flair /path/to/sub-01_ses-01_FLAIR.nii.gz \
    --output /path/to/output \
    --FS_path /path/to/freesurfer \
    --lst_path /path/to/lst-ai_env/bin/lst \
    --ants_path /path/to/ants/bin \
    --greedy_path /path/to/greedy/bin \
    --threads 8
```
**Options** (`python3 processing/nawm.py --help` shows the same list)

*Input and output*
- `--t1`: the T1w image (`.nii.gz`, required).
- `--flair`: the FLAIR image (`.nii.gz`, required).
- `--output`: folder for the results (required; created if it does not exist).
- `--temp`: folder for the intermediate files, kept after the run (default: a temporary folder inside the output folder, deleted at the end).
  Use an empty folder: intermediate files that already exist may be reused.

*Existing segmentations*, see [Using existing SAMSEG and LST-AI results](#using-existing-samseg-and-lst-ai-results)
- `--samseg_seg`: existing SAMSEG segmentation (`.nii.gz`, in the space of the T1w image); SAMSEG is then not run.
  The files ending in `samseg.stats` and `sbtiv.stats` have to be in the same folder.
- `--lstai_seg`: existing LST-AI lesion mask in T1w space (`.nii.gz`), only with `--masking_only`.
  The files ending in `lesion_stats.csv` and `annotated_lesion_stats.csv` have to be in the same folder.
- `--masking_only`: use the existing segmentations `--samseg_seg` and `--lstai_seg`; SAMSEG and LST-AI are not run (only ANTs is needed).

*External tools*, see [Requirements](#requirements)
- `--FS_path`: FreeSurfer installation folder (required unless `--samseg_seg` is given).
- `--lst_path`: `lst` executable of the LST-AI environment (default: `lst` on `PATH`; not needed with `--masking_only`).
- `--ants_path`: folder with the ANTs binaries (default: `PATH`).
- `--greedy_path`: folder with the `greedy` executable (default: `PATH`; not needed with `--masking_only`).

*Pipeline settings*
- `--erosion_element`: size of the structuring element (in voxels) for the erosion of the NAWM mask (default: `3 3 3`).
- `--WM_label`: WM labels of the SAMSEG segmentation (default: `2 41`).
- `--intensity_map`: additionally save the NAWM-masked bias-corrected T1w image.

*Computing resources*
- `--threads`: number of threads, used by SAMSEG, LST-AI and greedy (default: `1`).
- `--device`: GPU ID (e.g. `0`) or `cpu`, used by LST-AI (default: `0`).

`nawm.py` works with any file names; it writes the output files without the `sub-<label>_ses-<label>_` prefix (see below).

## Output files (per session)
`run_nawm_database.py` puts the subject and session of the T1w image in front of all file names in the `anat` output folder,
`sub-<label>_ses-<label>_` (`sub-<label>_` in databases without sessions), e.g. `sub-01_ses-01_desc-biascorr_T1w.nii.gz`.
`nawm.py` alone writes the file names below without this prefix, so the collection scripts do not find its results. The files in the temp folder keep generic names.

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
