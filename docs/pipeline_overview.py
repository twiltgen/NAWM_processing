#!/usr/bin/env python3
# coding: utf-8

"""
Draws the overview figure of the NAWM pipeline (docs/pipeline_overview.png) that is shown in the README.
Run it again after changing the pipeline steps:  python3 docs/pipeline_overview.py
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUTPUT = Path(__file__).resolve().parent / 'pipeline_overview.png'

# canvas in data units: 1 unit = 0.18 inch in x and y
X_MAX, Y_MIN, Y_MAX = 100, -4, 62
UNIT = 0.18

# colors: (fill, edge) per tool; data boxes are white
TEXT = '#1F2933'
GREY = ('#ECEFF3', '#5B6B7F')
ANTS = ('#DCE8F7', '#2F6DB5')
SAMSEG = ('#DDF0E3', '#2E8B57')
LSTAI = ('#FBE6D4', '#D9822B')
GREEDY = ('#EDE4F5', '#7E57C2')
NAWM = ('#FFF3C4', '#B8901A')
FEATURES = ('#F7DCDC', '#C0504D')
DATA = ('#FFFFFF', '#8A94A6')


def line_height(size):
    """Height of one text line (font size in pt, line spacing 1.3) in data units."""
    return size * 1.3 / 72 / UNIT


def box(ax, x0, y0, x1, y1, title='', body='', colors=GREY, title_size=11, body_size=9.5, lw=1.6):
    """Rounded box with a bold title and a body text, centered in the box."""
    fill, edge = colors
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=0.9',
                                facecolor=fill, edgecolor=edge, linewidth=lw, zorder=2))
    n_body = body.count('\n') + 1 if body else 0
    title_h = line_height(title_size) if title else 0
    gap = 0.35 if title and body else 0
    total = title_h + gap + n_body * line_height(body_size)
    top = (y0 + y1) / 2 + total / 2
    cx = (x0 + x1) / 2
    if title:
        ax.text(cx, top - title_h / 2, title, ha='center', va='center', fontsize=title_size,
                fontweight='bold', color=TEXT, zorder=3)
    if body:
        ax.text(cx, top - title_h - gap, body, ha='center', va='top', fontsize=body_size,
                color=TEXT, linespacing=1.3, zorder=3)


def arrow(ax, start, end, label='', label_pos=0.5, label_offset=(0, 0.7), color='#4A5568', style='-|>', ls='-'):
    """Arrow from start to end (data coordinates) with an optional label."""
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=16, linewidth=1.6,
                                 color=color, linestyle=ls, shrinkA=0, shrinkB=0, zorder=1))
    if label:
        x = start[0] + (end[0] - start[0]) * label_pos + label_offset[0]
        y = start[1] + (end[1] - start[1]) * label_pos + label_offset[1]
        ax.text(x, y, label, ha='center', va='bottom', fontsize=8.5, color='#4A5568', style='italic', zorder=3)


def container(ax, x0, y0, x1, y1, title, subtitle, fill):
    """Background panel with a title in the top left corner."""
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=1.4',
                                facecolor=fill, edgecolor='#B7C0CC', linewidth=1.2, zorder=0))
    ax.text(x0 + 1.2, y1 - 1.6, title, ha='left', va='center', fontsize=14, fontweight='bold',
            color=TEXT, family='monospace', zorder=3)
    # monospace characters are 0.6 font sizes wide
    ax.text(x0 + 1.2 + len(title) * 0.6 * 14 / 72 / UNIT, y1 - 1.6, subtitle, ha='left', va='center', fontsize=12,
            color='#4A5568', zorder=3)


if __name__ == "__main__":

    fig = plt.figure(figsize=(X_MAX * UNIT, (Y_MAX - Y_MIN) * UNIT))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, X_MAX)
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.axis('off')

    # ----------------------------------------------------------------------------------------------------------------
    # whole database: pipeline/run_nawm_database.py
    # ----------------------------------------------------------------------------------------------------------------
    container(ax, 1, 46.5, 99, 61.5, 'run_nawm_database.py', '  whole BIDS database', '#F4F6F9')

    y0, y1 = 47.8, 57.2
    xs = [3, 19.2, 35.4, 51.6, 67.8, 84]
    w = 13
    box(ax, xs[0], y0, xs[0] + w, y1, 'BIDS database',
        'sub-*/ses-*/anat/\n*T1w.nii.gz, *FLAIR.nii.gz\n(optional: --cohort CSV)', DATA)
    box(ax, xs[1], y0, xs[1] + w, y1, 'Find sessions',
        'one T1w + one FLAIR\nper session, else\nreported as input problem')
    box(ax, xs[2], y0, xs[2] + w, y1, 'Check & resume',
        'check external tools,\nskip sessions that were\nalready processed')
    box(ax, xs[3], y0, xs[3] + w, y1, 'nawm.py per session',
        '--n_jobs sessions in parallel,\n--threads per session,\nlog file per session')
    box(ax, xs[4], y0, xs[4] + w, y1, 'Rename outputs',
        'add the prefix\nsub-<label>_ses-<label>_\n(from the T1w file name)')
    box(ax, xs[5], y0, xs[5] + w, y1, 'Logs & summary',
        'logs/<session>.log\n+ one summary table\nper run (CSV)', DATA)
    ym = (y0 + y1) / 2
    for i in (0, 1, 2, 4):
        arrow(ax, (xs[i] + w, ym), (xs[i + 1], ym))

    # link to the session level: nawm.py runs for each session, then the outputs are renamed
    arrow(ax, (xs[3] + w / 2, y0), (xs[3] + w / 2, 43.2))
    ax.text(xs[3] + w / 2 + 0.8, 45.4, 'for each session', ha='left', va='center', fontsize=8.5,
            color='#4A5568', style='italic')
    arrow(ax, (xs[4] + w / 2, 43.2), (xs[4] + w / 2, y0))
    ax.text(xs[4] + w / 2 + 0.8, 45.4, 'outputs in anat/', ha='left', va='center', fontsize=8.5,
            color='#4A5568', style='italic')

    # ----------------------------------------------------------------------------------------------------------------
    # one session: processing/nawm.py
    # ----------------------------------------------------------------------------------------------------------------
    container(ax, 1, 0.5, 99, 43.2, 'nawm.py', '  one T1w/FLAIR image pair', '#FAFBFC')

    lane_a, lane_b, lane_c = 34.5, 22.5, 9.5

    # inputs and harmonization
    box(ax, 2.8, 24.5, 9.8, 30.5, 'T1w', '.nii.gz', DATA)
    box(ax, 2.8, 13.5, 9.8, 19.5, 'FLAIR', '.nii.gz', DATA)
    box(ax, 13, 4, 22, 39.5, 'Harmonize',
        'qform and\nsform of\nthe inputs\n\n(copies in\nthe temp\nfolder)')
    arrow(ax, (9.8, 27.5), (13, 27.5))
    arrow(ax, (9.8, 16.5), (13, 16.5))

    # column 1: the three tools
    c1 = (27, 44)
    box(ax, c1[0], 31, c1[1], 38, 'ANTs N4',
        'bias field correction', ANTS)
    box(ax, c1[0], 17.5, c1[1], 27.5, 'SAMSEG  (FreeSurfer 7.3.2)',
        'FLAIR → T1w coregistration,\nwhole-brain segmentation\nincl. lesions (T1w + FLAIR)', SAMSEG)
    box(ax, c1[0], 2.5, c1[1], 16.5, 'LST-AI v2.0.0',
        'HD-BET skull stripping,\ngreedy registration to MNI,\nlesion segmentation\n→ lesion mask (MNI),\n'
        'T1w → MNI affine,\nlesion stats', LSTAI)
    arrow(ax, (22, lane_a), (c1[0], lane_a), 'T1w')
    arrow(ax, (22, lane_b), (c1[0], lane_b), 'T1w + FLAIR', label_offset=(0, 0.7))
    arrow(ax, (22, lane_c), (c1[0], lane_c), 'T1w + FLAIR')

    # column 2: results of the tools / registration of the lesion mask
    c2 = (48, 63)
    box(ax, c2[0], 31, c2[1], 38, 'Bias-corrected T1w', '', DATA)
    box(ax, c2[0], 17.5, c2[1], 27.5, 'SAMSEG WM mask',
        'WM labels 2 and 41\nextracted from the\nwhole-brain segmentation\n(T1w space)', DATA)
    box(ax, c2[0], 3.5, c2[1], 15.5, 'Lesion mask → T1w',
        'greedy: inverse of the\nT1w → MNI affine,\nlabel interpolation,\ngrid of the T1w image', GREEDY)
    arrow(ax, (c1[1], lane_a), (c2[0], lane_a))
    arrow(ax, (c1[1], lane_b), (c2[0], lane_b))
    arrow(ax, (c1[1], lane_c), (c2[0], lane_c))

    # column 3: NAWM mask and intensity features
    c3 = (67, 80.5)
    box(ax, c3[0], 29.5, c3[1], 39.5, 'Intensity features',
        'of the bias-corrected T1w\nin the NAWM: mean, std,\nmedian, IQR, ...\n+ histogram', FEATURES)
    box(ax, c3[0], 8, c3[1], 25.5, 'NAWM mask',
        'SAMSEG WM\n(labels 2, 41)\nminus lesion mask,\n\neroded with a\n3×3×3 element', NAWM)
    arrow(ax, (c2[1], lane_a), (c3[0], lane_a))
    arrow(ax, (c2[1], 21.5), (c3[0], 21.5), 'WM')
    arrow(ax, (c2[1], 11), (c3[0], 11), 'lesions')
    arrow(ax, ((c3[0] + c3[1]) / 2, 25.5), ((c3[0] + c3[1]) / 2, 29.5))

    # column 4: files in the output folder
    c4 = (84.5, 97.2)
    box(ax, c4[0], 3.5, c4[1], 39.5, 'Output folder (anat/)',
        'bias-corrected T1w\n\nSAMSEG segmentation\n+ volume stats\n\nLST-AI lesion mask\n(T1w space) + stats\n\n'
        'eroded NAWM mask\n\nNAWM intensity\nfeatures (CSV)\n\nNAWM histogram (PNG)\n\n'
        '(optional: NAWM-masked\nT1w, --intensity_map)', DATA, body_size=9)
    arrow(ax, (c3[1], lane_a), (c4[0], lane_a))
    arrow(ax, (c3[1], 16.75), (c4[0], 16.75))

    # legend
    box(ax, 60.5, -3, 63.5, -1, colors=GREY)
    ax.text(64.3, -2, 'processing step', ha='left', va='center', fontsize=9.5, color=TEXT)
    box(ax, 75, -3, 78, -1, colors=DATA)
    ax.text(78.8, -2, 'data / files', ha='left', va='center', fontsize=9.5, color=TEXT)

    fig.savefig(OUTPUT, dpi=150, facecolor='white')
    print(f'Saved {OUTPUT}')
