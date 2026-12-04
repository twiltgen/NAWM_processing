import os
import re
import argparse
import pandas as pd
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from datetime import datetime


def extract_intensity_features(image_path, mask_path, mask_region, hist_out, stats_out):
    """
    Generate histogram and calculate intensity features within the mask of a specific region.

    Parameters:
    ----------
    image_path : str
        Path to image.
    mask_path : str
        Path to binary mask, within which the histogram and intensity features should be calculated.
    mask_region : str
        Name of the region of interest (ROI) corresponding to the mask.
    hist_out : str
        Path to output histogram png file.
    stats_out : str
        Path to output csv file containing the descriptive statistics.

    Returns:
    --------
    pandas.DataFrame or None
        Dataframe containing the intensity features of the ROI, or None if the mask is empty.
        The histogram is saved as a png file (hist_out) and the descriptive statistics as a csv file (stats_out).
    """

    print(f'{datetime.now()} {mask_region}: starting intensity feature extraction...')

    # validate inputs
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Mask file not found: {mask_path}")

    # load image
    img = nib.load(image_path)
    img_data = img.get_fdata()
    # set NAN values to zero
    img_data[np.isnan(img_data)] = 0

    # load mask
    mask = nib.load(mask_path)
    mask_data = mask.get_fdata()
    mask_array = mask_data.astype(int)

    # only process if mask is not empty
    if np.count_nonzero(mask_array) == 0:
        print(f"Mask is empty, skipping: {mask_path}")
        return None

    # make sure that the mask is binary
    mask_array[mask_array > 0] = 1

    # apply mask to original image
    img_masked = img_data[mask_array == 1]

    ### histogram
    # get min and max for histogram
    hist_min = np.percentile(img_masked, 0.5)
    minimum = np.percentile(img_masked, 0.0001)

    hist_max = np.percentile(img_masked, 99.5)
    maximum = np.percentile(img_masked, 99.9999)

    bin_size = (maximum - minimum) / 250

    # create histogram
    plt.hist(x=img_masked,
             range=[hist_min+0.001, hist_max],
             bins=np.arange(minimum, maximum, bin_size),
             rwidth=0.5)
    plt.savefig(hist_out, dpi=200)
    plt.close()

    print(f"Histogram saved to: {hist_out}")

    ### ROI statistics
    roi_stats = {
        'ROI': mask_region,
        'mean': [np.mean(img_masked)],
        'std': [np.std(img_masked)],
        'var': [np.var(img_masked)],
        'cov': [np.std(img_masked) / np.mean(img_masked)],
        'median': [np.median(img_masked)],
        'iqr': [stats.iqr(img_masked)],
        'mode': [stats.mode(img_masked, keepdims=False).mode],
        'min': [np.min(img_masked)],
        'max': [np.max(img_masked)],
        'nb_voxels': [img_masked.size]
    }

    df_roi_stats = pd.DataFrame.from_dict(roi_stats)
    df_roi_stats.to_csv(stats_out, index=False)

    # print summary
    print(f"\n Intensity feature extraction completed!")
    print(f"Intensity features saved to: {stats_out}")

    return df_roi_stats


def save_masked_image(image_path, mask_path, mask_region, masked_out):
    """
    Save the image masked by the binary mask of a specific region (all voxels outside the mask are set to zero).

    Parameters:
    ----------
    image_path : str
        Path to image.
    mask_path : str
        Path to binary mask, outside of which all voxels of the image are set to zero.
    mask_region : str
        Name of the region of interest (ROI) corresponding to the mask.
    masked_out : str
        Path to output nifti file of the masked image.

    Returns:
    --------
    str or None
        Path to the masked image (masked_out), or None if the mask is empty.
        The masked image is saved as a float32 nifti file with the affine and header of the input image.
    """

    print(f'{datetime.now()} {mask_region}: starting image masking...')

    # validate inputs
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Mask file not found: {mask_path}")

    # load image
    img = nib.load(image_path)
    img_data = img.get_fdata()
    # set NAN values to zero
    img_data[np.isnan(img_data)] = 0

    # load mask
    mask = nib.load(mask_path)
    mask_data = mask.get_fdata()
    mask_array = mask_data.astype(int)

    # only process if mask is not empty
    if np.count_nonzero(mask_array) == 0:
        print(f"Mask is empty, skipping: {mask_path}")
        return None

    # make sure that image and mask are in the same space
    if img_data.shape != mask_array.shape:
        raise ValueError(f"Image shape {img_data.shape} does not match mask shape {mask_array.shape}.")

    # make sure that the mask is binary
    mask_array[mask_array > 0] = 1

    # set all voxels outside the mask to zero
    img_masked = np.where(mask_array == 1, img_data, 0)

    # save masked image (float32, so that the intensities are not rescaled to the input data type)
    masked_nii = nib.Nifti1Image(img_masked.astype(np.float32), img.affine, img.header)
    masked_nii.set_data_dtype(np.float32)
    nib.save(masked_nii, masked_out)

    print(f"Masked image saved to: {masked_out}")

    return masked_out


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Calculate intensity features of an image within a binary mask')
    parser.add_argument('-im', '--image_path',
                        help='Path of input image.',
                        type=str,
                        required=True)

    parser.add_argument('-mask', '--mask_path',
                        help='Path of input mask, within which the intensity features should be calculated.',
                        type=str,
                        required=True)

    parser.add_argument('-o_stat', '--output_statistics',
                        help='Path of output csv file containings the intensity features.',
                        type=str,
                        required=True)

    parser.add_argument('-o_hist', '--output_histogram',
                        help='Path of output intensity histogram png file.',
                        type=str,
                        required=True)

    # read the arguments
    args = parser.parse_args()

    # get input
    im_path = args.image_path
    mask_path = args.mask_path
    output_stats = args.output_statistics
    output_hist = args.output_histogram

    # get the label of the reference region from the mask suffix
    mask_region = re.search('label-(.*)_mask', str(Path(mask_path).name)).group(1)

    # call function
    extract_intensity_features(image_path=im_path,
                               mask_path=mask_path,
                               mask_region=mask_region,
                               hist_out=output_hist,
                               stats_out=output_stats)
