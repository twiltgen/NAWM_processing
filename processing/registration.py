import argparse
import subprocess
import shlex

def apply_warp_label(input_im, reference_im, affine, registered_im, reverse=False, threads=1):
    '''
    This function applies an existing affine transformation to a label image (e.g. a lesion mask).
    greedy is used with label interpolation (LABEL 0.2vox), so that the labels are preserved.

    Parameters:
    -----------
    input_im : str
        Path of the input label image (moving image)
    reference_im : str
        Path of the reference image, which defines the space and grid of the registered image
    affine : str
        Path of the affine transformation (greedy format, e.g. the T1w -> MNI affine from LST-AI)
    registered_im : str
        Path of the output registered label image
    reverse : bool
        If True, the inverse of the affine is applied (e.g. to warp a lesion mask from MNI space
        back to T1w space with the T1w -> MNI affine), otherwise the affine itself
    threads : int
        Number of threads used by greedy

    Returns:
    --------
    None
        This function produces the label image registered to the reference image.
    '''
    if reverse:
        cmd = (
            f"greedy -threads {threads} -d 3 -rf {reference_im} -ri LABEL 0.2vox -rm {input_im} "
            f"{registered_im} -r {affine},-1"
        )
    else:
        cmd = (
            f"greedy -threads {threads} -d 3 -rf {reference_im} -ri LABEL 0.2vox -rm {input_im} "
            f"{registered_im} -r {affine}"
        )

    subprocess.run(shlex.split(cmd), check=True)

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Apply an existing affine transformation to a label image (e.g. a lesion mask).')
    parser.add_argument('-i', '--input_image',
                        help='Path of input label image (moving image).',
                        type=str,
                        required=True)

    parser.add_argument('-ref', '--reference_image',
                        help='Path of reference image.',
                        type=str,
                        required=True)

    parser.add_argument('-a', '--affine',
                        help='Path of affine transformation (greedy format) that should be applied.',
                        type=str,
                        required=True)

    parser.add_argument('--reverse',
                        help='Flag to apply the inverse of the affine transformation.',
                        action='store_true')

    parser.add_argument('-o', '--output_image',
                        help='Path of output registered label image.',
                        type=str,
                        required=True)

    # read the arguments
    args = parser.parse_args()

    # call function
    apply_warp_label(input_im=args.input_image,
                     reference_im=args.reference_image,
                     affine=args.affine,
                     registered_im=args.output_image,
                     reverse=args.reverse,
                     threads=1)
