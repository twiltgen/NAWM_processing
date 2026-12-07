import argparse
import os
import shutil
import subprocess

def apply_warp_label(input_im, reference_im, affine, registered_im, reverse=False, threads=1, greedy_path=''):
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
    greedy_path : str
        Folder containing the greedy executable (or the path of the executable itself), or '' to use greedy from the PATH

    Returns:
    --------
    None
        This function produces the label image registered to the reference image.
    '''
    # find greedy (in greedy_path if given, otherwise on the PATH)
    greedy_dir = os.path.dirname(greedy_path) if os.path.isfile(greedy_path) else greedy_path
    greedy = shutil.which('greedy', path=greedy_dir or None)
    if greedy is None:
        raise FileNotFoundError(f'greedy not found {"in " + greedy_dir if greedy_dir else "on PATH"}.')

    # ",-1" tells greedy to apply the inverse of the affine
    if reverse and not affine.endswith(',-1'):
        transform = f'{affine},-1'
    else:
        transform = affine
    
    # build command
    cmd = [greedy, '-threads', str(threads), '-d', '3', '-rf', reference_im, '-ri', 'LABEL', '0.2vox',
           '-rm', input_im, registered_im, '-r', transform]

    subprocess.run(cmd, check=True)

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

    parser.add_argument('--greedy_path',
                        help='Folder containing the greedy executable (default: greedy on PATH).',
                        type=str,
                        default='')

    # read the arguments
    args = parser.parse_args()

    # call function
    apply_warp_label(input_im=args.input_image,
                     reference_im=args.reference_image,
                     affine=args.affine,
                     registered_im=args.output_image,
                     reverse=args.reverse,
                     threads=1,
                     greedy_path=args.greedy_path)
