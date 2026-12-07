import argparse
import os
import shutil
import subprocess
from pathlib import Path

def bias_correct(input_im, corrected_im, ants_path=''):
    '''
    This function calculates bias field correction for a T1w image.
    ANts N4 bias field correction is used.

    Parameters:
    -----------
    input_im : str
        Path of the raw T1w image
    corrected_im : str
        Path of the bias-corrected T1w image
    ants_path : str
        Folder containing the ANTs binaries, or '' to use N4BiasFieldCorrection from the PATH

    Returns:
    --------
    None
        This function produces bias field corrected images.
    '''
    # check if bias field corrected image already exists
    if os.path.exists(corrected_im):
        print(f'{Path(corrected_im).name}: Bias field corrected image already exists.')
        return

    # look for N4BiasFieldCorrection binary
    n4 = shutil.which('N4BiasFieldCorrection', path=ants_path or None)
    if n4 is None:
        raise FileNotFoundError(f'N4BiasFieldCorrection not found {"in " + ants_path if ants_path else "on PATH"}.')

    # create output folder if it does not exist
    Path(corrected_im).parent.mkdir(parents=True, exist_ok=True)

    # run ANTs bias field correction
    result = subprocess.run([n4, '-d', '3', '-i', input_im, '-o', corrected_im],
                            capture_output=True, text=True)
    if result.returncode != 0 or not os.path.exists(corrected_im):
        message = (result.stderr or result.stdout)[-2000:]
        raise RuntimeError(f'{Path(input_im).name}: N4 bias field correction failed '
                           f'(exit code {result.returncode}):\n{message}')
    print(f'{Path(input_im).name}: N4 bias field correction DONE!')

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Generate a bias-corrected image')
    parser.add_argument('-i', '--input_image', 
                        help='Path of input T1w image.', 
                        type=str,
                        required=True)
    
    parser.add_argument('-o', '--output_image', 
                        help='Path of output bias-corrected image.', 
                        type=str,
                        required=True)

    parser.add_argument('--ants_path',
                        help='Folder containing the ANTs binaries (default: N4BiasFieldCorrection on PATH).',
                        type=str,
                        default='')

    # read the arguments
    args = parser.parse_args()

    # get input
    input_im = args.input_image
    output_im = args.output_image


    # call function
    bias_correct(input_im=input_im,
                 corrected_im=output_im,
                 ants_path=args.ants_path)
