import argparse
import os
from pathlib import Path

def bias_correct(input_im, corrected_im):
    '''
    This function calculates bias field correction for a T1w image.
    ANts N4 bias field correction is used.

    Parameters:
    -----------
    input_im : str
        Path of the raw T1w image
    corrected_im : str
        Path of the bias-corrected T1w image
    
    Returns:
    --------
    None 
        This function produces bias field corrected images.
    '''
    try:
        # check if bias field corrected image already exists
        if os.path.exists(corrected_im):
            print(f'{Path(corrected_im).name}: Bias field corrected image already exists.')

        else:
            # run ANTs bias field correction
            os.system(f'N4BiasFieldCorrection -d 3 -i {input_im} -o {corrected_im}')
            print(f'{Path(input_im).name}: N4 bias field correction DONE!')
    except:
        print(f'{Path(input_im).name}: Error occured during bias field correction.')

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
    
    # read the arguments
    args = parser.parse_args()

    # get input
    input_im = args.input_image
    output_im = args.output_image
    

    # call function
    bias_correct(input_im=input_im,
                 corrected_im=output_im)
