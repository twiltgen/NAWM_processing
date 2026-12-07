import argparse
import nibabel as nib
import numpy as np
from skimage.morphology import erosion

def create_NAWM_mask(segmentation, lesion_seg, output_NAWM, WM_label=[2, 41], structuring_element=np.ones((3,3,3))):
    """
    Calculate the NAWM mask by subtracting the lesion mask from the WM segmentation. 
    First, the WM mask is calculated from the provided segmentation using the specific WM label in that segmentation.
    Next, we make sure that both masks are binary and subtract the lesion mask from the WM mask.
    The result is a normal appearing (non-lesioned) WM (NAWM) mask.

    Parameters:
    ----------
    segmentation : str
        Path to the segmentation which contains the WM segmentation.
    lesion_seg : str
        Path to lesion mask.
    output_NAWM : str
        Path of the resulting NAWM.
    WM_label : list of int
        Label of WM in the provided segmentation.
    structuring_element : np.array
        Structuring element for binary erosion to avoid partial volume effects. Default is a 3x3x3 cube of ones.
    """
    
    ## create WM binary mask
    # load the segmentation file
    seg_nii = nib.load(segmentation)
    seg_data = seg_nii.get_fdata()

    # get WM mask
    wm_mask = np.zeros(seg_data.shape)
    for label in WM_label:
        wm_mask[seg_data == label] = 1


    ## load lesion mask
    les_nii = nib.load(lesion_seg)
    les_data = les_nii.get_fdata()

    # make sure the lesion mask in binary
    les_mask = np.zeros(les_data.shape)
    les_mask[les_data > 0] =1


    ## calculate NAWM mask
    nawm_mask = wm_mask-les_mask
    nawm_bin = np.zeros(nawm_mask.shape)
    nawm_bin[nawm_mask == 1] = 1

    # apply erosion to avoid partial volume effects
    nawm_bin = erosion(nawm_bin, footprint=structuring_element)

    # save nii file of binary nawm mask
    nib.save(nib.Nifti1Image(nawm_bin.astype(np.uint32),
                             seg_nii.affine,
                             seg_nii.header), output_NAWM)


            
if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Generate a NAWM mask using the SAMSEG segmentation and the LST-AI lesion mask')
    parser.add_argument('-seg', '--input_segmentation',
                        help='Path of input SAMSEG segmentation (WM labels 2 and 41).',
                        type=str,
                        required=True)

    parser.add_argument('-les', '--input_lesion_mask',
                        help='Path of input lesion mask (same space as the segmentation).',
                        type=str,
                        required=True)

    parser.add_argument('-o', '--output_nawm_mask',
                        help='Path of output eroded NAWM mask.',
                        type=str,
                        required=True)
    

    # read the arguments
    args = parser.parse_args()

    # get input
    input_seg = args.input_segmentation
    input_les = args.input_lesion_mask
    output_nawm = args.output_nawm_mask
    

    # call function
    create_NAWM_mask(segmentation=input_seg, 
                     lesion_seg=input_les,
                     output_NAWM=output_nawm)

