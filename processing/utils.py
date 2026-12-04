import nibabel as nib

# image helpers
def harmonize_affines(input_path, output_path):
    """
    This function saves a NIfTI image (input_path) to output_path with its qform and sform set to the same
    (nibabel-resolved) affine. Adapted from LST-AI (see https://github.com/CompImg/LST-AI/issues/44).

    A NIfTI file stores two affines. nibabel (used e.g. by create_NAWM and extract_intensity_features)
    reads img.affine, which prefers the sform when sform_code > 0, while greedy (used by LST-AI for registration)
    reads the qform. When an earlier co-registration step updates only the sform, the two disagree and
    segmentations are mislocated. Setting both forms to img.affine keeps every downstream tool consistent.
    When the two forms already agree this is a no-op. Voxel data are not changed.

    Parameters:
    -----------
    input_path : str
        Path of the input NIfTI image
    output_path : str
        Path of the output NIfTI image with harmonized qform and sform

    Returns:
    --------
    None
        The function saves the image with harmonized qform and sform to output_path
    """
    img = nib.load(input_path)
    # qform/sform only exist in NIfTI files (e.g. not in FreeSurfer .mgz files)
    if not isinstance(img, (nib.Nifti1Image, nib.Nifti2Image)):
        raise ValueError(f'Cannot harmonize qform and sform, {input_path} is not a NIfTI file.')
    affine = img.affine
    code = int(img.header["sform_code"]) or int(img.header["qform_code"]) or 1
    img.set_qform(affine, code=code)
    img.set_sform(affine, code=code)
    nib.save(img, output_path)