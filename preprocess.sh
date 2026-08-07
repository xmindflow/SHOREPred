#!/usr/bin/env bash
# Preprocess raw HCP subjects into the compact training format.
#
# Expected raw layout, matching the HCP "Diffusion Preprocessed" package:
#
#   <raw_root>/<subject_id>/T1w/Diffusion/data.nii.gz
#   <raw_root>/<subject_id>/T1w/Diffusion/bvals
#   <raw_root>/<subject_id>/T1w/Diffusion/bvecs
#   <raw_root>/<subject_id>/T1w/WM_mask_in_DWI.nii.gz
#
# The white-matter mask is obtained with FSL FAST and resampled into the
# diffusion space; see the README for details.

set -euo pipefail

raw_root="./data/HCP100_raw"
output_root="./data/HCP100_compact"

python preprocess/preprocess_raw_to_compact.py \
    --raw_root "$raw_root" \
    --output_root "$output_root" \
    --skip_existing \
    "$@"
