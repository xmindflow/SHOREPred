#!/usr/bin/env bash
# Create the white-matter masks expected by preprocess_raw_to_compact.py.
#
# Usage: ./preprocess/make_wm_masks.sh /path/to/HCP_ROOT [--skip-existing]
#
# Operates on the HCP 1.25 mm T1, which is already aligned with the diffusion
# data, so no registration or resampling into diffusion space is needed. For
# each subject this runs brain extraction, three-class tissue segmentation,
# thresholds the white-matter partial-volume estimate at 0.5, and restricts the
# result to the brain mask.
#
# Input  : <HCP_ROOT>/<subject>/T1w/T1w_acpc_dc_restore_1.25.nii.gz
# Output : <HCP_ROOT>/<subject>/T1w/WM_mask_in_DWI.nii.gz
#
# Requires FSL (bet, fast, fslmaths) on PATH; see
# https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/FslInstallation

set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 /path/to/HCP_ROOT [--skip-existing]" >&2
    exit 1
fi

HCP_ROOT="$1"
SKIP_EXISTING=0
if [ "${2:-}" = "--skip-existing" ]; then
    SKIP_EXISTING=1
fi

if [ ! -d "${HCP_ROOT}" ]; then
    echo "Not a directory: ${HCP_ROOT}" >&2
    exit 1
fi

for tool in bet fast fslmaths; do
    command -v "${tool}" >/dev/null 2>&1 || {
        echo "Required FSL tool '${tool}' not found on PATH." >&2
        exit 1
    }
done

for subj_dir in "${HCP_ROOT}"/*; do
    [ -d "${subj_dir}" ] || continue
    subj_id="$(basename "${subj_dir}")"

    t1="${subj_dir}/T1w/T1w_acpc_dc_restore_1.25.nii.gz"
    if [ ! -f "${t1}" ]; then
        echo "Subject ${subj_id}: T1 not found, skipping"
        continue
    fi

    outdir="${subj_dir}/T1w"
    mkdir -p "${outdir}"

    wm_mask="${outdir}/WM_mask_in_DWI.nii.gz"
    if [ "${SKIP_EXISTING}" -eq 1 ] && [ -f "${wm_mask}" ]; then
        echo "Subject ${subj_id}: WM mask already exists, skipping"
        continue
    fi

    t1_brain="${outdir}/T1_in_DWI_brain"
    echo "Subject ${subj_id}: BET on T1..."
    bet "${t1}" "${t1_brain}" -R -g 0 -m

    echo "Subject ${subj_id}: FAST segmentation..."
    fast -t 1 -n 3 -H 0.1 -I 4 -l 20.0 -o "${outdir}/T1seg" "${t1_brain}.nii.gz"

    wm_pve="${outdir}/T1seg_pve_2.nii.gz"
    brain_mask="${t1_brain}_mask.nii.gz"

    echo "Subject ${subj_id}: creating WM mask..."
    fslmaths "${wm_pve}" -thr 0.5 -bin "${wm_mask}"
    fslmaths "${wm_mask}" -mas "${brain_mask}" "${wm_mask}"

    echo "Subject ${subj_id}: WM mask saved to ${wm_mask}"
done

echo "Done."
