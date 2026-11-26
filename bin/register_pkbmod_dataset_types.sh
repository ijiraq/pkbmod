#!/usr/bin/env bash
# Register pkbmod Gen3 dataset types on a Butler repo.
# Usage: register_pkbmod_dataset_types.sh /path/to/butler
set -euo pipefail
REPO=${1:?Butler repo path required}
DIMS=(skymap tract patch band instrument day_obs)

register() {
  local name=$1 sc=$2
  echo "Registering $name ($sc)"
  butler register-dataset-type "$REPO" "$name" "$sc" "${DIMS[@]}" \
    || echo "  (may already exist)"
}

register pkbmodDetections AstropyTable
register pkbmodPlantMatches AstropyTable
register pkbmodDetectionMatches AstropyTable
register pkbmodSearchStamps NumpyArray
register pkbmodSearchVarStamps NumpyArray
register pkbmodStackParams StructuredDataDict
register pkbmodMotionStampMean21 NumpyArray
register pkbmodMotionStampMedian21 NumpyArray
register pkbmodMotionStampMean43 NumpyArray
register pkbmodMotionStampMedian43 NumpyArray
echo "Done."
