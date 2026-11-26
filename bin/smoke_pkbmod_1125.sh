#!/usr/bin/env bash
# LEGACY PG2 smoke (May-2026 archived butler).
# Plants/API have moved to NH sso_injection_catalog; this script still uses
# u/NH/coadd + fakes/master-fakes and may fail plant load on current code.
#
# Usage:
#   ${PKBMOD_DIR}/bin/smoke_pkbmod_1125.sh
#   RUN=1 ${PKBMOD_DIR}/bin/smoke_pkbmod_1125.sh
set -eo pipefail

day_obs=${day_obs:-20250721}
patch=${patch:-1125}
# Capture before env.sh overwrites BUTLER_DIR with clean_horizons/BUTLER.
SMOKE_BUTLER_DIR=${BUTLER_DIR:-/arc/projects/NewHorizons/TO_DELETE/HSC_2024/PG2_BUTLER}
echo "WARNING: legacy PG2 smoke — prefer clean_horizons once NH warps exist" >&2

# loadLSST / conda deactivate hooks reference unset vars (e.g. RUBIN_EUPS_PATH).
set +u
# shellcheck disable=SC1091
source /arc/projects/NewHorizons/env.sh
set -u

# After setup -r, EUPS sets PKBMOD_DIR; fall back to checkout path.
PKBMOD_DIR=${PKBMOD_DIR:-${PKBMOD_SRC:-/arc/home/jkavelaars/Develop/pkbmod}}
setup -r "${PKBMOD_DIR}" -t "${USER}"

BUTLER_DIR=$SMOKE_BUTLER_DIR
echo "Using BUTLER_DIR=$BUTLER_DIR PKBMOD_DIR=$PKBMOD_DIR day_obs=$day_obs patch=$patch"

"$PKBMOD_DIR/bin/register_pkbmod_dataset_types.sh" "$BUTLER_DIR"

QG=${QG:-/tmp/pkbmod_${day_obs}_${patch}.qgraph}
pipetask qgraph \
  -b "$BUTLER_DIR" \
  -i "u/NH/coadd,fakes/master-fakes/${day_obs}" \
  -o "u/NH/pkbmod/smoke_${day_obs}" \
  -p "$PKBMOD_DIR/pipelines/PkbmodSearchAndStamps.yaml" \
  -d "instrument='HSC' AND day_obs=${day_obs} AND skymap='big_2025' AND tract=0 AND patch=${patch} AND band='gri'" \
  -q "$QG"
echo "Wrote $QG"

if [[ "${RUN:-0}" == "1" ]]; then
  pipetask run --register-dataset-types \
    -b "$BUTLER_DIR" \
    -i "u/NH/coadd,fakes/master-fakes/${day_obs}" \
    -o "u/NH/pkbmod/smoke_${day_obs}" \
    -p "$PKBMOD_DIR/pipelines/PkbmodSearchAndStamps.yaml" \
    -d "instrument='HSC' AND day_obs=${day_obs} AND skymap='big_2025' AND tract=0 AND patch=${patch} AND band='gri'"
fi
