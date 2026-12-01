#!/usr/bin/env bash
# Run tools/tpu_flow.py inside LibreLane's own container image (native on amd64 and arm64: the supported route where tools/silicon_setup.sh, which is Linux x86_64 only, cannot be used,
# e.g. macOS on Apple silicon). Same pinned tool set. The PDK is downloaded by `ciel` into $SPARKY_PDK_ROOT on the first run (~2 GB).
#   tools/tpu_flow_docker.sh <version> <N> <clock_ns> <workdir> [tpu_flow.py's remaining arguments]
# TPU_MMAX / TPU_KTMAX / TPU_FLOW_EXTRA / TPU_FLOW_TIMEOUT_S / TPU_FLOW_TO are passed through. LIBRELANE_IMAGE overrides the image.
set -euo pipefail
IMAGE="${LIBRELANE_IMAGE:-ghcr.io/librelane/librelane:3.0.17}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PDK="${SPARKY_PDK_ROOT:-${XDG_DATA_HOME:-$HOME/.local/share}/sparky/silicon/pdk}"
CIEL_SOURCE="${CIEL_DATA_SOURCE:-static-web:https://www-archive.fossi-foundation.org/ciel-releases}"
command -v docker >/dev/null || { echo "NOT RUN: docker not available"; exit 1; }
VERSION_ARG="$1"; N_ARG="$2"; CLK_ARG="$3"; mkdir -p "$4" "$PDK"; WORK="$(cd "$4" && pwd)"; shift 4
exec docker run --rm --name "tpuflow-$(basename "$WORK")" -v "$REPO:/repo:ro" -v "$PDK:/pdk" -v "$WORK:/work" \
  -e PDK_ROOT=/pdk -e CIEL_HOME=/pdk -e CIEL_DATA_SOURCE="$CIEL_SOURCE" -e SPARKY_HOME=/tmp/sparky -e PYTHONDONTWRITEBYTECODE=1 \
  -e TPU_MMAX -e TPU_KTMAX -e TPU_FLOW_EXTRA -e TPU_FLOW_TIMEOUT_S -e TPU_FLOW_TO \
  "$IMAGE" python3 /repo/tools/tpu_flow.py "$VERSION_ARG" "$N_ARG" "$CLK_ARG" /work "$@"
