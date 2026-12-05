#!/bin/sh
# Build the site's PolyStrata images from the numbered patches in patches/.
#
# Modes:
#   build.sh patch-count <variant>
#   build.sh dockerfile  <variant>            print the Dockerfile path for the variant
#   build.sh args <variant> <version> <revision>   print docker build-args, one KEY=VAL per line
#   build.sh build <variant> <version> [--push]    local build (clones upstream, applies patches)
set -eu
cd "$(dirname "$0")"
. ./build.env

MODE=${1:?mode required: patch-count | dockerfile | args | build}
VARIANT=${2:?variant required}
case "$VARIANT" in
  hip)  PATCHES=1; DOCKERFILE=Dockerfile.rocm; SUFFIX=-hip-gfx1100 ;;
  cuda) PATCHES=2; DOCKERFILE=Dockerfile.cuda; SUFFIX=-cuda-sm75 ;;
  *) echo "unknown variant '$VARIANT' (hip | cuda)" >&2; exit 2 ;;
esac

case "$MODE" in
  patch-count) echo "$PATCHES" ;;
  dockerfile)  echo "$DOCKERFILE" ;;
  args)
    VERSION=${3-}
    REVISION=${4-}
    cat <<EOF
IMAGE_VERSION=$VERSION$SUFFIX
IMAGE_REVISION=$REVISION
EOF
    case "$VARIANT" in
      hip)
        cat <<EOF
BASE_IMAGE=$ROCM_IMAGE
HIP_ARCHITECTURES=$HIP_ARCHITECTURES
BUILD_VISION=$BUILD_VISION
STRATA_BUILD_JOBS=$STRATA_BUILD_JOBS
EOF
        ;;
      cuda)
        cat <<EOF
CUDA_ARCHITECTURES=$CUDA_ARCHITECTURES
CUDA_VERSION=$CUDA_VERSION
IMAGE_REGISTRY=$IMAGE_REGISTRY
EOF
        ;;
    esac
    ;;
  build)
    VERSION=${3:?version required}
    shift 3
    WORK=$(mktemp -d)
    trap 'rm -rf "$WORK"' EXIT
    git clone --quiet --filter=blob:none "$UPSTREAM_REPO" "$WORK/polystrata"
    ( git -C "$WORK/polystrata" checkout -q "$UPSTREAM_SHA" ) || {
      git -C "$WORK/polystrata" fetch -q origin "$UPSTREAM_SHA"
      git -C "$WORK/polystrata" checkout -q FETCH_HEAD
    }
    for p in $(ls patches/*.patch | head -n "$PATCHES"); do
      git -C "$WORK/polystrata" am -q "$PWD/$p"
    done
    REVISION=$(git -C "$WORK/polystrata" rev-parse HEAD)
    # shellcheck disable=SC2046
    docker buildx build \
      --file "$WORK/polystrata/$DOCKERFILE" \
      $( ./build.sh args "$VARIANT" "$VERSION" "$REVISION" | sed 's/^/--build-arg /' ) \
      --tag "$REGISTRY:$VERSION$SUFFIX" \
      ${PUSH:+--push} \
      "$WORK/polystrata"
    ;;
esac
