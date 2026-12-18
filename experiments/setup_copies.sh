#!/bin/sh
# Recreate the three stem-agent copies the harness runs against, and check them
# against copies.sha256 (source files only; node_modules, dist and *.tsbuildinfo
# are build output and are not checked).
#
#   stem-agent/           the code under test, unmodified
#   stem-agent-llm/       + patches/01-provider-neutral-llm.patch
#   stem-agent-repaired/  + patches/01 and patches/02-repairs.patch
#
# Usage (from experiments/):
#   sh setup_copies.sh <stem-agent repo path or URL> [commit] [--build]
#
# The default commit, b097eae, is the stem-agent commit the runs used.
# --build also runs `npm ci && npm run build` in each copy (needs Node and npm).
set -eu

[ $# -ge 1 ] || { echo "usage: sh setup_copies.sh <stem-agent repo> [commit] [--build]" >&2; exit 2; }
REPO=$1; shift
COMMIT=b097eae
BUILD=0
for arg in "$@"; do
  case $arg in
    --build) BUILD=1 ;;
    *) COMMIT=$arg ;;
  esac
done

cd "$(dirname "$0")"
for d in stem-agent stem-agent-llm stem-agent-repaired; do
  [ ! -e "$d" ] || { echo "$d already exists; remove it first" >&2; exit 1; }
done

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
git clone -q "$REPO" "$TMP/repo"
for d in stem-agent stem-agent-llm stem-agent-repaired; do
  mkdir "$d"
  git -C "$TMP/repo" archive "$COMMIT" | tar -x -C "$d"
done
patch -s -p1 -d stem-agent-llm < patches/01-provider-neutral-llm.patch
patch -s -p1 -d stem-agent-repaired < patches/01-provider-neutral-llm.patch
patch -s -p1 -d stem-agent-repaired < patches/02-repairs.patch

if command -v sha256sum >/dev/null 2>&1; then
  sha256sum --quiet -c copies.sha256
else
  shasum -a 256 --quiet -c copies.sha256
fi
echo "copies match copies.sha256"

if [ "$BUILD" = 1 ]; then
  for d in stem-agent stem-agent-llm stem-agent-repaired; do
    (cd "$d" && npm ci --no-audit --no-fund && npm run build)
  done
fi
