#!/bin/sh
# Fetch the organizers' sprint code that the judge runs (fluid code, kinetic solver, baselines, harness) into
# organizers/code/, from the public TEMPEST-model-bake-off repository at the fixed commit c5c9acb, and check every
# file against organizers/SHA256SUMS.  Run from anywhere: sh organizers/fetch.sh
# Source: https://github.com/annacgilbert/TEMPEST-model-bake-off/tree/c5c9acb/model-bakeoff/code
# Nothing fetched here is part of this repository (organizers/code/ is ignored by git).
set -eu
cd "$(dirname "$0")"
URL=https://raw.githubusercontent.com/annacgilbert/TEMPEST-model-bake-off/c5c9acb/model-bakeoff/code
mkdir -p code
for f in $(sed 's#.*  code/##' SHA256SUMS); do
    curl -fsSL -o "code/$f" "$URL/$f" || { echo "fetch: could not download $f from $URL" >&2; exit 1; }
done
if command -v sha256sum >/dev/null 2>&1; then sha256sum -c SHA256SUMS; else shasum -a 256 -c SHA256SUMS; fi \
    || { echo "fetch: a file does not match organizers/SHA256SUMS; do not use it" >&2; exit 1; }
echo "fetch: $(wc -l < SHA256SUMS | tr -d ' ') files in organizers/code/, every one matches organizers/SHA256SUMS"
